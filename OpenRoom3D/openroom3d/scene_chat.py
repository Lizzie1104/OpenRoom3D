"""Scene-aware dialogue layer for OpenRoom3D.

The viewer's language agent only speaks JSON action plans. This module adds the
missing half: it turns the loaded candidates into a readable description (what is
in the scene, where each object sits relative to the others) and lets the model
answer questions in prose, while still emitting the same JSON action schema when
the user actually asks for a change.

Routing is decided locally, not by the model: instructions that contain an edit
verb go to the planner prompt, everything else goes to the conversation prompt.
Question forms ("怎么移", "在哪") always win over verbs, so "怎么移动笔记本" is
answered instead of executed.
"""
from __future__ import annotations

import base64
import json
import os
from urllib import error, request

import numpy as np

MODEL = "deepseek-flash"
API_URL = "https://api.deepseek.com/chat/completions"

TOOL_SPEC = """{"tool":"find_object", "object":"已加载候选的精确标签"}
{"tool":"move_object", "object":"精确标签", "offset":[x,y,z]}
{"tool":"rotate_object", "object":"精确标签", "axis":"x|y|z|table", "degrees":90}
{"tool":"place_near", "object":"精确标签", "target":"另一精确标签", "gap":0.03}
{"tool":"check_collision", "object":"精确标签"}
{"tool":"reset_object", "object":"精确标签"}
{"tool":"set_display", "setting":"isolate|heatmap|show_axes|show_box|highlight|on_table|show_inferred|clean_background", "value":true}
{"tool":"focus_object", "object":"精确标签"}
{"tool":"save_scene"}"""

SYSTEM_ANSWER = """你是 OpenRoom3D 的场景解说助手，用中文回答用户关于当前三维重建场景的问题。
规则：
1. 只能说 objects 里出现过的物体，不要编造；不知道就说不知道。
2. 方位以 relations 里给出的相对关系为准，那是观察者视角的左右前后。坐标是重建单位，没有米制含义，不要换算成厘米或米。
3. 用户问“画面里有什么”时，结合 image（如果提供）和 objects 的高斯占比来回答主体是什么。
4. 用户如果其实是在要求改动场景（移动、旋转、摆放、删除、显示/隐藏、保存），只回一句话请他确认执行，不要自己给出坐标。
5. 输出 JSON 对象：{"mode":"answer","reply":"中文回答","actions":[]}。reply 里可以用 1-4 句，不要用列表符号。"""

SYSTEM_PLAN = """你是 OpenRoom3D 的自然语言 3D 操作规划器。只输出 JSON 对象：
{"mode":"plan","reply":"一句话说明要做什么或需要用户确认的问题","actions":[工具调用...]}
工具格式（不要增加字段）：
""" + TOOL_SPEC + """
move_object 是世界坐标增量。右/左为 +X/-X，前/后为 +Y/-Y，上/下为 +Z/-Z，单位是重建单位，不是米。
只操作 objects 里已存在的精确标签，不要编造。信息不足时把问题写进 reply，actions 留空。"""

ACTION_WORDS = ("移动", "移到", "移一下", "挪", "放", "摆", "转", "旋转", "抬高", "降低",
                "删", "隐藏", "显示", "保存", "导出", "聚焦", "对齐", "靠近", "贴", "整理",
                "move", "rotate", "place", "delete", "hide", "show", "save")
QUESTION_WORDS = ("怎么", "如何", "为什么", "什么", "哪", "多少", "是否", "能不能", "可不可以",
                  "介绍", "描述", "看看", "讲解", "？", "?", "what", "how", "where", "why", "which")
ANSWERS_ABOUT_VERB = ("怎么移", "怎么转", "如何移", "如何转", "移到哪", "转到哪")
DESCRIBE_WORDS = ("有什么", "是什么", "在哪", "哪儿", "介绍", "描述", "讲解", "看看", "看一下",
                  "几个", "多少", "什么物体", "什么区别", "what is", "what are", "where is")


def classify(instruction):
    """Return "plan" when the user asks for a scene change, "answer" otherwise."""
    text = instruction.strip().lower()
    if not text:
        return "answer"
    if any(hint in text for hint in ANSWERS_ABOUT_VERB):
        return "answer"
    if any(word in text for word in DESCRIBE_WORDS):
        return "answer"
    if any(word in text for word in ACTION_WORDS):
        return "plan"
    if any(word in text for word in QUESTION_WORDS):
        return "answer"
    return "answer"


def _plane_frame(normal, observer=None):
    """Return orthonormal (right, forward, up) with right/forward spanning the table plane."""
    up = np.array([0., 0., 1.]) if normal is None else np.asarray(normal, dtype=float)
    norm = np.linalg.norm(up)
    up = np.array([0., 0., 1.]) if norm < 1e-9 else up / norm
    candidates = []
    if observer is not None:
        candidates.append(np.asarray(observer, dtype=float))
    candidates.extend([np.array([0., 1., 0.]), np.array([1., 0., 0.])])
    forward = None
    for candidate in candidates:
        flat = candidate - up * float(candidate @ up)
        length = np.linalg.norm(flat)
        if length > 1e-6:
            forward = flat / length
            break
    right = np.cross(forward, up)
    return right / np.linalg.norm(right), forward, up


def _relative(delta, right, forward):
    """Describe b relative to a using the plane basis, so no in-plane component is dropped."""
    d = np.asarray(delta, dtype=float)
    side_amount = float(d @ right)
    front_amount = float(d @ forward)
    side = f"{'右' if side_amount > 0 else '左'} {abs(side_amount):.3f}" if abs(side_amount) >= 1e-3 else ""
    ahead = f"{'前' if front_amount > 0 else '后'} {abs(front_amount):.3f}" if abs(front_amount) >= 1e-3 else ""
    parts = [part for part in (side, ahead) if part]
    return "，".join(parts) if parts else "几乎重合"


def _height(centroid, normal, table_height):
    if normal is None or table_height is None:
        return None
    n = np.asarray(normal, dtype=float)
    norm = np.linalg.norm(n)
    if norm < 1e-9:
        return None
    return float((np.asarray(centroid, dtype=float) @ (n / norm)) - table_height)


def describe(objects, plane_normal=None, plane_offset=None, scene_name=None, step=None,
             gaussian_total=None, observer=None):
    """Build the structured scene summary that goes into either prompt.

    objects: list of dicts with label, centroid, and optionally bounds, gaussians, moved.
    observer: viewing direction on the table plane; left/right/front/back are reported
    from this side, so "right" matches what a person standing there would call right.
    """
    normal = None if plane_normal is None else [float(v) for v in plane_normal]
    right, forward, up = _plane_frame(plane_normal, observer)
    table_height = None
    if normal is not None:
        n = np.asarray(normal, dtype=float)
        norm = np.linalg.norm(n)
        if norm > 1e-9:
            n = n / norm
            table_height = float(plane_offset) if plane_offset is not None else None

    counts = [int(item.get("gaussians") or 0) for item in objects]
    total = gaussian_total or sum(counts) or 1
    rows = []
    for item, count in zip(objects, counts):
        centroid = [float(v) for v in item["centroid"]]
        row = {"label": item["label"], "centroid": [round(v, 4) for v in centroid],
               "gaussians": count, "share": round(count / total, 3)}
        bounds = item.get("bounds")
        if bounds is not None and len(bounds) == 2:
            lo = np.asarray(bounds[0], dtype=float)
            hi = np.asarray(bounds[1], dtype=float)
            row["size"] = [round(float(v), 4) for v in (hi - lo)]
            row["center"] = [round(float(v), 4) for v in ((lo + hi) / 2)]
        if item.get("moved"):
            row["moved"] = True
        anchor = np.asarray(row["center"], dtype=float) if "center" in row else np.asarray(centroid, dtype=float)
        height = _height(anchor, normal, table_height)
        if height is not None:
            row["height"] = round(height, 4)
        rows.append(row)

    anchors = [np.asarray(row["center"], dtype=float) if "center" in row
               else np.asarray(row["centroid"], dtype=float) for row in rows]
    relations = []
    for i, first in enumerate(objects):
        for j in range(i + 1, len(objects)):
            delta = anchors[j] - anchors[i]
            relations.append({"pair": [first["label"], objects[j]["label"]],
                              "second_relative_to_first": _relative(delta, right, forward)})

    labels = "、".join(item["label"] for item in objects) if objects else "（空）"
    biggest = max(rows, key=lambda r: r["gaussians"])["label"] if rows else None
    prose = f"场景里已加载 {len(objects)} 个候选：{labels}。"
    if biggest:
        prose += f"按高斯数量占比最大的是 {biggest}。"
    if rows and normal is not None:
        prose += f"桌面平面法向为 {[round(float(v), 3) for v in up]}，物体在桌面上的高度见 height 字段。"
    if observer is not None:
        prose += "方位以观察者视角为准，前后左右跟随观察方向。"

    return {"scene": scene_name, "step": step, "object_count": len(objects),
            "gaussian_total": total, "units": "reconstruction units, no metric calibration",
            "plane_normal": normal, "plane_frame": {"right": [round(float(v), 4) for v in right],
                                                    "forward": [round(float(v), 4) for v in forward]},
            "observer_applied": observer is not None,
            "objects": rows, "relations": relations, "summary": prose}


def _user_content(instruction, summary, mode, image_b64, image_mime="image/png"):
    payload = {"scene_summary": summary, "instruction": instruction, "expected_mode": mode}
    text = json.dumps(payload, ensure_ascii=False)
    if not image_b64:
        return text
    return [{"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_b64}"}},
            {"type": "text", "text": text}]


def build_payload(instruction, summary, mode, image_b64=None, image_mime="image/png"):
    system = SYSTEM_ANSWER if mode == "answer" else SYSTEM_PLAN
    return {"model": MODEL, "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"}, "max_tokens": 4096,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": _user_content(instruction, summary, mode,
                                                                   image_b64, image_mime)}]}


def encode_image(path, max_side=1024, quality=88):
    """Return (base64, mime, (width, height)), downscaled and re-encoded to keep the request small."""
    try:
        import io

        from PIL import Image
    except ImportError:
        with open(path, "rb") as stream:
            return base64.b64encode(stream.read()).decode("ascii"), "image/png", None
    with Image.open(path) as raw:
        image = raw.convert("RGB")
    width, height = image.size
    scale = min(1.0, float(max_side) / max(width, height))
    if scale < 1.0:
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/jpeg", image.size


def _viewport(client):
    """Best-effort current viewport size for one client."""
    camera = client.camera
    width = int(getattr(camera, "image_width", 0) or 0)
    height = int(getattr(camera, "image_height", 0) or 0)
    if width >= 8 and height >= 8:
        return width, height
    size = getattr(getattr(camera, "_state", None), "image_size", None)
    if size and len(size) == 2 and int(size[0]) >= 8 and int(size[1]) >= 8:
        return int(size[0]), int(size[1])
    return 960, 540


def capture_frame(viewer, max_side=1024, quality=88, timeout=6.0):
    """Render what the browser currently shows and return (base64, mime).

    Returns (None, None) when no client is connected or the round trip fails, so the
    caller can fall back to a static reference image.
    """
    clients = list(viewer.server.get_clients().values())
    if not clients:
        return None, None
    client = clients[0]
    width, height = _viewport(client)
    scale = min(1.0, float(max_side) / max(width, height))
    frame = client.get_render(max(8, int(height * scale)), max(8, int(width * scale)),
                              transport_format="jpeg", timeout=timeout)
    try:
        import io

        from PIL import Image
    except ImportError:
        return None, None
    image = Image.fromarray(np.asarray(frame))
    if image.mode != "RGB":
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/jpeg"


def ask(instruction, summary, image_b64=None, image_mime="image/png", key=None, mode=None, timeout=60):
    key = key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("请先设置 DEEPSEEK_API_KEY。")
    chosen = mode or classify(instruction)
    payload = build_payload(instruction, summary, chosen, image_b64, image_mime)
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(API_URL, data=body,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=timeout) as response:
            data = json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"DeepSeek HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
    except (error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"DeepSeek 网络失败或超时：{exc}") from exc
    choice = data["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError("模型未返回完整回答，请缩短输入后重试。")
    try:
        reply = json.loads(choice["message"]["content"])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"模型返回的不是 JSON：{choice['message']['content'][:200]}") from exc
    actions = reply.get("actions") or []
    if not isinstance(actions, list):
        raise RuntimeError("actions 必须是列表。")
    result_mode = reply.get("mode") or ("plan" if actions else "answer")
    if result_mode == "plan" and not actions:
        result_mode = "answer"
    return {"mode": result_mode, "reply": str(reply.get("reply") or reply.get("message") or ""),
            "actions": actions, "routed_mode": chosen, "usage": data.get("usage"),
            "finish_reason": choice.get("finish_reason")}


def viewer_objects(viewer):
    """Collect label, centroid, bounds and size for every loaded candidate."""
    rows = []
    for label, state in viewer.object_states.items():
        pose = state.pose()
        xyz = state.original["xyz"]
        rows.append({"label": label, "centroid": pose["centroid"],
                     "bounds": [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
                     "gaussians": int(len(xyz)),
                     "moved": bool(np.any(np.abs(state.translation) > 1e-7)
                                   or np.any(np.abs(state.rotation - np.eye(3)) > 1e-7))})
    return rows


def attach_chat(viewer, image_path=None):
    """Add a conversation panel that answers questions and forwards edit plans."""
    from pathlib import Path

    path = image_path or os.environ.get("OPENROOM_SCENE_IMAGE")
    fallback_b64 = fallback_mime = None
    if path and Path(path).exists():
        fallback_b64, fallback_mime, _ = encode_image(path)

    history = []
    with viewer.server.gui.add_folder("场景对话"):
        viewer.server.gui.add_markdown(
            "问场景问题会得到中文回答；直接下修改指令会转成操作计划并执行。"
            "每次发送都会重新截取当前视角。"
            + ("无法截图时退回静态参考图。" if fallback_b64 else ""))
        text = viewer.server.gui.add_text("问题或指令", initial_value="", multiline=True)
        run = viewer.server.gui.add_button("发送")
        status = viewer.server.gui.add_markdown("例如：桌面上有什么？笔记本在鼠标左边还是右边？把笔记本向右移动 0.05。")

    @run.on_click
    def on_send(_):
        instruction = text.value.strip()
        if not instruction:
            status.content = "请输入内容。"
            return
        run.disabled = True
        try:
            with viewer.lock:
                objects = viewer_objects(viewer)
            observer = getattr(viewer, "observer_position", None)
            clients = list(viewer.server.get_clients().values())
            if clients:
                live = np.asarray(clients[0].camera.position, dtype=float)
                if np.any(np.abs(live) > 1e-9):
                    observer = live
            view_dir = None
            if observer is not None and objects:
                target = np.mean([row["centroid"] for row in objects], axis=0)
                view_dir = [float(v) for v in (target - np.asarray(observer, dtype=float))]
            summary = describe(objects, plane_normal=getattr(viewer, "plane_normal", None),
                               observer=view_dir,
                               scene_name=os.environ.get("OPENROOM_SCENE_NAME"),
                               gaussian_total=sum(row["gaussians"] for row in objects))
            summary["recent_dialogue"] = history[-6:]
            status.content = "正在截取当前视角…"
            image_b64 = image_mime = None
            try:
                image_b64, image_mime = capture_frame(viewer)
            except Exception:
                image_b64 = image_mime = None
            if image_b64 is None:
                image_b64, image_mime = fallback_b64, fallback_mime
                summary["image_source"] = "static_reference" if image_b64 else "none"
            else:
                summary["image_source"] = "live_viewport"
            status.content = "正在请求 DeepSeek…"
            result = ask(instruction, summary, image_b64=image_b64, image_mime=image_mime or "image/png")
            reply = result["reply"]
            if result["mode"] == "plan" and result["actions"]:
                from .language_agent import execute_actions
                with viewer.lock:
                    done = execute_actions(viewer, result["actions"])
                reply = (reply + "\n\n" if reply else "") + "\n".join(done)
            status.content = reply
            history.extend([{"instruction": instruction, "reply": reply}])
            del history[:-6]
            text.value = ""
        except Exception as exc:
            status.content = f"未完成：{exc}"
        finally:
            run.disabled = False
