#!/usr/bin/env python3
"""Talk to a scene without opening the viewer.

Loads candidate objects from a query manifest (or a hand-written JSON list),
optionally attaches one rendered frame, then either asks the conversation layer a
question or issues an edit instruction. --dry-run prints the exact request that
would be sent, so the prompt can be checked without an API key.

    python scripts/scene_chat_cli.py --manifest result/manifest.json \
        --image data/processed/desk02/images/frame_00001.png \
        --instruction "这个场景里有什么？它们在什么位置？"

    python scripts/scene_chat_cli.py --objects objects.json --instruction "把笔记本向右移动 0.05" --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openroom3d.scene_chat import ask, build_payload, classify, describe, encode_image


def from_manifest(path: Path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    objects = []
    for row in manifest.get("candidates", []):
        centroid = row.get("centroid") or row.get("obb_center")
        if not centroid:
            continue
        bounds = row.get("bounds") or row.get("obb_bounds")
        extent = row.get("aabb_extent")
        if bounds is None and extent and len(extent) == 3:
            half = [float(v) / 2.0 for v in extent]
            bounds = [[float(centroid[i]) - half[i] for i in range(3)],
                      [float(centroid[i]) + half[i] for i in range(3)]]
        objects.append({"label": row.get("viewer_label") or row.get("label") or row.get("candidate_id"),
                        "centroid": centroid, "bounds": bounds,
                        "gaussians": row.get("num_gaussians") or row.get("count"),
                        "moved": bool(row.get("moved"))})
    return objects, manifest


def from_objects(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["objects"] if isinstance(data, dict) and "objects" in data else data
    plane_normal = data.get("plane_normal") if isinstance(data, dict) else None
    return rows, plane_normal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, help="candidate manifest.json from prepare_query_object.py")
    parser.add_argument("--objects", type=Path, help="JSON list of {label, centroid, bounds?, gaussians?}")
    parser.add_argument("--image", type=Path, help="rendered frame to attach (png/jpg)")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--mode", choices=("answer", "plan"), help="override the local routing")
    parser.add_argument("--plane-normal", help="comma separated, e.g. 0,0,1")
    parser.add_argument("--plane-offset", type=float, help="signed distance of the table plane from origin")
    parser.add_argument("--observer", help="viewing direction on the table plane, e.g. 0,1,0 means looking along +Y")
    parser.add_argument("--scene-name")
    parser.add_argument("--step", type=int)
    parser.add_argument("--dry-run", action="store_true", help="print the payload instead of calling the API")
    parser.add_argument("--show-summary", action="store_true", help="print the scene summary only")
    args = parser.parse_args()

    if not args.manifest and not args.objects:
        raise SystemExit("需要 --manifest 或 --objects")

    plane_normal = None
    if args.manifest:
        objects, manifest = from_manifest(args.manifest)
        plane_normal = manifest.get("plane_normal")
        args.scene_name = args.scene_name or manifest.get("scene")
    else:
        objects, plane_normal = from_objects(args.objects)
    if args.plane_normal:
        plane_normal = [float(v) for v in args.plane_normal.split(",")]

    observer = [float(v) for v in args.observer.split(",")] if args.observer else None
    summary = describe(objects, plane_normal=plane_normal, plane_offset=args.plane_offset,
                       scene_name=args.scene_name, step=args.step, observer=observer)
    mode = args.mode or classify(args.instruction)

    if args.show_summary or args.dry_run:
        print("--- 场景摘要 ---")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"--- 路由：{mode}（原因：{'含操作动词' if mode == 'plan' else '疑问/陈述'}）")

    image_b64 = image_mime = image_size = None
    if args.image:
        image_b64, image_mime, image_size = encode_image(args.image)
        if image_size:
            print(f"--- 图像：{image_size[0]}x{image_size[1]} {image_mime}，base64 {len(image_b64) // 1024} KB")
    if args.dry_run:
        payload = build_payload(args.instruction, summary, mode, image_b64, image_mime or "image/png")
        content = payload["messages"][1]["content"]
        size = len(json.dumps(content, ensure_ascii=False))
        print("--- 请求 ---")
        print(f"model={payload['model']} thinking={payload['thinking']} response_format={payload['response_format']}")
        print(f"system prompt 字符数: {len(payload['messages'][0]['content'])}")
        print(f"user 内容字符数: {size}（含图像 base64 {len(image_b64) if image_b64 else 0}）")
        if isinstance(content, list):
            print(f"图像块: {content[0]['type']}, 文本块: {content[1]['type']}")
        print("--- user 文本 ---")
        print(content if isinstance(content, str) else content[1]["text"])
        return

    result = ask(args.instruction, summary, image_b64=image_b64, image_mime=image_mime or "image/png", mode=mode)
    print(f"--- 结果（路由 {result['routed_mode']} → 返回 {result['mode']}）---")
    print(result["reply"])
    if result["actions"]:
        print("--- 动作 ---")
        for action in result["actions"]:
            print(json.dumps(action, ensure_ascii=False))
    if result.get("usage"):
        print(f"tokens: {result['usage']}")


if __name__ == "__main__":
    main()
