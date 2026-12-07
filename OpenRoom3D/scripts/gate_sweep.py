#!/usr/bin/env python3
"""Sweep the visibility-gate strength and report whether it can be picked automatically.

For each gate floor the text scores are damped, the threshold is chosen on every
ninth training frame and the held-out agreement reported. The floor picked by the
training fold is then compared with the best floor on held-out views, so we know
whether a new scene needs manual tuning. Masks are SAM 2 propagations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_run import SCHEMES, THRESHOLDS
from export_query_gaussians import _score_in_chunks
from openroom3d.gaussian_scene import load_cameras, load_gaussians, render
from query_negatives import without_query
from select_by_masks import accumulate, evaluate, hull_support, largest_cluster
from trusted_scene import eval_setup


@torch.no_grad()
def view_counts(gaussians, views, K, width, height, weight_eps=1e-3):
    counts = torch.zeros(len(gaussians["means"]), device=gaussians["means"].device)
    for _, camera in views:
        fragment = render(gaussians, camera["c2w"], K, width, height)
        owner, weight = fragment["gaussian"], fragment["weight"]
        counts[torch.unique(owner[weight > weight_eps])] += 1
    return counts.cpu().numpy()


def select(gaussians, scores, train_fold, held, K, width, height, masks):
    xyz = gaussians["means"].detach().cpu().numpy()
    device = gaussians["means"].device
    rows = {}
    for threshold in THRESHOLDS:
        chosen = np.flatnonzero(scores >= threshold)
        if len(chosen) < 8:
            continue
        try:
            keep = chosen[largest_cluster(xyz[chosen])]
        except ValueError:
            continue
        if len(keep) == 0:
            continue
        selected = torch.zeros(len(xyz), dtype=torch.bool, device=device)
        selected[torch.as_tensor(keep, device=device)] = True
        try:
            held_score = evaluate(gaussians, selected, held, K, width, height, masks)
            fold_score = evaluate(gaussians, selected, train_fold, K, width, height, masks)
        except Exception:
            continue
        rows[threshold] = dict(count=int(len(keep)), fold_iou=fold_score["iou"], **held_score)
    if not rows:
        return None
    best = max(rows, key=lambda t: rows[t]["fold_iou"])
    return dict(chosen_threshold=best, **rows[best], by_threshold={str(t): r for t, r in rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/desk02"))
    parser.add_argument("--masks", type=Path, default=Path("outputs/objects/laptop_sam2/tracking/masks"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--floors", default="0,0.3,0.4,0.5,0.6,0.7,0.8")
    args = parser.parse_args()

    run = args.config.parent
    _, pipeline, _, _ = eval_setup(args.config, test_mode="test")
    model = pipeline.model
    encode = lambda text: model.text_encoding_func([q.strip() for q in text.split(",")]).to(model.means.device)
    mode, negatives = SCHEMES["default"]
    raw = _score_in_chunks(model, encode("laptop"), encode(without_query(negatives, "laptop")),
                           .05, 16384, mode).cpu().numpy()
    del pipeline, model
    torch.cuda.empty_cache()

    gaussians = load_gaussians(run)
    cameras, K, _, (full_w, full_h) = load_cameras(args.data, run)
    scale = args.width / full_w
    height = int(round(full_h * scale))
    K = K.copy()
    K[:2] *= scale
    train = [row for row in enumerate(cameras) if row[1]["split"] == "train"]
    held = [row for row in enumerate(cameras) if row[1]["split"] == "eval"]
    fold = train[::9]

    counts = view_counts(gaussians, train[::args.stride], K, args.width, height)
    ceiling = max(float(np.percentile(counts, 95)), 1.0)
    ramp = np.clip(counts / ceiling, 0.0, 1.0)

    foreground, background = accumulate(gaussians, train, K, args.width, height, args.masks, 1, 2)
    ownership = foreground / (foreground + background).clamp_min(1e-8)
    support, seen = hull_support(gaussians["means"].detach(), train, K, args.width, height, args.masks, 6)
    core = (ownership >= .85) & (foreground >= .05) & (support >= .95) & (seen >= 5)
    label = core.cpu().numpy()

    result = {"config": str(args.config), "views_sampled": len(train[::args.stride]), "floors": {}}
    for floor in [float(x) for x in args.floors.split(",")]:
        gated = (raw * (floor + (1.0 - floor) * ramp)).astype(np.float32)
        row = select(gaussians, gated, fold, held, K, args.width, height, args.masks)
        if row is None:
            result["floors"][str(floor)] = {"error": "no usable selection"}
            continue
        row["average_precision"] = float(average_precision_score(label, gated))
        result["floors"][str(floor)] = row

    usable = {k: v for k, v in result["floors"].items() if "error" not in v}
    if usable:
        fold_best = max(usable, key=lambda k: usable[k]["fold_iou"])
        held_best = max(usable, key=lambda k: usable[k]["iou"])
        result["fold_selected_floor"] = float(fold_best)
        result["held_out_best_floor"] = float(held_best)
        result["fold_selected_held_iou"] = usable[fold_best]["iou"]
        result["oracle_held_iou"] = usable[held_best]["iou"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'floor':>6s} {'t':>4s} {'foldIoU':>8s} {'IoU':>7s} {'captured':>9s} {'outside':>8s} {'n':>7s} {'AP':>7s}")
    for key, row in result["floors"].items():
        if "error" in row:
            print(f"{key:>6s}  {row['error']}")
            continue
        print(f"{key:>6s} {str(row['chosen_threshold']):>4s} {row['fold_iou']:8.4f} {row['iou']:7.4f} "
              f"{row['captured']:9.4f} {row['outside']:8.4f} {str(row['count']):>7s} {row['average_precision']:7.4f}")
    if usable:
        print(f"fold 选中 floor={result['fold_selected_floor']} -> held IoU {result['fold_selected_held_iou']:.4f}"
              f" | held 最优 floor={result['held_out_best_floor']} IoU {result['oracle_held_iou']:.4f}")


if __name__ == "__main__":
    main()
