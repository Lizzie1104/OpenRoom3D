#!/usr/bin/env python3
"""Compare multi-view consistency gating variants with a crash-safe selection.

Rendering the training views gives, per Gaussian, the number of views in which it
contributes. Several gentle gates then damp or drop the text scores of Gaussians
seen in very few views, and every variant (including the ungated baseline) is
scored with the same threshold sweep, largest-cluster rule and held-out mask
agreement. Masks are SAM 2 propagations, so this measures agreement only.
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
            scored = evaluate(gaussians, selected, held, K, width, height, masks)
            fold_score = evaluate(gaussians, selected, train_fold, K, width, height, masks)
        except Exception:
            continue
        rows[threshold] = dict(count=int(len(keep)), fold_iou=fold_score["iou"], **scored)
    if not rows:
        return {"chosen_threshold": None, "by_threshold": {}}
    best = max(rows, key=lambda t: rows[t]["fold_iou"])
    return {"chosen_threshold": best, "chosen": rows[best],
            "by_threshold": {str(t): r for t, r in rows.items()}}


def gate(scores, counts, mode, params):
    if mode is None:
        return scores
    if mode == "drop":
        return np.where(counts < params, 0.0, scores).astype(np.float32)
    power, floor = params
    ceiling = max(float(np.percentile(counts, 95)), 1.0)
    factor = floor + (1.0 - floor) * np.clip(counts / ceiling, 0.0, 1.0) ** power
    return (scores * factor).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/desk02"))
    parser.add_argument("--masks", type=Path, default=Path("outputs/objects/laptop_sam2/tracking/masks"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()

    run = args.config.parent
    _, pipeline, _, _ = eval_setup(args.config, test_mode="test")
    model = pipeline.model
    encode = lambda text: model.text_encoding_func([q.strip() for q in text.split(",")]).to(model.means.device)
    mode, negatives = SCHEMES["default"]
    scores = _score_in_chunks(model, encode("laptop"), encode(without_query(negatives, "laptop")),
                              .05, 16384, mode).cpu().numpy()
    del pipeline, model
    torch.cuda.empty_cache()

    gaussians = load_gaussians(run)
    cameras, K, _, (full_w, full_h) = load_cameras(args.data, run)
    factor = args.width / full_w
    height = int(round(full_h * factor))
    K = K.copy()
    K[:2] *= factor
    indexed = list(enumerate(cameras))
    train = [row for row in indexed if row[1]["split"] == "train"]
    held = [row for row in indexed if row[1]["split"] == "eval"]
    fold = train[::9]

    counts = view_counts(gaussians, train[::args.stride], K, args.width, height)

    foreground, background = accumulate(gaussians, train, K, args.width, height, args.masks, 1, 2)
    ownership = foreground / (foreground + background).clamp_min(1e-8)
    support, seen = hull_support(gaussians["means"].detach(), train, K, args.width, height, args.masks, 6)
    core = (ownership >= .85) & (foreground >= .05) & (support >= .95) & (seen >= 5)
    label = core.cpu().numpy()

    variants = [("baseline", None, None)]
    for threshold in (2, 3, 5):
        variants.append((f"drop_lt{threshold}", "drop", threshold))
    for power, floor in ((1.0, 0.5), (1.0, 0.7), (2.0, 0.5)):
        variants.append((f"soft_p{power}_floor{floor}", "soft", (power, floor)))

    result = {"config": str(args.config), "views_sampled": len(train[::args.stride]),
              "count_histogram": {str(int(k)): int(v) for k, v in zip(*np.unique(np.clip(counts, 0, 23), return_counts=True))},
              "variants": {}}
    for name, gate_mode, params in variants:
        gated = gate(scores, counts, gate_mode, params)
        result["variants"][name] = {
            "kept_ge05": int((gated >= .5).sum()),
            "average_precision": float(average_precision_score(label, gated)),
            "selection": select(gaussians, gated, fold, held, K, args.width, height, args.masks),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'variant':22s} {'t':>4s} {'IoU':>7s} {'captured':>9s} {'coverage':>9s} {'outside':>8s} {'n':>7s} {'AP':>7s}")
    for name, row in result["variants"].items():
        chosen = row["selection"].get("chosen", {})
        print(f"{name:22s} {str(row['selection'].get('chosen_threshold')):>4s} "
              f"{chosen.get('iou', float('nan')):7.4f} {chosen.get('captured', float('nan')):9.4f} "
              f"{chosen.get('coverage', float('nan')):9.4f} {chosen.get('outside', float('nan')):8.4f} "
              f"{str(chosen.get('count')):>7s} {row['average_precision']:7.4f}")


if __name__ == "__main__":
    main()
