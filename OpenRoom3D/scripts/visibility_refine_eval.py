#!/usr/bin/env python3
"""Test whether multi-view visibility gating improves text-based selection.

Renders the training views, counts in how many of them each Gaussian actually
contributes, then damps or drops the text scores of Gaussians that only appear
in a handful of views. Selection IoU, laptop AP and off-mask weight are compared
against the ungated baseline with the same folding as scripts/evaluate_run.py.
Masks are SAM 2 propagations, so this measures agreement, not ground truth.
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
from evaluate_run import SCHEMES, text_selection
from export_query_gaussians import _score_in_chunks
from openroom3d.gaussian_scene import load_cameras, load_gaussians, render
from query_negatives import without_query
from select_by_masks import accumulate, evaluate, hull_support
from trusted_scene import eval_setup
from query_negatives import DEFAULT_NEGATIVES


@torch.no_grad()
def view_counts(gaussians, views, K, width, height, weight_eps=1e-3):
    counts = torch.zeros(len(gaussians["means"]), device=gaussians["means"].device)
    weights = torch.zeros_like(counts)
    for index, camera in views:
        fragment = render(gaussians, camera["c2w"], K, width, height)
        owner, weight = fragment["gaussian"], fragment["weight"]
        weights.index_add_(0, owner, weight)
        seen = torch.unique(owner[weight > weight_eps])
        counts[seen] += 1
    return counts.cpu().numpy(), weights.cpu().numpy()


def gate(scores, counts, mode, value):
    if mode == "drop":
        return np.where(counts < value, 0.0, scores).astype(np.float32)
    if mode == "soft":
        ceiling = max(float(np.percentile(counts, 95)), 1.0)
        factor = np.clip(counts / ceiling, 0.0, 1.0) ** value
        return (scores * factor).astype(np.float32)
    if mode == "scaled":
        return (scores / (1.0 + value / (counts + 1.0))).astype(np.float32)
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/desk02"))
    parser.add_argument("--masks", type=Path, default=Path("outputs/objects/laptop_sam2/tracking/masks"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--stride", type=int, default=3, help="use every Nth training view for the count")
    args = parser.parse_args()

    run = args.config.parent
    _, pipeline, _, _ = eval_setup(args.config, test_mode="test")
    model = pipeline.model
    encode = lambda text: model.text_encoding_func([q.strip() for q in text.split(",")]).to(model.means.device)
    scores = {}
    for scheme, (mode, negatives) in SCHEMES.items():
        query = "laptop"
        scores[scheme, query] = _score_in_chunks(model, encode(query), encode(without_query(negatives, query)),
                                                 .05, 16384, mode).cpu().numpy()
        scores[scheme, "television"] = _score_in_chunks(model, encode("television"),
                                                       encode(without_query(negatives, "television")),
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
    subset = train[::args.stride]

    counts, weights = view_counts(gaussians, subset, K, args.width, height)
    total_views = len(subset)

    foreground, background = accumulate(gaussians, train, K, args.width, height, args.masks, 1, 2)
    ownership = foreground / (foreground + background).clamp_min(1e-8)
    support, seen = hull_support(gaussians["means"].detach(), train, K, args.width, height, args.masks, 6)
    core = (ownership >= .85) & (foreground >= .05) & (support >= .95) & (seen >= 5)
    label = core.cpu().numpy()

    result = {"config": str(args.config), "views_sampled": total_views,
              "counts_histogram": {str(int(k)): int(v) for k, v in
                                   zip(*np.unique(np.clip(counts, 0, total_views), return_counts=True))},
              "variants": {}}

    variants = [("baseline", None, None)]
    for threshold in (2, 5, 10):
        variants.append((f"drop_lt{threshold}", "drop", threshold))
    for power in (1.0, 2.0):
        variants.append((f"soft_p{power}", "soft", power))

    for name, mode, value in variants:
        gated = scores["default", "laptop"] if mode is None else gate(scores["default", "laptop"], counts, mode, value)
        row = {"kept_ge05": int((gated >= .5).sum()),
               "average_precision": float(average_precision_score(label, gated))}
        try:
            row["text_selection"] = text_selection(gaussians, gated, fold, held, K, args.width, height, args.masks)
        except Exception as error:
            row["text_selection_error"] = f"{type(error).__name__}: {error}"
        result["variants"][name] = row

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {}
    for name, row in result["variants"].items():
        chosen = row.get("text_selection", {}).get("chosen", {})
        summary[name] = {"iou": round(chosen.get("iou", float("nan")), 4),
                         "ap": round(row["average_precision"], 4),
                         "outside": round(chosen.get("outside", float("nan")), 4),
                         "captured": round(chosen.get("captured", float("nan")), 4),
                         "count": chosen.get("count")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
