#!/usr/bin/env python3
"""Check whether the visibility gate composes with other score post-processing.

Two questions in one run:
1. Does the gate stack with hard dropping of barely-seen Gaussians, and with the
   legacy softmax score mode?
2. Does the gate behave sanely on queries other than the one that has masks?
   Those words have no masks, so only selection size and cluster shape are reported.

Masks are SAM 2 propagations, so the laptop numbers measure agreement only.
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

OTHER_QUERIES = ("keyboard", "cup", "bottle", "mouse")


@torch.no_grad()
def view_counts(gaussians, views, K, width, height, weight_eps=1e-3):
    counts = torch.zeros(len(gaussians["means"]), device=gaussians["means"].device)
    for _, camera in views:
        fragment = render(gaussians, camera["c2w"], K, width, height)
        owner, weight = fragment["gaussian"], fragment["weight"]
        counts[torch.unique(owner[weight > weight_eps])] += 1
    return counts.cpu().numpy()


def gate(scores, ramp, floor, drop_below, counts):
    out = scores * (floor + (1.0 - floor) * ramp)
    if drop_below:
        out = np.where(counts < drop_below, 0.0, out)
    return out.astype(np.float32)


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
    return dict(chosen_threshold=best, **rows[best])


def cluster_size(scores, xyz, threshold=0.5):
    chosen = np.flatnonzero(scores >= threshold)
    if len(chosen) < 8:
        return dict(ge_05=int(len(chosen)), largest=0)
    try:
        keep = largest_cluster(xyz[chosen])
    except ValueError:
        return dict(ge_05=int(len(chosen)), largest=0)
    return dict(ge_05=int(len(chosen)), largest=int(len(keep)))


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

    scores, raw = {}, {}
    for scheme, (mode, negatives) in SCHEMES.items():
        for word in ("laptop",) + OTHER_QUERIES:
            scores[scheme, word] = _score_in_chunks(model, encode(word), encode(without_query(negatives, word)),
                                                    .05, 16384, mode).cpu().numpy()
        raw[scheme] = True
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
    xyz = gaussians["means"].detach().cpu().numpy()

    counts_visible = view_counts(gaussians, train[::args.stride], K, args.width, height)
    ceiling = max(float(np.percentile(counts_visible, 95)), 1.0)
    ramp = np.clip(counts_visible / ceiling, 0.0, 1.0)

    foreground, background = accumulate(gaussians, train, K, args.width, height, args.masks, 1, 2)
    ownership = foreground / (foreground + background).clamp_min(1e-8)
    support, seen = hull_support(gaussians["means"].detach(), train, K, args.width, height, args.masks, 6)
    core = (ownership >= .85) & (foreground >= .05) & (support >= .95) & (seen >= 5)
    label = core.cpu().numpy()

    variants = [
        ("baseline", "default", 0.0, 0, False),
        ("gate0.5", "default", 0.5, 0, True),
        ("gate0.5+drop2", "default", 0.5, 2, True),
        ("gate0.5+drop5", "default", 0.5, 5, True),
        ("softmax+gate0.5", "legacy", 0.5, 0, True),
    ]

    result = {"config": str(args.config), "views_sampled": len(train[::args.stride]), "variants": {}}
    for name, scheme, floor, drop, use_gate in variants:
        base = scores[scheme, "laptop"]
        gated = base if not use_gate else gate(base, ramp, floor, drop, counts_visible)
        row = {"kept_ge05": int((gated >= .5).sum()),
               "average_precision": float(average_precision_score(label, gated))}
        selection = select(gaussians, gated, fold, held, K, args.width, height, args.masks)
        row["selection"] = selection
        others = {}
        for word in OTHER_QUERIES:
            word_scores = scores[scheme, word]
            word_gated = word_scores if not use_gate else gate(word_scores, ramp, floor, drop, counts_visible)
            others[word] = {"baseline": cluster_size(word_scores, xyz), "gated": cluster_size(word_gated, xyz),
                            "mean_score_baseline": float(word_scores.mean()),
                            "mean_score_gated": float(word_gated.mean())}
        row["other_queries"] = others
        result["variants"][name] = row

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'variant':18s} {'t':>4s} {'IoU':>7s} {'captured':>9s} {'outside':>8s} {'n':>6s} {'AP':>7s}")
    for name, row in result["variants"].items():
        sel = row["selection"] or {}
        print(f"{name:18s} {str(sel.get('chosen_threshold')):>4s} {sel.get('iou', float('nan')):7.4f} "
              f"{sel.get('captured', float('nan')):9.4f} {sel.get('outside', float('nan')):8.4f} "
              f"{str(sel.get('count')):>6s} {row['average_precision']:7.4f}")
    print()
    print(f"{'word':10s} {'变体':16s} {'ge0.5 基线→门控':>18s} {'最大簇 基线→门控':>18s}")
    for word in OTHER_QUERIES:
        for name in ("baseline", "gate0.5", "gate0.5+drop2"):
            o = result["variants"][name]["other_queries"][word]
            b, g = o["baseline"], o["gated"]
            print(f"{word:10s} {name:16s} {b['ge_05']:8d}→{g['ge_05']:<8d} {b['largest']:8d}→{g['largest']:<8d}")


if __name__ == "__main__":
    main()
