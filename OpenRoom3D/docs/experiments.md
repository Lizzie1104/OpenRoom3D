# Measurements and limitations

These measurements are from the retained experiments. The overlap metric compares rendered selections to propagated SAM 2 masks, without human-labeled ground truth.

## Geometry and semantics

The baseline has 222,327 Gaussians. The project renderer produced a mean 31.24 dB on ten held-out views and 33.18 dB on 91 training views. A laptop-score threshold of 0.5 selected 74,721 points. Only 20.1% fell inside a high-confidence-cluster box, which is itself an approximate proxy. Thresholds of 0.6, 0.7 and 0.8 raised that fraction to 31.5%, 45.3% and 63.4%. An absent query still produced 11,012 responses over 0.5. Feature maps were 64 by 36 for 1280 by 720 images, limiting boundary resolution. A moving foreground occluder affected one frame.

## Segmentation

The largest cluster at score 0.8 supplied a box for frame 39. SAM 2.1 tracked masks through 101 images. Ownership used 91 training views. Threshold selection used a fold from those training views; the ten held-out views were used for reporting.

| Selection | Gaussians | IoU | Capture | Coverage | Off-mask weight |
|---|---:|---:|---:|---:|---:|
| Text ≥ 0.5 | 74,721 | 0.079 | 0.903 | 1.000 | 0.919 |
| Text + largest cluster | 13,427 | 0.734 | 0.784 | 0.892 | 0.217 |
| SAM ownership ≥ 0.85 | 14,238 | 0.428 | 0.921 | 0.985 | 0.576 |
| Ownership ≥ 0.85 and hull ≥ 0.95 | 13,200 | 0.811 | 0.844 | 0.900 | 0.132 |
| Above + radius 0.02 recovery | 13,383 | 0.782 | 0.863 | 0.926 | 0.183 |
| Above + radius 0.08 recovery | 13,789 | 0.681 | 0.893 | 0.956 | 0.305 |

The stricter selection removes much of the table contamination. Recovery fills parts of the palm rest but reintroduces background. The later rerun below uses the same ownership and hull thresholds for all three models.

| Metric | Original | Retrained control | Retrained with scale regularization |
|---|---:|---:|---:|
| Held-out PSNR, project renderer | 31.24 | 31.12 | 30.89 |
| Held-out PSNR, Nerfstudio | unavailable | 30.72 | 30.41 |
| SSIM / LPIPS, Nerfstudio | unavailable | 0.952 / 0.089 | 0.951 / 0.095 |
| Gaussians | 222,327 | 218,753 | 177,871 |
| Aspect ratio greater than 100 | 52.4% | 51.8% | 0% |
| Selection IoU | 0.811 | 0.824 | 0.830 |
| Capture / coverage | 0.844 / 0.900 | 0.853 / 0.910 | 0.833 / 0.879 |
| Off-mask weight | 0.132 | 0.129 | 0.082 |

Scale regularization eliminated the most elongated Gaussians and reduced off-mask weight. Coverage declined and small holes remain. In the geometry-only reruns the displayed language scores were transferred from the original by nearest neighbor. They do not measure newly trained language features.

## Background

Around 98.5% of the original footprint had no direct surface observation. The baseline layer contains 9,488 Gaussians, of which 7,751 are inferred. Across 12 half-sized holes, extrapolation achieved 33.07 dB, smoothing 33.23 dB and a mean-color baseline 27.43 dB. The regularized scene has 9,088 background points, of which 7,410 are inferred; the same comparison produced 35.94, 36.08 and 27.58 dB. Validation at the size of the full footprint was not possible. Planar filling cannot recover hidden cables or accurate view-dependent highlights.

## Negative prompts and joint retraining

A jointly trained Feature Splatting model with scale regularization (`outputs/retrain_semantic_2026-11-02`) reached 30.33 dB, SSIM 0.951 and LPIPS 0.094 in the Nerfstudio evaluator. Using its own scores, text ≥ 0.8 plus the largest cluster reached IoU 0.749 with capture 0.510. Transferred scores reached 0.528 and 0.200. Its scores are broader: 52% of points exceed 0.5 for the laptop.

With the LERF pairwise minimum, the canonical phrases `things, stuff, texture` behave like `object` alone. Adding hand-written scene categories as negatives raised laptop average precision on the original checkpoint from 0.415 to 0.491 against the SAM 2 pseudo-label. It reduced the look-alike `television` responses from 195 to 16 and raised held-out IoU from 0.761 to 0.775. On the retrained model the IoU gain was small and average precision fell. Details are in that directory's `negatives/README.md`.

## Multi-seed ablation (2026-11-04)

Three seeds each of: no scale regularization with feature weight 1e-3; scale regularization with 1e-3; scale regularization with 1e-2. Evaluated with `scripts/evaluate_run.py`. Full table and per-seed values: [outputs/ablation_2026-11-04/README.md](../outputs/ablation_2026-11-04/README.md).

- The joint semantic model's lower AP (0.33) came from seed 42, which is the worst seed in all three configurations. Averaged over three seeds, scale regularization gives AP 0.493 ± 0.147, versus 0.491 for the September model.
- The seed standard deviation of AP is about 0.1, so single-run comparisons across training configurations are not meaningful.
- Scale regularization costs about 0.55 dB PSNR (30.83 ± 0.02 vs 30.27 ± 0.15). It removes 22% of Gaussians and every Gaussian with aspect ratio above 100. Selection metrics are equal or slightly better.
- A feature-loss weight of 1e-2 brings no clear gain over 1e-3.
- Paired on the same model, the scene negatives beat the legacy scoring on all 10 models for synonym AP, text-selection IoU and television false positives, and on 9 of 10 for laptop AP.

## Feature resolution 64 to 128 (2026-11-04)

The SAMCLIP cache was re-extracted with local MobileSAMV2 and DINOv2. The local models reproduce the supplied 64-wide cache exactly (cosine similarity 1.0000). The new cache is 128 wide, with an object-level resolution of 256, and lives in `data/processed/desk02_feat128`. Training was the same as in the multi-seed ablation, with 3 seeds per configuration. Details are in [outputs/feat128_2026-11-04/README.md](../outputs/feat128_2026-11-04/README.md).

- Text-selection held-out IoU rises about 0.019 for both configurations, and is higher in 5 of 6 same-seed pairs.
- Laptop AP rises from 0.434 to 0.499 without scale regularization and is unchanged with it (0.493 to 0.496). The seed standard deviation roughly halves in both configurations.
- PSNR, LPIPS and SAM ownership IoU are unchanged.
- Television false positives on the scale-regularized model rise from 3 to 120 of about 180k Gaussians.
- Resolution is part of the semantic bottleneck, but a modest one.

## Screen-type negatives (2026-11-05)

`monitor, screen` were added to the default scene negatives after a paired test on all 16 saved models; details are in [outputs/negatives_screen_2026-11-05/README.md](../outputs/negatives_screen_2026-11-05/README.md).

- Laptop AP rose on 15 of 16 models (mean +0.007).
- Points scoring 0.5 or more fell on every model, both for television (mean 48 to 5) and for unrelated absent queries: smartphone by 554, tablet by 1174, printer by 2035.
- Text-selection IoU was unchanged (mean −0.001), and capture fell by 0.017 because some laptop-screen points now prefer "screen".
- Tablet still scores at least 0.5 on about 7.5k Gaussians. This is a CLIP look-alike limit that negatives do not solve.
- Earlier `eval/*.json` files used the previous defaults.

## Multi-view visibility gate (2026-11-15, re-measured 2026-11-23)

Text scores are damped by how many training views actually render each Gaussian:
`score' = score × (floor + (1 − floor) × clip(views / p95(views), 0, 1))`. `--visibility-gate` on
`scripts/export_query_gaussians.py` sets the floor (0 disables), `--visibility-stride` samples every Nth
training view. Only the self-implemented renderer is used; no retraining and no new dependency.

On the September model, `floor = 0.5`, held-out agreement with the SAM 2 masks:

| Selection | IoU | captured | coverage | off-mask weight | AP |
|---|---:|---:|---:|---:|---:|
| Text ≥ t + largest cluster | 0.7736 | 0.5423 | 0.8531 | 0.1347 | 0.4865 |
| With gate 0.5 | 0.7868 | 0.6188 | 0.8686 | 0.1370 | 0.6107 |

Three independent 30k retrains reproduce the geometry closely (PSNR 30.780 ± 0.024, SSIM 0.9520 ± 0.0000,
LPIPS 0.0885 ± 0.0005) but the semantic score varies a lot: laptop AP 0.4055 ± 0.1239. The gate raises the
mean to 0.5569 and cuts the spread by 36% (± 0.0798), so it reduces seed noise as well as lifting the mean.

Supporting sweeps (`sweep_*.json`, `combo_original.json`):

- AP peaks at `floor = 0.5` on all three models, while selection IoU keeps rising as the floor drops and
  capture keeps rising as it grows. Choosing the floor by IoU alone lands on a 0.51-capture configuration,
  so AP is the usable criterion.
- The gate does not stack with hard dropping of barely-seen Gaussians: adding `drop_lt2` or `drop_lt5`
  leaves IoU, capture and off-mask weight unchanged and lowers AP by 0.001.
- With the legacy softmax score mode the gate still reaches only 0.5284, well below pairwise-min at 0.6107.
- On queries without masks the selection shrinks consistently: keyboard 11,052 → 5,215, bottle
  21,524 → 6,953, mouse 2,780 → 919; an absent query (cup) stays at 0. The bottle case is a large tabletop
  false positive being suppressed, not just floaters.

