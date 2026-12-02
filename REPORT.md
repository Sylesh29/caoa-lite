# CAOA Lite: results report

> **Unofficial reimplementation on synthetic data.** Our numbers come from procedurally generated
> furniture scanned by a simulator; the paper's come from real ScanNet scans aligned to ShapeNet
> CAD models. They are **not comparable**; the comparison below is about whether the paper's
> *qualitative findings* reproduce, not about matching accuracy.

Run: `20261202-115436-small` · config `small` · seed 0 · git `no-commits-dirty` · 1600 train / 800 test objects · library 320 CAD models (test objects use CAD shapes unseen in training).

Accuracy is Scan2CAD alignment accuracy (correct if translation ≤ 20 cm, rotation ≤ 20° with
symmetry-aware error, scale ≤ 20 %). Cells show mean ± sd over seeds, then a 95 % bootstrap CI
(1000 resamples over test objects, pooled across seeds).

## Table A: alignment accuracy (predicted segmentation)

Mirrors paper Table 1. `nn` = CAD retrieved by nearest neighbour within the class; `oracle` = ground-truth CAD.

| Variant | Seeds | Class avg (nn) | Overall (nn) | Class avg (oracle) | Overall (oracle) | Paper class avg | Paper overall |
|---|---|---|---|---|---|---|---|
| ICP baseline (PCA init + multi-start ICP, no learning) | 1 | n/a | n/a | 30.8 [28.0, 33.8] | 33.0 [29.9, 36.2] | - | - |
| OCAM, no completion | 3 | 14.8 ± 0.7 [13.6, 16.0] | 16.4 ± 0.8 [15.0, 18.0] | 19.0 ± 0.6 [17.8, 20.1] | 21.3 ± 0.6 [19.7, 22.9] | 48.63 | 60.92 |
| OCAM + completion | 3 | 14.4 ± 0.3 [13.2, 15.7] | 15.5 ± 0.4 [14.1, 17.0] | 18.4 ± 0.4 [17.2, 19.5] | 20.5 ± 0.5 [18.9, 22.1] | 67.45 | 75.83 |
| OCAM + completion + SEM | 3 | 14.1 ± 0.3 [13.0, 15.2] | 15.8 ± 0.3 [14.3, 17.1] | 18.1 ± 0.4 [17.0, 19.3] | 20.4 ± 0.4 [18.8, 22.0] | 69.17 | 77.51 |
| OCAM + completion (with context) + SEM | 1 | 27.3 [24.4, 30.3] | 27.9 [24.5, 30.9] | 31.8 [28.9, 34.7] | 33.4 [30.2, 36.6] | - | - |
| OCAM + completion + SEM + symmetry-aware L1 | 1 | 14.2 [12.0, 16.2] | 15.8 [13.1, 18.1] | 18.5 [16.3, 20.5] | 20.8 [17.9, 23.2] | - | - |
| OCAM + completion trained on PCN-style data | 1 | 12.1 [10.2, 14.0] | 13.9 [11.4, 16.3] | 18.1 [16.1, 20.1] | 20.8 [18.0, 23.6] | - | - |

Paper numbers are quoted from CAOA Table 1 (ScanNet val, 312 scenes, predicted segmentation). The ICP baseline is learning-free and uses the oracle CAD only.

## Table B: completion quality

Mirrors paper Table 2. Chamfer distance between the completed cloud and points sampled on the
ground-truth posed CAD, on the test split, in metric units: CD-L1 in m × 10⁻³, CD-L2 in m² × 10⁻³.
Lower is better. We do not quote the paper's Table 2 values (different data and normalisation).

| Completion model | CD-L1 (gt seg) | CD-L2 (gt seg) | CD-L1 (predicted seg) | CD-L2 (predicted seg) |
|---|---|---|---|---|
| No completion (partial scan itself) | 147.9 | 162.4 | 167.3 | 163.4 |
| PCN-style training data, object only | 144.4 | 135.7 | 216.1 | 187.4 |
| SN Indoor-style training data, object only | 132.8 | 89.7 | 132.7 | 81.1 |
| SN Indoor-style, with context | 107.5 | 45.4 | 111.1 | 46.5 |

## Table C: accuracy vs segmentation quality

Same trained models, test objects segmented three ways (`gt`; `mild`: 5 % bleed + 5 % dropped;
`predicted`: 15 % bleed + a contiguous 20 % chunk dropped). Class avg / overall, nn retrieval
(ICP: oracle CAD). The paper reports 69.17 / 77.51 with Spherical Mask segmentation and
78.15 / 86.54 with ground-truth segmentation (about +9 points).

| Variant | gt | mild | predicted | gt − predicted (class avg) |
|---|---|---|---|---|
| ICP baseline (PCA init + multi-start ICP, no learning) | 35.2 / 37.0 | 34.8 / 36.5 | 30.8 / 33.0 | +4.4 |
| OCAM, no completion | 19.5 / 20.3 | 19.3 / 20.5 | 14.8 / 16.4 | +4.7 |
| OCAM + completion + SEM | 15.5 / 17.2 | 16.2 / 18.0 | 14.1 / 15.8 | +1.4 |
| OCAM + completion (with context) + SEM | 30.2 / 31.5 | 31.0 / 31.8 | 27.3 / 27.9 | +2.9 |

## Do the paper's findings reproduce?

* **Completion helps most.** Paper: +18.8 class avg (48.63 → 67.45). Ours (nn): -0.4. Direction does not agree, but the CIs overlap, so treat it as weak evidence.
* **SEM helps a little.** Paper: +1.7 (67.45 → 69.17). Ours (nn): -0.3. Direction does not agree, but the CIs overlap, so treat it as weak evidence.
* **Context in completion.** Ours: +13.2 class avg vs. object-only completion + SEM (one seed; the paper reports context as an optional input).
* **Segmentation errors hurt.** Paper: about −9 class avg from GT to predicted segmentation. Ours (completion + SEM): -1.4 going from `gt` to `predicted`.
* **Completion trained on PCN-style data.** Paper: alignment got *worse* than no completion. Ours: -2.7 class avg vs. no completion (one seed).
* **Symmetry-aware L1 (our extra flag).** +0.0 class avg vs. plain L1 (one seed).
* **Classical baseline.** ICP with the oracle CAD reaches 30.8 class avg; the full learned pipeline with oracle CAD reaches 18.1.

Numbers in this section are computed from the tables above by `caoa_lite/eval/report.py`.

## Budget sensitivity

The same code and test set with a larger CPU training budget (class avg, nn retrieval, predicted segmentation, mean over seeds). Ablation conclusions here depend on the budget.

| Variant | `small` (1600 train objects, completion 8 ep, OCAM 10 ep) | `small_long` (2000 train objects, completion 10 ep, OCAM 10 ep) |
|---|---|---|
| OCAM, no completion | 14.8 | 15.4 |
| OCAM + completion | 14.4 | 17.5 |
| OCAM + completion + SEM | 14.1 | 20.6 |
| OCAM + completion (with context) + SEM | 27.3 | 32.2 |
| OCAM + completion trained on PCN-style data | 12.1 | 13.8 |

Run `20261202-122319-small_long`: reproduce with `python -m caoa_lite.cli eval config=small_long`.

## Slices that averages hide

Overall accuracy (%), seed 0, predicted segmentation.

### Per class

| cls | n | ICP baseline | OCAM, no completion | OCAM + completion + SEM |
|---|---|---|---|---|
| bathtub | 59 | 30.5 | 11.9 | 8.5 |
| bed | 97 | 2.1 | 0.0 | 1.0 |
| bookshelf | 126 | 12.7 | 11.9 | 7.9 |
| cabinet | 120 | 19.2 | 0.0 | 4.2 |
| chair | 116 | 56.9 | 5.2 | 8.6 |
| lamp | 119 | 65.5 | 61.3 | 55.5 |
| sofa | 55 | 5.5 | 0.0 | 0.0 |
| table | 108 | 53.7 | 25.0 | 25.0 |

### Per difficulty

| difficulty | n | ICP baseline | OCAM, no completion | OCAM + completion + SEM |
|---|---|---|---|---|
| easy | 267 | 48.3 | 19.5 | 19.5 |
| medium | 267 | 32.2 | 15.4 | 13.5 |
| hard | 266 | 18.4 | 13.2 | 13.5 |

### Per symmetry type

| sym | n | ICP baseline | OCAM, no completion | OCAM + completion + SEM |
|---|---|---|---|---|
| none | 474 | 21.7 | 4.9 | 5.5 |
| 2fold | 127 | 32.3 | 11.8 | 8.7 |
| 4fold | 95 | 48.4 | 16.8 | 22.1 |
| inf | 104 | 71.2 | 71.2 | 63.5 |

![accuracy vs difficulty](docs/figures/acc_vs_difficulty.png)

![error histograms](docs/figures/error_histograms.png)

For OCAM + completion + SEM, the individual criteria pass at: translation 40.0 %, rotation 33.2 %, scale 93.4 %.

## Module metrics

* SEM binary symmetry accuracy: train shapes 99.2 %, unseen test shapes 91.2 % (44 % of library shapes are symmetric). Paper: 95.8 %.

| Retrieval query cloud | top-1 exact CAD (gt seg) | top-1 (predicted seg) | CD-L1 retrieved vs GT CAD ×10⁻³ (predicted) |
|---|---|---|---|
| partial scan | 6.6 % | 6.1 % | 87.2 |
| completed (object only) | 4.8 % | 3.8 % | 97.9 |
| completed (with context) | 4.9 % | 2.6 % | 93.7 |
| completed (PCN-style) | 6.8 % | 3.1 % | 104.5 |

Top-1 counts only the exact library shape; procedural variants of a class are often near-duplicates, so the Chamfer column is the more useful measure of retrieval quality.

## Runtime

Median ms per object at batch size 1 on this machine (cpu, 8 threads). The paper's numbers are on a GPU, so only the order of magnitude is comparable.

| Stage | Ours (ms) | Paper (ms) |
|---|---|---|
| Completion | 4.8 | 10.3 |
| Retrieval | 2.8 | - |
| Pose (OCAM) | 4.2 | 3.5 |
| ICP baseline | 63.6 | - |

Total experiment time: 26.2 min (training 21.0 min).

## Qualitative results

![qualitative](docs/figures/qualitative.png)

### 10 worst failures (OCAM + completion + SEM, seed 0)

![worst failures](docs/figures/worst_failures.png)

| # | Class | Symmetry | Difficulty | t err (m) | R err (°) | s err | Retrieved exact CAD |
|---|---|---|---|---|---|---|---|
| 1 | bookshelf | none | easy | 0.33 | 180 | 0.16 | no |
| 2 | bookshelf | none | easy | 0.43 | 180 | 0.05 | yes |
| 3 | sofa | none | medium | 0.57 | 180 | 0.12 | no |
| 4 | cabinet | none | easy | 0.35 | 180 | 0.23 | no |
| 5 | sofa | none | hard | 1.09 | 179 | 0.14 | no |
| 6 | bookshelf | none | easy | 0.14 | 178 | 0.12 | no |
| 7 | bookshelf | none | easy | 0.36 | 178 | 0.13 | no |
| 8 | bookshelf | none | easy | 0.22 | 178 | 0.05 | no |
| 9 | chair | none | hard | 0.22 | 177 | 0.15 | no |
| 10 | bookshelf | none | easy | 0.14 | 177 | 0.12 | no |

Of the 534 rotation failures, 74 % are on non-symmetric shapes; 23 % are near-180° flips (> 150°), and the median rotation error among them is 78°. The worst failures (above) are mostly flips.

## Caveats

* Synthetic data only: procedural furniture, simulated ray-cast scans, simulated segmentation errors.
* Every learned module is a lightweight stand-in (see README, *Substitutions*).
* The `small` config is sized for a laptop CPU (512-point scans, 256-point pose inputs, ~10 epochs);
  absolute accuracies will move with the `full` config.
* Context, symmetry-aware L1 and PCN-style rows use one seed; their CIs reflect test-set sampling only.
