# CAOA Lite

**An unofficial, clean-room, reproducible prototype of _CAOA: Completion-Assisted Object-CAD Alignment_
(Kumar, Kamal, Prabhakaran, 3DV 2026, [arXiv 2606.18429](https://arxiv.org/abs/2606.18429)).**

CAOA aligns CAD models to objects in a 3D scan. It first *completes* the partial object point cloud, then
retrieves a CAD model and regresses a 9 DoF pose (translation, rotation, per-axis scale) with a siamese network,
optionally conditioned on a symmetry embedding of the CAD model. This repo rebuilds that pipeline end to end on
synthetic data that runs on a laptop CPU, with a Scan2CAD-style evaluation harness, an ablation study that mirrors
the paper's tables, a live 3D demo and `.glb` export. It is not the authors' code, and its numbers are not
comparable to the paper's. What it shows is whether the paper's *findings* reproduce, inside a tested,
seeded pipeline.

![qualitative results](docs/figures/qualitative.png)

*Partial scan (black), completion (red), aligned CAD (gray), in the colour scheme of the paper's Figure 7.*

## Quickstart

```bash
python -m pip install -e ".[dev]"     # Python 3.10+; CPU torch is fine
make all                              # data -> train -> eval -> export -> report, under 30 min on a laptop CPU
make demo                             # http://localhost:8000
make test                             # 75 tests, about 1 min
```

On headless Linux, open3d needs a few system libraries first: `sudo apt-get install -y libegl1 libgl1 libgomp1`.

`make all` writes everything to `runs/<timestamp>-small/` (resolved config, git hash, seed, metrics, checkpoints,
logs, figures) and mirrors it to `runs/latest/`. It regenerates `REPORT.md` and `docs/figures/`. Without `make`:

```bash
python -m caoa_lite.cli all config=small
python -m caoa_lite.cli report run=runs/latest
python -m uvicorn demo.server:app --port 8000
```

Every command takes `key=value` overrides, e.g. `python -m caoa_lite.cli eval config=small ocam.epochs=20 data.n_train=4000`.
Configs: `tiny` (CI smoke test, about 1 min), `small` (CPU), `full` (GPU, paper-like sizes).

## Results (small config, synthetic data)

<!-- RESULTS:START -->
From `make all` on a laptop CPU (8 threads), **28.4 min from a clean clone** including dataset generation.
Class-average Scan2CAD alignment accuracy (%) with `predicted` segmentation, mean over seeds, 95 % bootstrap CI.
Full tables, slices and plots are in [REPORT.md](REPORT.md).

| Variant | Seeds | Ours, retrieved CAD | Ours, oracle CAD | Paper (ScanNet) |
|---|---|---|---|---|
| ICP baseline (no learning) | 1 | n/a | 30.8 [28.0, 33.8] | n/a |
| OCAM, no completion | 3 | 14.8 [13.6, 16.0] | 19.0 [17.8, 20.1] | 48.63 |
| OCAM + completion | 3 | 14.4 [13.2, 15.7] | 18.4 [17.2, 19.5] | 67.45 |
| OCAM + completion + SEM | 3 | 14.1 [13.0, 15.2] | 18.1 [17.0, 19.3] | 69.17 |
| OCAM + completion with context + SEM | 1 | **27.3** [24.4, 30.3] | **31.8** [28.9, 34.7] | n/a |
| OCAM + PCN-style completion | 1 | 12.1 [10.2, 14.0] | 18.1 [16.1, 20.1] | worse than no completion |

The numbers are **not comparable** with the paper's (synthetic data, lightweight stand-in models, CPU-sized training).
What the harness shows at this budget:

* **Context-aware completion is the one clear win:** +13 class avg over object-only completion, and the best
  completion quality (CD-L1 107 vs 133 × 10⁻³ m).
* **Completion trained on PCN-style clean data hurts.** Lowest accuracy of all variants, and its Chamfer error
  degrades most under segmentation noise (216 vs 144). This matches the paper's finding.
* **Object-only completion and SEM need more training budget.** In `small` their effect is within the CIs. With
  25 % more data and two more completion epochs (`config=small_long`, 37 min), the paper's ordering appears:
  no completion 15.4 → + completion 17.5 → + SEM 20.6 → context completion + SEM 32.2. See *Budget sensitivity*
  in REPORT.md.
* **Segmentation noise costs 1 to 5 points,** less than the paper's ~9, because the simulated errors are milder
  than real instance segmentation failures.
* **Learned pose regression is the bottleneck.** For completion + SEM, scale passes 93 % of the time but
  translation only 40 % and rotation 33 %. Non-symmetric objects are almost never aligned (5.5 %); the worst
  cases are front/back flips. A classical ICP baseline beats every learned variant except context completion.
<!-- RESULTS:END -->

## What is in the box

```
caoa_lite/
  data/procedural.py       parametric furniture (8 classes x 40 variants, watertight, metric, z up)
  data/symmetry.py         automatic none / 2-fold / 4-fold / inf labels from exact surface distances
  data/scan_sim.py         SN Indoor-style scanner: ray casting, jittered cameras, non-linear crops, noise
  data/scene.py            6 x 6 m rooms with 3-8 objects, context crops, segmentation-noise modes
  data/dataset.py          cached generation + torch Datasets for completion, symmetry and pose
  data/modelnet.py         optional ModelNet40 loader (never downloaded without asking)
  data/scan2cad_adapter.py schemas + clear errors for ScanNet / Scan2CAD / S2C Completion
  geometry/                9 DoF transforms, 6D rotations, Kabsch/Umeyama, batched Chamfer
  models/                  PointNet / DGCNN encoders, PCN-style completion, SEM, OCAM
  baselines/icp.py         learning-free PCA + multi-start ICP with scale
  eval/metrics.py          Scan2CAD accuracy with symmetry-aware rotation error, bootstrap CIs
  eval/report.py           REPORT.md tables, slices, plots
  experiments.py           the ablation driver; pipeline.py, retrieval.py, train.py, export.py, cli.py
demo/                      FastAPI + single-file three.js viewer
```

## Substitutions vs the paper

Each paper component has a lighter stand-in so the whole thing trains on a CPU. They are listed here so
nobody mistakes this for the paper's method.

| Paper | This repo | Why |
|---|---|---|
| ODGNet completion (CAPCM) | PCN-style encoder + coarse MLP + folding decoder | ODGNet needs custom CUDA ops; `models/completion.py` keeps the same interface (normalised xyz or xyz+flag in, cloud out) so ODGNet can be swapped in |
| MinkowskiEngine sparse-conv FCNN backbone (OCAM) | PointNet (DGCNN optional) in pure PyTorch | MinkowskiEngine is hard to install on Windows and on recent CUDA |
| Point Transformer V3 symmetry classifier (SEM) | Small PointNet binary classifier | Same task and inputs (CAD cloud, binary label), laptop-sized |
| Spherical Mask instance segmentation | Simulated segmentation noise (`gt`, `mild`, `predicted`) | No ScanNet yet; lets us measure how segmentation errors propagate |
| ShapeNet CAD + ScanNet scans + Scan2CAD poses | Procedural furniture, simulated scans, known poses | The real data is gated behind research agreements |
| PointNet++ descriptors for CAD retrieval | Completion-encoder features, best of 12 yaw views, nearest neighbour within class | Reuses a trained encoder; no extra model |
| Learned rotation from data at scale | **Addition:** PCA yaw canonicalisation of the object inside OCAM (`ocam.canonical_yaw`) | With ~2k training objects and ~10 CPU epochs, a PointNet learns yaw poorly from scratch. In a development probe that fed OCAM ground-truth complete clouds with the oracle CAD, accuracy was 44.5 % after 20 epochs without it and 54.9 % after 10 epochs with it. Canonicalising the horizontal principal axis makes OCAM exactly yaw-equivariant up to a flip. Turn it off with `ocam.canonical_yaw=false` |

Other choices worth knowing:

* **Chamfer term in the OCAM loss** (paper Eq. 7) is computed between the CAD under the predicted pose and the CAD
  under the ground-truth pose, not against the partial scan, so it stays well defined for heavily cropped inputs.
  As in the paper, it is only on when SEM is on.
* **Context** follows the paper: points inside a box of (object dims + `r_ctxt`, default 1 m) around the object,
  flagged +1 (object) / -1 (context).
* **Symmetry-aware metric:** rotation error is the minimum over the CAD's symmetry group about the up axis (yaw
  ignored for `inf`). When a 90 deg element of a 4-fold group matches best, the x/y scales are compared swapped.
* **Unseen shapes at test time:** test rooms are built from CAD variants never used for training rooms.
* **Training data mixes segmentation modes**; Table A reports the `predicted` mode, which plays the role of
  the paper's Spherical Mask results. Table C sweeps all three modes.

## Plugging in real data

Nothing gated is downloaded or committed. Once access is granted, place files under `data/real/`:

| Dataset | Files the adapter expects | Access |
|---|---|---|
| ScanNet v2 | `scannet/scans/<scene_id>/<scene_id>_vh_clean_2.ply`, `<scene_id>_vh_clean_2.0.010000.segs.json`, `<scene_id>.aggregation.json` | Terms-of-use form |
| Scan2CAD | `scan2cad/full_annotations.json` (per scan: `id_scan`, scan `trs`, `aligned_models[]` with `catid_cad`, `id_cad`, `trs` = translation, quaternion rotation, scale, and `sym`) | Google form, approval by email |
| S2C Completion | `s2c_completion/S2CCompletion_annotations.json`, keyed by ScanNet scene id; each record carries `scannet_instance_id` (−1 means no matching instance) | [github.com/kumarhiranya/S2CCompletion](https://github.com/kumarhiranya/S2CCompletion) (annotations + annotation scripts) |
| ShapeNetCore v2 | `shapenet/ShapeNetCore.v2/<catid>/<id>/models/model_normalized.obj` | Gated (form asks for a PI / advisor) |

`caoa_lite/data/scan2cad_adapter.py` holds pydantic schemas for these files. `check_real_data()` reports what is
present, and `load_real_split()` raises a clear `DataNotFoundError` naming what is missing. The S2C Completion schema is
our reading of the released repo and **must be verified by hand** before the adapter is finished. The remaining work
is to emit samples in the same dict format as `data/dataset.py::generate_split`, after which every model, metric and report
runs unchanged. Scan2CAD's `__SYM_ROTATE_UP_{2,4,INF}` labels map directly to this repo's `2fold/4fold/inf`.

ModelNet40 is free (no gate) but large. `python -m caoa_lite.cli fetch_modelnet` prints the URL and the size the
server reports, and downloads only with `--yes`. Then set `data.use_modelnet=true`.

## Demo and export

`make demo` serves a single-page three.js viewer (no build step). It lets you pick a test room; set crop difficulty,
segmentation quality, model variant and retrieval mode; toggle the partial scan, completion, retrieved CAD, aligned
CAD and ground truth layers; and read per-object errors with pass/fail badges. Each request re-scans the room with
the chosen settings and runs the whole pipeline live.

`python -m caoa_lite.cli export` writes `runs/latest/export/scene.glb` (one node per object, named
`<class>_<index>`, plus floor and walls; opens in Unity, Blender or any glTF viewer), with `scan.ply` and `aligned.ply`.

## Reproducibility

* Every run directory holds `config.yaml` (fully resolved), `meta.json` (git hash, seed, timestamps),
  `logs/train.jsonl` (per-epoch losses), `results/records.jsonl` (one row per variant x seed x retrieval x
  segmentation mode x test object) and `results/summary.json`.
* Seeds drive data generation, sampling, initialisation and batching. `torch.use_deterministic_algorithms` is on.
  The generated dataset is cached under `data/cache/`, keyed by a hash of the data config.
* Verified end to end: two separate runs of the same config produced identical results, seed for seed.
* CI (`.github/workflows/ci.yml`) runs ruff and the full test suite on CPU, including a tiny end-to-end
  run (data -> train -> eval -> report -> export -> demo API).

## Citation

If you use this prototype, cite the paper it reimplements, and the datasets and methods it builds on.
Verify the entries against the published versions before use.

```bibtex
@inproceedings{kumar2026caoa,
  title     = {{CAOA} -- Completion-Assisted Object-{CAD} Alignment},
  author    = {Kumar, Hiranya Garbha and Kamal, Minhas and Prabhakaran, Balakrishnan},
  booktitle = {Thirteenth International Conference on 3D Vision (3DV)},
  year      = {2026},
  note      = {arXiv:2606.18429}
}
@inproceedings{avetisyan2019scan2cad,
  title = {{Scan2CAD}: Learning {CAD} Model Alignment in {RGB-D} Scans},
  author = {Avetisyan, Armen and Dahnert, Manuel and Dai, Angela and Savva, Manolis and Chang, Angel X. and Nie{\ss}ner, Matthias},
  booktitle = {CVPR}, year = {2019}
}
@inproceedings{dai2017scannet,
  title = {{ScanNet}: Richly-annotated {3D} Reconstructions of Indoor Scenes},
  author = {Dai, Angela and Chang, Angel X. and Savva, Manolis and Halber, Maciej and Funkhouser, Thomas and Nie{\ss}ner, Matthias},
  booktitle = {CVPR}, year = {2017}
}
@techreport{chang2015shapenet,
  title = {{ShapeNet}: An Information-Rich {3D} Model Repository},
  author = {Chang, Angel X. and others}, institution = {arXiv:1512.03012}, year = {2015}
}
@inproceedings{cai2024odgnet,
  title = {Orthogonal Dictionary Guided Shape Completion Network for Point Cloud},
  author = {Cai, Pingping and others}, booktitle = {AAAI}, year = {2024}
}
@inproceedings{yuan2018pcn,
  title = {{PCN}: Point Completion Network},
  author = {Yuan, Wentao and Khot, Tejas and Held, David and Mertz, Christoph and Hebert, Martial},
  booktitle = {3DV}, year = {2018}
}
```

Also used: PointNet (Qi et al., CVPR 2017), DGCNN (Wang et al., TOG 2019), the 6D rotation representation
(Zhou et al., CVPR 2019), open3d, trimesh, PyTorch.

## License

MIT for the code in this repo. The datasets above carry their own terms.
