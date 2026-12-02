"""Ablation runner: trains every module and evaluates every variant the report needs.

Outputs (under ``<run>/``):

``models/``                   checkpoints
``results/records.jsonl``     one row per (variant, seed, retrieval, seg mode, test object)
``results/summary.json``      completion Chamfer table, SEM / retrieval accuracy, runtime
``results/qualitative.npz``   inputs and predictions of the main variant for plots and the demo
``logs/train.jsonl``          per-epoch losses
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from caoa_lite.baselines.icp import icp_align
from caoa_lite.config import SEG_MODES, Config
from caoa_lite.data.dataset import (
    completion_inputs,
    library_split,
    load_or_build,
    prepare_context,
    prepare_partials,
)
from caoa_lite.data.symmetry import SYM_CLASSES
from caoa_lite.eval.metrics import alignment_errors, summarize
from caoa_lite.geometry.chamfer import chamfer_l1, chamfer_l2
from caoa_lite.pipeline import (
    MAIN_VARIANTS,
    VARIANTS,
    CAOAPipeline,
    complete,
    library_clouds,
    save_model,
    subsample,
)
from caoa_lite.retrieval import Retriever, completion_encode_fn
from caoa_lite.train import (
    build_ocam,
    predict_ocam,
    sem_accuracy,
    sem_embed,
    train_completion,
    train_ocam,
    train_sem,
)
from caoa_lite.utils import get_device, log, save_json, set_seed, timer


def _records(samples, pred: dict, meta: dict, shape_ids=None) -> list[dict]:
    out = []
    for i, smp in enumerate(samples):
        e = alignment_errors({"R": pred["R"][i], "s": pred["s"][i], "t": pred["t"][i]}, smp, smp["sym"])
        out.append(
            {
                **meta,
                "idx": i,
                "cls": smp["cls"],
                "sym": smp["sym"],
                "difficulty": smp["difficulty"],
                "shape_id": smp["shape_id"],
                "pred_shape_id": int(shape_ids[i]) if shape_ids is not None else smp["shape_id"],
                **e,
            }
        )
    return out


def _chamfer_table(pred: np.ndarray, gt: np.ndarray) -> dict:
    a, b = torch.as_tensor(pred), torch.as_tensor(gt)
    l1 = torch.cat([chamfer_l1(a[i : i + 64], b[i : i + 64], reduce=False) for i in range(0, len(a), 64)])
    l2 = torch.cat([chamfer_l2(a[i : i + 64], b[i : i + 64], reduce=False) for i in range(0, len(a), 64)])
    return {"cd_l1_x1e3": float(l1.mean() * 1e3), "cd_l2_x1e3": float(l2.mean() * 1e3)}


def run_icp(samples, partials: np.ndarray, cad_clouds: np.ndarray, workers: int = 8) -> dict:
    def one(i):
        return icp_align(partials[i], cad_clouds[samples[i]["shape_id"]])

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, range(len(samples))))
    return {k: np.stack([r[k] for r in res]) for k in ("R", "s", "t")}


def run_all(cfg: Config, run_dir: Path, variants: list[str] | None = None) -> None:
    device = get_device(cfg.device)
    set_seed(cfg.seed)
    stage_times: dict = {}
    models_dir, res_dir, log_path = run_dir / "models", run_dir / "results", run_dir / "logs" / "train.jsonl"
    res_dir.mkdir(parents=True, exist_ok=True)
    rec_path = res_dir / "records.jsonl"
    rec_path.unlink(missing_ok=True)
    log_path.unlink(missing_ok=True)

    def dump(recs):
        with open(rec_path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    with timer("data", stage_times):
        data = load_or_build(cfg)
    lib, train, test = data["library"], data["train"], data["test"]
    d = cfg.data
    N, n_pose = d.n_points, cfg.ocam.n_points
    with timer("prepare inputs", stage_times):
        cad_clouds = library_clouds(lib, d.n_cad)
        P_tr, _ = prepare_partials(train, N, "mix", cfg.seed)
        C_tr = prepare_context(train, N, cfg.seed)
        P_te = {m: prepare_partials(test, N, m, cfg.seed + 1)[0] for m in SEG_MODES}
        C_te = prepare_context(test, N, cfg.seed + 1)
        gt_tr = np.stack([s["gt"] for s in train])
        gt_te = np.stack([s["gt"] for s in test])
        cls_te = [s["cls"] for s in test]
        sid_tr = np.array([s["shape_id"] for s in train])
        sid_te = np.array([s["shape_id"] for s in test])
    summary: dict = {"n_train": len(train), "n_test": len(test), "n_library": len(lib)}

    # ------------------------------------------------ ICP baseline (oracle CAD, no learning)
    with timer("icp baseline", stage_times):
        for m in SEG_MODES:
            pred = run_icp(test, P_te[m], cad_clouds)
            dump(_records(test, pred, {"variant": "icp", "seed": 0, "retrieval": "oracle", "seg_mode": m}))
        log("ICP: " + json.dumps(summarize([json.loads(x) for x in open(rec_path)][-len(test) :])))

    # ------------------------------------------------ completion models
    comps = {}
    specs = {"sn_obj": (P_tr, None, train, gt_tr), "sn_ctx": (P_tr, C_tr, train, gt_tr)}
    if "pcn_train" in data:
        pcn = data["pcn_train"]
        P_pcn, _ = prepare_partials(pcn, N, "gt", cfg.seed)
        specs["pcn_obj"] = (P_pcn, None, pcn, np.stack([s["gt"] for s in pcn]))
    for name, (P, C, _, G) in specs.items():
        with timer(f"train completion {name}", stage_times):
            x, c, r = completion_inputs(P, C)
            y = (G - c[:, None]) / r[:, None, None]
            comps[name] = train_completion(x, y.astype(np.float32), cfg, device, cfg.seed, log_path, f"_{name}")
            save_model(comps[name], models_dir / f"completion_{name}.pt", {"name": name, "in_ch": x.shape[-1]})

    with timer("completion inference", stage_times):
        completed_tr = {n: complete(comps[n], P_tr, C_tr, device) for n in ("sn_obj", "sn_ctx")}
        if "pcn_obj" in comps:
            completed_tr["pcn_obj"] = complete(comps["pcn_obj"], P_tr, None, device)
        completed_te = {n: {m: complete(comps[n], P_te[m], C_te, device) for m in SEG_MODES} for n in comps}
    table_b = {}
    for m in ("gt", "predicted"):
        table_b[f"partial_input/{m}"] = _chamfer_table(P_te[m], gt_te)
        for n in comps:
            table_b[f"{n}/{m}"] = _chamfer_table(completed_te[n][m], gt_te)
    summary["table_b"] = table_b
    log("Table B: " + json.dumps({k: round(v["cd_l1_x1e3"], 2) for k, v in table_b.items()}))

    # ------------------------------------------------ SEM
    with timer("train sem", stage_times):
        sem = train_sem(library_split(lib, "train"), cfg, device, cfg.seed, log_path)
        save_model(sem, models_dir / "sem.pt")
        sem_probs, sem_embs = sem_embed(sem, cad_clouds, device)
        summary["sem"] = {
            "train_acc": sem_accuracy(sem, library_split(lib, "train"), d.n_cad, device),
            "test_acc": sem_accuracy(sem, library_split(lib, "test"), d.n_cad, device),
            "frac_symmetric": float(np.mean([s.symmetric for s in lib])),
        }
        log(f"SEM accuracy: {summary['sem']}")

    # ------------------------------------------------ retrieval
    with timer("retrieval", stage_times):
        retriever = Retriever(completion_encode_fn(comps["sn_obj"], device), cad_clouds, [s.cls for s in lib])
        ret_ids = {}
        summary["retrieval"] = {}
        for src in ("raw", *comps):
            for m in SEG_MODES:
                q = P_te[m] if src == "raw" else completed_te[src][m]
                ids = retriever.query(q, cls_te)
                ret_ids[(src, m)] = ids
                summary["retrieval"][f"{src}/{m}"] = {
                    "top1": float((ids == sid_te).mean() * 100),
                    "cad_cd_l1_x1e3": _chamfer_table(cad_clouds[ids], cad_clouds[sid_te])["cd_l1_x1e3"],
                }
        log("retrieval top1: " + json.dumps({k: round(v["top1"], 1) for k, v in summary["retrieval"].items()}))

    # ------------------------------------------------ OCAM variants
    sym_tr = np.array([SYM_CLASSES.index(s["sym"]) for s in train])
    R_tr = np.stack([s["R"] for s in train])
    s_tr = np.stack([s["s"] for s in train])
    t_tr = np.stack([s["t"] for s in train])
    cad_tr = subsample(cad_clouds[sid_tr], n_pose, seed=1)
    gtc_tr = subsample(gt_tr, n_pose, seed=3)
    variants = [v for v in (variants or list(VARIANTS)) if VARIANTS[v][0] in (None, *comps)]
    qual = None
    for v in variants:
        comp_name, use_sem, sym_aware = VARIANTS[v]
        seeds = cfg.eval.seeds if v in MAIN_VARIANTS else cfg.eval.seeds[:1]
        obj_tr = completed_tr[comp_name] if comp_name else P_tr
        for seed in seeds:
            with timer(f"train ocam {v} s{seed}", stage_times):
                model = train_ocam(
                    subsample(obj_tr, n_pose, seed=2),
                    cad_tr,
                    gtc_tr,
                    R_tr,
                    s_tr,
                    t_tr,
                    sym_tr,
                    sem_embs[sid_tr] if use_sem else None,
                    cfg,
                    device,
                    seed,
                    sym_aware,
                    log_path,
                    f"_{v}_s{seed}",
                )
                save_model(model, models_dir / f"ocam_{v}_s{seed}.pt", {"variant": v, "seed": seed})
            for m in SEG_MODES:
                obj_te = completed_te[comp_name][m] if comp_name else P_te[m]
                for retrieval in ("oracle", "nn"):
                    ids = sid_te if retrieval == "oracle" else ret_ids[(comp_name or "raw", m)]
                    cad = subsample(cad_clouds[ids], n_pose, seed=1)
                    sem_in = sem_embs[ids] if use_sem else None
                    pred = predict_ocam(model, subsample(obj_te, n_pose, seed=2), cad, sem_in, device)
                    meta = {"variant": v, "seed": seed, "retrieval": retrieval, "seg_mode": m}
                    recs = _records(test, pred, meta, ids)
                    dump(recs)
                    if v == "completion_sem" and seed == seeds[0] and m == cfg.eval.seg_mode and retrieval == "nn":
                        qual = dict(partial=P_te[m], completed=completed_te[comp_name][m], shape_ids=ids, **pred)
            with open(rec_path) as f:
                rows = [json.loads(x) for x in f]
            s_main = summarize(
                [
                    r
                    for r in rows
                    if r["variant"] == v
                    and r["seed"] == seed
                    and r["seg_mode"] == cfg.eval.seg_mode
                    and r["retrieval"] == "nn"
                ]
            )
            log(
                f"OCAM {v} s{seed} [{cfg.eval.seg_mode}, nn]: class avg {s_main['class_avg']:.1f} "
                f"overall {s_main['overall']:.1f}"
            )

    # ------------------------------------------------ runtime (batch size 1, this machine)
    main_ckpt = models_dir / f"ocam_completion_sem_s{cfg.eval.seeds[0]}.pt"
    k = min(cfg.eval.runtime_objects, len(test)) if main_ckpt.exists() else 0
    if k:
        model = build_ocam(cfg, True).to(device)
        model.load_state_dict(torch.load(main_ckpt, map_location=device))
        pipe = CAOAPipeline(
            cfg,
            lib,
            cad_clouds,
            comps,
            sem_embs,
            sem_probs,
            model.eval(),
            "completion_sem",
            retriever,
            device,
        )
        ts = {"completion_s": [], "retrieval_s": [], "pose_s": []}
        for i in range(k):
            out = pipe.run(P_te["predicted"][i : i + 1], cls_te[i : i + 1], retrieval="nn")
            for key in ts:
                ts[key].append(out["timings"][key])
        t0 = time.perf_counter()
        for i in range(k):
            icp_align(P_te["predicted"][i], cad_clouds[sid_te[i]])
        summary["runtime_ms"] = {
            "completion": 1e3 * float(np.median(ts["completion_s"])),
            "retrieval": 1e3 * float(np.median(ts["retrieval_s"])),
            "pose": 1e3 * float(np.median(ts["pose_s"])),
            "icp": 1e3 * (time.perf_counter() - t0) / k,
            "device": str(device),
            "threads": torch.get_num_threads(),
        }
    summary["stage_seconds"] = stage_times
    save_json(res_dir / "summary.json", summary)
    if qual is not None:
        np.savez_compressed(res_dir / "qualitative.npz", gt=gt_te, **qual)
    log(f"experiments done in {sum(stage_times.values()) / 60:.1f} min")
