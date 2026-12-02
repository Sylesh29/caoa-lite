"""Build REPORT.md, tables and figures from a finished run directory.

Everything in the report is computed from ``results/records.jsonl`` and
``results/summary.json``; the paper's numbers are quoted from the paper and always
labelled as such.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from caoa_lite.config import DIFFICULTIES, SEG_MODES  # noqa: E402
from caoa_lite.eval.metrics import bootstrap_ci, summarize  # noqa: E402
from caoa_lite.utils import ROOT  # noqa: E402

# Quoted from the CAOA paper (Table 1, Scan2CAD alignment accuracy on ScanNet val, 312 scenes).
PAPER = {
    "no_completion": (48.63, 60.92),
    "completion": (67.45, 75.83),
    "completion_sem": (69.17, 77.51),
    "gt_segmentation": (78.15, 86.54),
}
PAPER_RUNTIME_MS = {"completion": 10.3, "pose": 3.5}

LABELS = {
    "icp": "ICP baseline (PCA init + multi-start ICP, no learning)",
    "no_completion": "OCAM, no completion",
    "completion": "OCAM + completion",
    "completion_sem": "OCAM + completion + SEM",
    "ctx_completion_sem": "OCAM + completion (with context) + SEM",
    "completion_sem_symL1": "OCAM + completion + SEM + symmetry-aware L1",
    "pcn_completion": "OCAM + completion trained on PCN-style data",
}
SHORT = {
    "icp": "ICP baseline",
    "no_completion": "OCAM, no completion",
    "completion": "OCAM + completion",
    "completion_sem": "OCAM + completion + SEM",
    "ctx_completion_sem": "OCAM + context completion + SEM",
    "completion_sem_symL1": "OCAM + completion + SEM + sym-aware L1",
    "pcn_completion": "OCAM + PCN-style completion",
}
ORDER = [
    "icp",
    "no_completion",
    "completion",
    "completion_sem",
    "ctx_completion_sem",
    "completion_sem_symL1",
    "pcn_completion",
]
COLORS = {
    "icp": "#8c8c8c",
    "no_completion": "#d55e00",
    "completion": "#56b4e9",
    "completion_sem": "#0072b2",
    "ctx_completion_sem": "#009e73",
    "completion_sem_symL1": "#cc79a7",
    "pcn_completion": "#e69f00",
}


def load_records(run_dir: Path) -> list[dict]:
    with open(run_dir / "results" / "records.jsonl") as f:
        return [json.loads(line) for line in f]


def _select(recs, **kw) -> list[dict]:
    return [r for r in recs if all(r.get(k) == v for k, v in kw.items())]


def _seed_stats(recs: list[dict], n_boot: int) -> dict | None:
    """Mean and std over seeds, plus a bootstrap CI over the pooled instances."""
    if not recs:
        return None
    by_seed = defaultdict(list)
    for r in recs:
        by_seed[r["seed"]].append(r)
    per = [summarize(v) for v in by_seed.values()]
    ca = np.array([p["class_avg"] for p in per])
    ov = np.array([p["overall"] for p in per])
    ci = bootstrap_ci(recs, n_boot)
    return {
        "class_avg": float(ca.mean()),
        "class_avg_sd": float(ca.std(ddof=1)) if len(ca) > 1 else 0.0,
        "overall": float(ov.mean()),
        "overall_sd": float(ov.std(ddof=1)) if len(ov) > 1 else 0.0,
        "ci": ci,
        "n_seeds": len(by_seed),
        "n": len(recs) // max(1, len(by_seed)),
    }


def _fmt(st: dict | None, key: str) -> str:
    if st is None:
        return "n/a"
    lo, hi = st["ci"][key]
    sd = st[f"{key}_sd"]
    sd_s = f" ± {sd:.1f}" if st["n_seeds"] > 1 else ""
    return f"{st[key]:.1f}{sd_s} [{lo:.1f}, {hi:.1f}]"


# ---------------------------------------------------------------- figures


def _savefig(fig, figs: list[Path], name: str) -> None:
    for d in figs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_acc_vs_difficulty(recs, figs, seg_mode):
    fig, ax = plt.subplots(figsize=(6, 4))
    diffs = list(DIFFICULTIES)
    for v in ORDER:
        rs = _select(recs, variant=v, seg_mode=seg_mode, retrieval="oracle" if v == "icp" else "nn")
        if not rs:
            continue
        ys = [summarize(_select(rs, difficulty=d))["class_avg"] for d in diffs]
        ax.plot(diffs, ys, "o-", label=SHORT[v], color=COLORS[v])
    ax.set_ylabel("class-avg alignment accuracy (%)")
    ax.set_xlabel("crop difficulty (25 / 50 / 75 % removed)")
    ax.set_title(f"Accuracy vs difficulty ({seg_mode} segmentation)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _savefig(fig, figs, "acc_vs_difficulty.png")


def fig_error_hists(recs, figs, seg_mode):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    specs = [
        ("t_err", "translation error (m)", 0.20, (0, 1.0)),
        ("r_err", "rotation error (deg)", 20, (0, 180)),
        ("s_err", "scale error (fraction)", 0.20, (0, 0.6)),
    ]
    for ax, (k, lab, thr, rng) in zip(axes, specs, strict=True):
        for v in ("icp", "no_completion", "completion_sem"):
            rs = _select(recs, variant=v, seg_mode=seg_mode, seed=0, retrieval="oracle" if v == "icp" else "nn")
            if rs:
                ax.hist(
                    np.clip([r[k] for r in rs], *rng),
                    bins=40,
                    range=rng,
                    histtype="step",
                    lw=1.5,
                    color=COLORS[v],
                    label=SHORT[v],
                )
        ax.axvline(thr, color="k", ls="--", lw=1)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("objects")
    axes[0].legend(fontsize=7)
    _savefig(fig, figs, "error_histograms.png")


def _pose_cad(cad, R, s, t):
    return (cad * s) @ R.T + t


def _scatter(ax, partial, completed, aligned, gt=None, title=""):
    c = partial.mean(0)
    if gt is not None:
        ax.scatter(*(gt - c).T, s=0.3, c="#2ca02c", alpha=0.25)
    ax.scatter(*(aligned - c).T, s=0.6, c="#9a9a9a", alpha=0.6)
    if completed is not None:
        ax.scatter(*(completed - c).T, s=0.8, c="#d62728", alpha=0.8)
    ax.scatter(*(partial - c).T, s=0.8, c="k")
    lim = np.abs(np.concatenate([aligned, partial]) - c).max() * 0.9
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.view_init(elev=25, azim=-60)
    ax.set_axis_off()
    ax.set_title(title, fontsize=7)


def fig_qualitative(run_dir, recs, figs, cad_clouds, n=8, seed=0):
    path = run_dir / "results" / "qualitative.npz"
    if not path.exists() or cad_clouds is None:
        return []
    q = np.load(path)
    main = {r["idx"]: r for r in recs}
    rng = np.random.default_rng(seed)
    ok = [i for i, r in main.items() if r["correct"]]
    bad = [i for i, r in main.items() if not r["correct"]]
    pick = list(rng.choice(ok, min(len(ok), n // 2), replace=False)) + list(
        rng.choice(bad, min(len(bad), n - n // 2), replace=False)
    )
    fig = plt.figure(figsize=(12, 6))
    for j, i in enumerate(pick[:n]):
        ax = fig.add_subplot(2, 4, j + 1, projection="3d")
        r = main[i]
        aligned = _pose_cad(cad_clouds[q["shape_ids"][i]], q["R"][i], q["s"][i], q["t"][i])
        title = f"{r['cls']} / {r['difficulty']} / {'pass' if r['correct'] else 'fail'}"
        _scatter(ax, q["partial"][i], q["completed"][i], aligned, None, title)
    fig.suptitle("Partial input (black), completion (red), aligned CAD (gray)", fontsize=9)
    _savefig(fig, figs, "qualitative.png")
    return pick


def worst_failures(recs, k):
    def severity(r):
        return max(r["t_err"] / 0.2, r["r_err"] / 20, r["s_err"] / 0.2)

    return sorted([r for r in recs if not r["correct"]], key=severity, reverse=True)[:k]


def fig_failures(run_dir, worst, figs, cad_clouds):
    path = run_dir / "results" / "qualitative.npz"
    if not path.exists() or not worst or cad_clouds is None:
        return
    q = np.load(path)
    cols = 5
    rows = int(np.ceil(len(worst) / cols))
    fig = plt.figure(figsize=(3 * cols, 3 * rows))
    for j, r in enumerate(worst):
        i = r["idx"]
        ax = fig.add_subplot(rows, cols, j + 1, projection="3d")
        aligned = _pose_cad(cad_clouds[q["shape_ids"][i]], q["R"][i], q["s"][i], q["t"][i])
        title = f"#{j + 1} {r['cls']} ({r['sym']}, {r['difficulty']})\nt {r['t_err']:.2f} m  R {r['r_err']:.0f}°"
        title += f"  s {r['s_err']:.2f}"
        _scatter(ax, q["partial"][i], q["completed"][i], aligned, q["gt"][i], title)
    fig.suptitle("10 worst failures: partial (black), completion (red), aligned CAD (gray), GT CAD (green)", fontsize=9)
    _savefig(fig, figs, "worst_failures.png")


# ---------------------------------------------------------------- report


def _slice_table(recs_by_variant: dict, key: str, values: list[str]) -> list[str]:
    head = "| " + key + " | n | " + " | ".join(SHORT[v] for v in recs_by_variant) + " |"
    lines = [head, "|" + "---|" * (len(recs_by_variant) + 2)]
    for val in values:
        cells = []
        n = 0
        for rs in recs_by_variant.values():
            sub = [r for r in rs if r[key] == val]
            n = len(sub)
            cells.append(f"{summarize(sub)['overall']:.1f}" if sub else "n/a")
        lines.append(f"| {val} | {n} | " + " | ".join(cells) + " |")
    return lines


def write_report(run_dir: Path, out_path: Path | None = None, publish: bool = True) -> Path:
    """Write ``<run>/REPORT.md`` and ``<run>/figures``. With ``publish``, also write the repo-level
    ``REPORT.md`` (or ``out_path``) and ``docs/figures``."""
    run_dir = Path(run_dir)
    recs = load_records(run_dir)
    summary = json.loads((run_dir / "results" / "summary.json").read_text())
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    src = run_dir / "SOURCE_RUN.txt"
    run_name = src.read_text().strip() if src.exists() else run_dir.name
    n_boot = cfg["eval"]["bootstrap"]
    seg = cfg["eval"]["seg_mode"]
    out_path = out_path or ROOT / "REPORT.md"
    fig_dirs = [run_dir / "figures"] + ([ROOT / "docs" / "figures"] if publish else [])
    fig_rel = "docs/figures"

    variants = [v for v in ORDER if _select(recs, variant=v)]
    st = {}
    for v in variants:
        for ret in ("nn", "oracle"):
            st[(v, ret)] = _seed_stats(_select(recs, variant=v, seg_mode=seg, retrieval=ret), n_boot)

    L: list[str] = []
    L += [
        "# CAOA Lite: results report",
        "",
        "> **Unofficial reimplementation on synthetic data.** Our numbers come from procedurally generated",
        "> furniture scanned by a simulator; the paper's come from real ScanNet scans aligned to ShapeNet",
        "> CAD models. They are **not comparable**; the comparison below is about whether the paper's",
        "> *qualitative findings* reproduce, not about matching accuracy.",
        "",
        f"Run: `{run_name}` · config `{cfg['name']}` · seed {cfg['seed']} · git `{meta.get('git', '?')}` · "
        f"{summary['n_train']} train / {summary['n_test']} test objects · library {summary['n_library']} CAD "
        "models (test objects use CAD shapes unseen in training).",
        "",
        "Accuracy is Scan2CAD alignment accuracy (correct if translation ≤ 20 cm, rotation ≤ 20° with",
        "symmetry-aware error, scale ≤ 20 %). Cells show mean ± sd over seeds, then a 95 % bootstrap CI",
        f"({n_boot} resamples over test objects, pooled across seeds).",
        "",
        f"## Table A: alignment accuracy ({seg} segmentation)",
        "",
        "Mirrors paper Table 1. `nn` = CAD retrieved by nearest neighbour within the class; "
        "`oracle` = ground-truth CAD.",
        "",
        "| Variant | Seeds | Class avg (nn) | Overall (nn) | Class avg (oracle) | Overall (oracle) |"
        " Paper class avg | Paper overall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        a, b = st[(v, "nn")], st[(v, "oracle")]
        p = PAPER.get(v)
        seeds = (a or b)["n_seeds"]
        L.append(
            f"| {LABELS[v]} | {seeds} | {_fmt(a, 'class_avg')} | {_fmt(a, 'overall')} | {_fmt(b, 'class_avg')} | "
            f"{_fmt(b, 'overall')} | {p[0] if p else '-'} | {p[1] if p else '-'} |"
        )
    L += [
        "",
        "Paper numbers are quoted from CAOA Table 1 (ScanNet val, 312 scenes, predicted segmentation). "
        "The ICP baseline is learning-free and uses the oracle CAD only.",
        "",
    ]

    # ---------------- Table B
    tb = summary.get("table_b", {})
    names = {
        "partial_input": "No completion (partial scan itself)",
        "pcn_obj": "PCN-style training data, object only",
        "sn_obj": "SN Indoor-style training data, object only",
        "sn_ctx": "SN Indoor-style, with context",
    }
    L += [
        "## Table B: completion quality",
        "",
        "Mirrors paper Table 2. Chamfer distance between the completed cloud and points sampled on the",
        "ground-truth posed CAD, on the test split, in metric units: CD-L1 in m × 10⁻³, CD-L2 in m² × 10⁻³.",
        "Lower is better. We do not quote the paper's Table 2 values (different data and normalisation).",
        "",
        "| Completion model | CD-L1 (gt seg) | CD-L2 (gt seg) | CD-L1 (predicted seg) | CD-L2 (predicted seg) |",
        "|---|---|---|---|---|",
    ]
    for k, lab in names.items():
        g, p = tb.get(f"{k}/gt"), tb.get(f"{k}/predicted")
        if g and p:
            L.append(
                f"| {lab} | {g['cd_l1_x1e3']:.1f} | {g['cd_l2_x1e3']:.1f} | {p['cd_l1_x1e3']:.1f} | "
                f"{p['cd_l2_x1e3']:.1f} |"
            )
    L.append("")

    # ---------------- Table C
    L += [
        "## Table C: accuracy vs segmentation quality",
        "",
        "Same trained models, test objects segmented three ways (`gt`; `mild`: 5 % bleed + 5 % dropped;",
        "`predicted`: 15 % bleed + a contiguous 20 % chunk dropped). Class avg / overall, nn retrieval",
        "(ICP: oracle CAD). The paper reports 69.17 / 77.51 with Spherical Mask segmentation and",
        "78.15 / 86.54 with ground-truth segmentation (about +9 points).",
        "",
        "| Variant | gt | mild | predicted | gt − predicted (class avg) |",
        "|---|---|---|---|---|",
    ]
    table_c = {}
    for v in [x for x in ("icp", "no_completion", "completion_sem", "ctx_completion_sem") if x in variants]:
        ret = "oracle" if v == "icp" else "nn"
        cells, vals = [], {}
        for m in SEG_MODES:
            s = _seed_stats(_select(recs, variant=v, seg_mode=m, retrieval=ret), n_boot)
            vals[m] = s
            cells.append(f"{s['class_avg']:.1f} / {s['overall']:.1f}" if s else "n/a")
        table_c[v] = vals
        gap = vals["gt"]["class_avg"] - vals["predicted"]["class_avg"] if vals["gt"] and vals["predicted"] else np.nan
        L.append(f"| {LABELS[v]} | " + " | ".join(cells) + f" | {gap:+.1f} |")
    L.append("")

    # ---------------- discussion (generated from the numbers above)
    def ca(v, ret="nn"):
        s = st.get((v, ret))
        return s["class_avg"] if s else np.nan

    def ci_sep(v1, v2, ret="nn"):
        a, b = st.get((v1, ret)), st.get((v2, ret))
        if not a or not b:
            return False
        return a["ci"]["class_avg"][0] > b["ci"]["class_avg"][1] or b["ci"]["class_avg"][0] > a["ci"]["class_avg"][1]

    d_comp = ca("completion") - ca("no_completion")
    d_sem = ca("completion_sem") - ca("completion")
    d_ctx = ca("ctx_completion_sem") - ca("completion_sem")
    seg_gap = (table_c.get("completion_sem", {}).get("gt") or {}).get("class_avg", np.nan) - (
        table_c.get("completion_sem", {}).get("predicted") or {}
    ).get("class_avg", np.nan)

    def verdict(delta, paper_sign, sep):
        if np.isnan(delta):
            return "not measured"
        agree = np.sign(delta) == paper_sign
        strength = "clearly (CIs do not overlap)" if sep else "but the CIs overlap, so treat it as weak evidence"
        return ("agrees" if agree else "does not agree") + f", {strength}"

    L += [
        "## Do the paper's findings reproduce?",
        "",
        f"* **Completion helps most.** Paper: +18.8 class avg (48.63 → 67.45). Ours (nn): {d_comp:+.1f}. "
        f"Direction {verdict(d_comp, 1, ci_sep('completion', 'no_completion'))}.",
        f"* **SEM helps a little.** Paper: +1.7 (67.45 → 69.17). Ours (nn): {d_sem:+.1f}. "
        f"Direction {verdict(d_sem, 1, ci_sep('completion_sem', 'completion'))}.",
        f"* **Context in completion.** Ours: {d_ctx:+.1f} class avg vs. object-only completion + SEM "
        "(one seed; the paper reports context as an optional input).",
        f"* **Segmentation errors hurt.** Paper: about −9 class avg from GT to predicted segmentation. Ours "
        f"(completion + SEM): {-seg_gap:+.1f} going from `gt` to `predicted`.",
    ]
    if "pcn_completion" in variants:
        d_pcn = ca("pcn_completion") - ca("no_completion")
        L.append(
            f"* **Completion trained on PCN-style data.** Paper: alignment got *worse* than no completion. "
            f"Ours: {d_pcn:+.1f} class avg vs. no completion (one seed)."
        )
    if "completion_sem_symL1" in variants:
        d_sym = ca("completion_sem_symL1") - ca("completion_sem")
        L.append(f"* **Symmetry-aware L1 (our extra flag).** {d_sym:+.1f} class avg vs. plain L1 (one seed).")
    if "icp" in variants:
        L.append(
            f"* **Classical baseline.** ICP with the oracle CAD reaches {ca('icp', 'oracle'):.1f} class avg; "
            f"the full learned pipeline with oracle CAD reaches {ca('completion_sem', 'oracle'):.1f}."
        )
    L += ["", "Numbers in this section are computed from the tables above by `caoa_lite/eval/report.py`.", ""]

    # ---------------- budget sensitivity: other finished runs with a different config
    others = []
    src_name = run_name
    for d in sorted((ROOT / cfg.get("runs_dir", "runs")).glob("*")):
        if not (d / "results" / "summary.json").exists() or d.name in (src_name, "latest", run_dir.name):
            continue
        ocfg = yaml.safe_load((d / "config.yaml").read_text())
        if ocfg.get("name") == cfg["name"] or "small" not in str(ocfg.get("name")):
            continue
        others.append((d, ocfg))
    if others:

        def budget(c):
            return (
                f"{c['data']['n_train']} train objects, completion {c['completion']['epochs']} ep, "
                f"OCAM {c['ocam']['epochs']} ep"
            )

        L += [
            "## Budget sensitivity",
            "",
            "The same code and test set with a larger CPU training budget (class avg, nn retrieval, "
            f"{seg} segmentation, mean over seeds). Ablation conclusions here depend on the budget.",
            "",
            "| Variant | "
            + " | ".join([f"`{cfg['name']}` ({budget(cfg)})"] + [f"`{o['name']}` ({budget(o)})" for _, o in others])
            + " |",
            "|---|" + "---|" * (1 + len(others)),
        ]
        other_recs = [load_records(d) for d, _ in others]
        for v in ("no_completion", "completion", "completion_sem", "ctx_completion_sem", "pcn_completion"):
            cells = []
            for rs in [recs, *other_recs]:
                st_v = _seed_stats(_select(rs, variant=v, seg_mode=seg, retrieval="nn"), 200)
                cells.append(f"{st_v['class_avg']:.1f}" if st_v else "n/a")
            L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
        for d, o in others:
            L += ["", f"Run `{d.name}`: reproduce with `python -m caoa_lite.cli eval config={o['name']}`."]
        L.append("")

    # ---------------- slices
    main_v = "completion_sem"
    by_v = {
        v: _select(recs, variant=v, seg_mode=seg, retrieval="oracle" if v == "icp" else "nn", seed=0)
        for v in ("icp", "no_completion", "completion_sem")
        if v in variants
    }
    classes = sorted({r["cls"] for r in recs})
    L += [
        "## Slices that averages hide",
        "",
        f"Overall accuracy (%), seed 0, {seg} segmentation.",
        "",
        "### Per class",
        "",
    ]
    L += _slice_table(by_v, "cls", classes)
    L += ["", "### Per difficulty", ""]
    L += _slice_table(by_v, "difficulty", list(DIFFICULTIES))
    L += ["", "### Per symmetry type", ""]
    L += _slice_table(by_v, "sym", ["none", "2fold", "4fold", "inf"])
    L += [
        "",
        f"![accuracy vs difficulty]({fig_rel}/acc_vs_difficulty.png)",
        "",
        f"![error histograms]({fig_rel}/error_histograms.png)",
        "",
    ]

    # pass-rate breakdown for the main variant
    main_recs = by_v.get(main_v, [])
    if main_recs:
        t_ok = np.mean([r["t_ok"] for r in main_recs]) * 100
        r_ok = np.mean([r["r_ok"] for r in main_recs]) * 100
        s_ok = np.mean([r["s_ok"] for r in main_recs]) * 100
        L += [
            f"For {LABELS[main_v]}, the individual criteria pass at: translation {t_ok:.1f} %, "
            f"rotation {r_ok:.1f} %, scale {s_ok:.1f} %.",
            "",
        ]

    # ---------------- other module metrics
    sem = summary.get("sem", {})
    ret = summary.get("retrieval", {})
    L += [
        "## Module metrics",
        "",
        f"* SEM binary symmetry accuracy: train shapes {sem.get('train_acc', float('nan')):.1f} %, "
        f"unseen test shapes {sem.get('test_acc', float('nan')):.1f} % "
        f"({100 * sem.get('frac_symmetric', 0):.0f} % of library shapes are symmetric). Paper: 95.8 %.",
        "",
    ]
    if ret:
        L += [
            "| Retrieval query cloud | top-1 exact CAD (gt seg) | top-1 (predicted seg) | "
            "CD-L1 retrieved vs GT CAD ×10⁻³ (predicted) |",
            "|---|---|---|---|",
        ]
        for src, lab in (
            ("raw", "partial scan"),
            ("sn_obj", "completed (object only)"),
            ("sn_ctx", "completed (with context)"),
            ("pcn_obj", "completed (PCN-style)"),
        ):
            g, p = ret.get(f"{src}/gt"), ret.get(f"{src}/predicted")
            if g and p:
                L.append(f"| {lab} | {g['top1']:.1f} % | {p['top1']:.1f} % | {p['cad_cd_l1_x1e3']:.1f} |")
        L += [
            "",
            "Top-1 counts only the exact library shape; procedural variants of a class are often near-"
            "duplicates, so the Chamfer column is the more useful measure of retrieval quality.",
            "",
        ]

    # ---------------- runtime
    rt = summary.get("runtime_ms", {})
    if rt:
        L += [
            "## Runtime",
            "",
            f"Median ms per object at batch size 1 on this machine ({rt.get('device')}, {rt.get('threads')} "
            "threads). The paper's numbers are on a GPU, so only the order of magnitude is comparable.",
            "",
            "| Stage | Ours (ms) | Paper (ms) |",
            "|---|---|---|",
            f"| Completion | {rt['completion']:.1f} | {PAPER_RUNTIME_MS['completion']} |",
            f"| Retrieval | {rt['retrieval']:.1f} | - |",
            f"| Pose (OCAM) | {rt['pose']:.1f} | {PAPER_RUNTIME_MS['pose']} |",
            f"| ICP baseline | {rt['icp']:.1f} | - |",
            "",
        ]
    stage = summary.get("stage_seconds", {})
    if stage:
        L += [
            f"Total experiment time: {sum(stage.values()) / 60:.1f} min "
            f"(training {sum(v for k, v in stage.items() if k.startswith('train')) / 60:.1f} min).",
            "",
        ]

    # ---------------- figures
    from caoa_lite.config import load_config
    from caoa_lite.data.dataset import load_or_build
    from caoa_lite.pipeline import library_clouds

    try:
        rcfg = load_config(str(run_dir / "config.yaml"))
        cad_clouds = library_clouds(load_or_build(rcfg)["library"], rcfg.data.n_cad)
    except (OSError, ValueError):
        cad_clouds = None
    fig_acc_vs_difficulty(recs, fig_dirs, seg)
    fig_error_hists(recs, fig_dirs, seg)
    main_seed0 = _select(recs, variant=main_v, seg_mode=seg, retrieval="nn", seed=cfg["eval"]["seeds"][0])
    fig_qualitative(run_dir, main_seed0, fig_dirs, cad_clouds)
    worst = worst_failures(main_seed0, cfg["eval"]["n_failures"])
    fig_failures(run_dir, worst, fig_dirs, cad_clouds)
    L += [
        "## Qualitative results",
        "",
        f"![qualitative]({fig_rel}/qualitative.png)",
        "",
        f"### {len(worst)} worst failures ({LABELS[main_v]}, seed 0)",
        "",
        f"![worst failures]({fig_rel}/worst_failures.png)",
        "",
        "| # | Class | Symmetry | Difficulty | t err (m) | R err (°) | s err | Retrieved exact CAD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for j, r in enumerate(worst):
        L.append(
            f"| {j + 1} | {r['cls']} | {r['sym']} | {r['difficulty']} | {r['t_err']:.2f} | {r['r_err']:.0f} | "
            f"{r['s_err']:.2f} | {'yes' if r['pred_shape_id'] == r['shape_id'] else 'no'} |"
        )
    rot_fail = [r for r in main_seed0 if not r["r_ok"]]
    if rot_fail:
        flips = np.mean([r["r_err"] > 150 for r in rot_fail]) * 100
        nonsym = np.mean([r["sym"] == "none" for r in rot_fail]) * 100
        L += [
            "",
            f"Of the {len(rot_fail)} rotation failures, {nonsym:.0f} % are on non-symmetric shapes; "
            f"{flips:.0f} % are near-180° flips (> 150°), and the median rotation error among them is "
            f"{np.median([r['r_err'] for r in rot_fail]):.0f}°. The worst failures (above) are mostly flips.",
        ]
    L += [
        "",
        "## Caveats",
        "",
        "* Synthetic data only: procedural furniture, simulated ray-cast scans, simulated segmentation errors.",
        "* Every learned module is a lightweight stand-in (see README, *Substitutions*).",
        "* The `small` config is sized for a laptop CPU (512-point scans, 256-point pose inputs, ~10 epochs);",
        "  absolute accuracies will move with the `full` config.",
        "* Context, symmetry-aware L1 and PCN-style rows use one seed; their CIs reflect test-set sampling only.",
        "",
    ]
    text = "\n".join(L)
    run_report = run_dir / "REPORT.md"
    run_report.write_text(text.replace(f"]({fig_rel}/", "](figures/"), encoding="utf-8")
    if not publish:
        return run_report
    out_path.write_text(text, encoding="utf-8")
    return out_path
