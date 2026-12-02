"""Command line interface. Every command takes ``key=value`` overrides, e.g.

python -m caoa_lite.cli all config=small
python -m caoa_lite.cli train_completion config=small completion.epochs=2
python -m caoa_lite.cli report run=runs/latest
"""

from __future__ import annotations

from pathlib import Path

import typer

from caoa_lite.config import load_config, parse_overrides

app = typer.Typer(add_completion=False, no_args_is_help=True, help="CAOA Lite: unofficial CAOA prototype")


def _setup(overrides: list[str] | None):
    """Pull out ``run=<dir>`` and ``config=<name>``; build the config and run directory."""
    from caoa_lite.utils import new_run_dir

    overrides = list(overrides or [])
    run = None
    rest = []
    for o in overrides:
        if o.startswith("run="):
            run = o.split("=", 1)[1]
        else:
            rest.append(o)
    name, _ = parse_overrides(rest)
    cfg = load_config(name, [o for o in rest if not o.startswith("config=")])
    if run and Path(run, "config.yaml").exists() and not rest:
        cfg = load_config(str(Path(run, "config.yaml")))
    return cfg, new_run_dir(cfg, run)


OVR = typer.Argument(None, help="key=value overrides, e.g. config=small ocam.epochs=5 run=runs/x")


@app.command("gen_data")
def gen_data(overrides: list[str] = OVR, rebuild: bool = typer.Option(False, help="ignore the cache")):
    """Generate (or load from cache) the procedural library and synthetic scans."""
    from caoa_lite.data.dataset import cache_path, load_or_build

    cfg, _ = _setup(overrides)
    data = load_or_build(cfg, rebuild=rebuild)
    typer.echo(f"library {len(data['library'])} shapes, train {len(data['train'])}, test {len(data['test'])}")
    typer.echo(f"cache: {cache_path(cfg)}")


@app.command("baseline")
def baseline(overrides: list[str] = OVR):
    """Evaluate the learning-free ICP baseline on the test split."""
    import json

    from caoa_lite.config import SEG_MODES
    from caoa_lite.data.dataset import load_or_build, prepare_partials
    from caoa_lite.eval.metrics import bootstrap_ci, summarize
    from caoa_lite.experiments import _records, run_icp
    from caoa_lite.pipeline import library_clouds
    from caoa_lite.utils import save_json

    cfg, run_dir = _setup(overrides)
    data = load_or_build(cfg)
    cads = library_clouds(data["library"], cfg.data.n_cad)
    out = {}
    for m in SEG_MODES:
        P, _ = prepare_partials(data["test"], cfg.data.n_points, m, cfg.seed + 1)
        recs = _records(data["test"], run_icp(data["test"], P, cads), {"variant": "icp", "seg_mode": m})
        out[m] = {**summarize(recs, by="cls"), "ci": bootstrap_ci(recs, cfg.eval.bootstrap)}
        typer.echo(f"ICP [{m}] class avg {out[m]['class_avg']:.1f}  overall {out[m]['overall']:.1f}")
    save_json(run_dir / "results" / "icp_baseline.json", out)
    typer.echo(json.dumps({"run": str(run_dir)}))


def _train_stage(overrides, variants):
    from caoa_lite.experiments import run_all

    cfg, run_dir = _setup(overrides)
    run_all(cfg, run_dir, variants)
    typer.echo(f"run dir: {run_dir}")


@app.command("train_completion")
def train_completion_cmd(overrides: list[str] = OVR):
    """Train the completion models (object only, with context, PCN-style) and the OCAM variants that use them.

    Completion, SEM and OCAM are trained separately, but the ablation needs all three, so
    this and the other ``train_*`` commands run the shared experiment driver restricted to
    the listed variants.
    """
    _train_stage(overrides, ["completion"])


@app.command("train_sem")
def train_sem_cmd(overrides: list[str] = OVR):
    """Train SEM (and the completion + SEM OCAM variant that consumes it)."""
    _train_stage(overrides, ["completion_sem"])


@app.command("train_ocam")
def train_ocam_cmd(
    overrides: list[str] = OVR,
    variant: list[str] = typer.Option(None, help="OCAM variants; default all"),
):
    """Train and evaluate OCAM variants (trains the completion and SEM models they need)."""
    _train_stage(overrides, variant or None)


@app.command("eval")
def eval_cmd(overrides: list[str] = OVR):
    """Full ablation: train every module, evaluate every variant, write results/."""
    _train_stage(overrides, None)


@app.command("report")
def report_cmd(overrides: list[str] = OVR):
    """Write REPORT.md and figures from a finished run (default runs/latest)."""
    from caoa_lite.eval.report import write_report

    overrides = list(overrides or [])
    run = next((o.split("=", 1)[1] for o in overrides if o.startswith("run=")), "runs/latest")
    path = write_report(Path(run))
    typer.echo(f"wrote {path}")


@app.command("export")
def export_cmd(overrides: list[str] = OVR, scene: int = typer.Option(0, help="test scene index")):
    """Export an aligned synthetic test scene to .glb and .ply (default runs/latest/export/)."""
    from caoa_lite.export import export_scene

    overrides = list(overrides or [])
    run = next((o.split("=", 1)[1] for o in overrides if o.startswith("run=")), "runs/latest")
    paths = export_scene(Path(run), scene_index=scene)
    for p in paths:
        typer.echo(f"wrote {p}")


@app.command("all")
def all_cmd(overrides: list[str] = OVR):
    """data -> train -> eval -> report -> export, then mirror the run to runs/latest."""
    from caoa_lite.eval.report import write_report
    from caoa_lite.experiments import run_all
    from caoa_lite.export import export_scene
    from caoa_lite.utils import log, publish_latest

    cfg, run_dir = _setup(overrides)
    run_all(cfg, run_dir)
    export_scene(run_dir, scene_index=0)
    latest = publish_latest(run_dir)
    write_report(latest)
    log(f"done: {run_dir} (mirrored to {latest})")


@app.command("fetch_modelnet")
def fetch_modelnet(yes: bool = typer.Option(False, "--yes", help="actually download after reviewing")):
    """Print the ModelNet40 URL and size. Downloads only with --yes (after you have reviewed it)."""
    from caoa_lite.data.modelnet import MODELNET_URL, describe_download, download_modelnet

    typer.echo(describe_download())
    if not yes:
        typer.echo(f"Not downloading. Re-run with --yes to fetch {MODELNET_URL} into data/.")
        raise typer.Exit(0)
    download_modelnet()


if __name__ == "__main__":
    app()
