"""Tiny end-to-end run: data -> train -> eval -> report -> export -> demo API."""

import json
import shutil

import pytest

from caoa_lite.config import load_config
from caoa_lite.utils import ROOT, new_run_dir


@pytest.fixture(scope="module")
def tiny_run():
    cfg = load_config("tiny", ["runs_dir=runs/pytest"])
    run_dir = new_run_dir(cfg, str(ROOT / "runs" / "pytest" / "e2e"))
    from caoa_lite.experiments import run_all

    run_all(cfg, run_dir)
    yield run_dir
    shutil.rmtree(ROOT / "runs" / "pytest", ignore_errors=True)


def test_run_writes_provenance_and_results(tiny_run):
    meta = json.loads((tiny_run / "meta.json").read_text())
    assert {"git", "seed", "config"} <= set(meta)
    assert (tiny_run / "config.yaml").exists()
    recs = [json.loads(x) for x in open(tiny_run / "results" / "records.jsonl")]
    variants = {r["variant"] for r in recs}
    assert {"icp", "no_completion", "completion", "completion_sem", "ctx_completion_sem"} <= variants
    assert {r["seg_mode"] for r in recs} == {"gt", "mild", "predicted"}
    summary = json.loads((tiny_run / "results" / "summary.json").read_text())
    assert {"table_b", "sem", "retrieval", "runtime_ms"} <= set(summary)


def test_report_has_tables(tiny_run):
    from caoa_lite.eval.report import write_report

    path = write_report(tiny_run, publish=False)
    text = path.read_text(encoding="utf-8")
    for heading in ("Table A", "Table B", "Table C", "Slices", "Runtime", "worst failures"):
        assert heading in text
    assert "not comparable" in text
    for fig in ("acc_vs_difficulty.png", "error_histograms.png", "qualitative.png"):
        assert (tiny_run / "figures" / fig).exists()


def test_export_glb(tiny_run):
    import trimesh

    from caoa_lite.export import export_scene

    paths = export_scene(tiny_run, scene_index=0)
    glb = paths[0]
    assert glb.suffix == ".glb" and glb.stat().st_size > 1000
    scene = trimesh.load(glb)
    names = set(scene.graph.nodes_geometry)
    assert "floor" in names and any("_0" in n for n in names)


def test_demo_api(tiny_run, monkeypatch):
    from fastapi.testclient import TestClient

    import demo.server as server

    monkeypatch.setattr(server, "RUN_DIR", tiny_run)
    for fn in (server.base_pipeline, server.pipeline_for, server.scenes):
        fn.cache_clear()
    client = TestClient(server.app)
    assert client.get("/").status_code == 200
    info = client.get("/api/info").json()
    assert "completion_sem" in info["variants"]
    assert client.get("/api/scenes").json()
    r = client.get("/api/scene/0", params={"difficulty": "hard", "seg": "mild", "variant": "no_completion"})
    assert r.status_code == 200
    obj = r.json()["objects"][0]
    assert {"partial", "aligned_cad", "gt_cad", "errors", "pass"} <= set(obj)
    assert obj["completion"] is None
    assert client.get("/api/scene/0", params={"difficulty": "impossible"}).status_code == 400
