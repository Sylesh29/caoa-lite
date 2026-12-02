"""Training loops. Completion, SEM and OCAM are trained separately, as in the paper."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from caoa_lite.config import Config
from caoa_lite.data.dataset import ArrayDataset, SymmetryDataset, cad_points
from caoa_lite.models.completion import CompletionNet, completion_loss
from caoa_lite.models.ocam import OCAM, ocam_loss, yaw_augment
from caoa_lite.models.sem import SEMNet
from caoa_lite.utils import log, set_seed


def _loader(ds, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, drop_last=False, num_workers=0)


def _cosine(opt, epochs: int, steps: int):
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps))


def _append_log(path: Path | None, row: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- completion


def build_completion(cfg: Config, in_ch: int) -> CompletionNet:
    c = cfg.completion
    return CompletionNet(in_ch, c.widths, c.gdim, c.n_coarse, c.grid, c.hidden)


def train_completion(
    x: np.ndarray, y: np.ndarray, cfg: Config, device, seed: int, log_path: Path | None = None, tag: str = ""
) -> CompletionNet:
    """``x`` normalised input (B, N, 3|4), ``y`` normalised GT complete cloud (B, M, 3)."""
    set_seed(seed)
    c = cfg.completion
    model = build_completion(cfg, x.shape[-1]).to(device)
    dl = _loader(ArrayDataset(x=x, y=y), c.batch_size, True, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    sched = _cosine(opt, c.epochs, len(dl))
    for ep in range(c.epochs):
        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for b in dl:
            xb, yb = b["x"].to(device), b["y"].to(device)
            coarse, fine = model(xb)
            loss = completion_loss(coarse, fine, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        row = {"model": f"completion{tag}", "epoch": ep, "loss": tot / n, "sec": time.perf_counter() - t0}
        _append_log(log_path, row)
        log(f"completion{tag} ep {ep + 1}/{c.epochs} loss {tot / n:.4f} ({row['sec']:.1f}s)")
    return model.eval()


@torch.no_grad()
def predict_completion(model: CompletionNet, x: np.ndarray, device, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Returns normalised fine output (B, M, 3) and the encoder's global feature (B, gdim)."""
    model.eval()
    fines, feats = [], []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i : i + batch]).to(device)
        _, fine = model(xb)
        fines.append(fine.cpu().numpy())
        feats.append(model.encode(xb).cpu().numpy())
    return np.concatenate(fines), np.concatenate(feats)


# ---------------------------------------------------------------- SEM


def train_sem(shapes, cfg: Config, device, seed: int, log_path: Path | None = None) -> SEMNet:
    set_seed(seed)
    s = cfg.sem
    ds = SymmetryDataset(shapes, cfg.data.n_cad, n_views=4, seed=seed)
    model = SEMNet(s.widths, s.emb_dim).to(device)
    dl = _loader(ds, s.batch_size, True, seed)
    pos = float(ds.arrays["y"].mean())
    pos_weight = torch.tensor((1 - pos) / max(pos, 1e-3), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    sched = _cosine(opt, s.epochs, len(dl))
    gen = torch.Generator().manual_seed(seed)
    for ep in range(s.epochs):
        model.train()
        tot, n = 0.0, 0
        for b in dl:
            x = b["x"] + 0.003 * torch.randn(b["x"].shape, generator=gen)
            logit, _ = model(x.to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, b["y"].to(device), pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        _append_log(log_path, {"model": "sem", "epoch": ep, "loss": tot / n})
    log(f"sem trained ({s.epochs} epochs), final loss {tot / n:.4f}")
    return model.eval()


@torch.no_grad()
def sem_embed(model: SEMNet, clouds: np.ndarray, device, batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Returns (probability symmetric, embedding) for canonical CAD clouds (B, N, 3)."""
    probs, embs = [], []
    for i in range(0, len(clouds), batch):
        logit, e = model(torch.as_tensor(clouds[i : i + batch]).to(device))
        probs.append(torch.sigmoid(logit).cpu().numpy())
        embs.append(e.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def sem_accuracy(model: SEMNet, shapes, n_points: int, device, seed: int = 123) -> float:
    clouds = np.stack([cad_points(s, n_points, seed=seed + s.id) for s in shapes])
    p, _ = sem_embed(model, clouds, device)
    y = np.array([s.symmetric for s in shapes])
    return float(((p > 0.5) == y).mean() * 100)


# ---------------------------------------------------------------- OCAM


def build_ocam(cfg: Config, use_sem: bool) -> OCAM:
    o = cfg.ocam
    return OCAM(o.encoder, o.widths, o.feat_dim, cfg.sem.emb_dim if use_sem else 0, o.canonical_yaw)


def train_ocam(
    obj: np.ndarray,
    cad: np.ndarray,
    gt_cad: np.ndarray,
    R: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    sym: np.ndarray,
    sem: np.ndarray | None,
    cfg: Config,
    device,
    seed: int,
    sym_aware: bool = False,
    log_path: Path | None = None,
    tag: str = "",
) -> OCAM:
    """Inputs are world-frame; centring at the object centroid happens here.

    ``obj`` (B, N, 3) object cloud, ``cad`` (B, M, 3) canonical CAD, ``gt_cad`` (B, K, 3) CAD under GT pose.
    """
    set_seed(seed)
    o = cfg.ocam
    use_sem = sem is not None
    c = obj.mean(1, keepdims=True)
    arrays = dict(
        obj=(obj - c).astype(np.float32),
        cad=cad.astype(np.float32),
        gt_cad=(gt_cad - c).astype(np.float32),
        R=R.astype(np.float32),
        s=s.astype(np.float32),
        t=(t - c[:, 0]).astype(np.float32),
        sym=sym.astype(np.int64),
    )
    if use_sem:
        arrays["sem"] = sem.astype(np.float32)
    dl = _loader(ArrayDataset(**arrays), o.batch_size, True, seed)
    model = build_ocam(cfg, use_sem).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=o.lr, weight_decay=o.weight_decay)
    sched = _cosine(opt, o.epochs, len(dl))
    gen = torch.Generator().manual_seed(seed + 1)
    w = (o.w_t, o.w_r, o.w_s, o.w_cd)
    for ep in range(o.epochs):
        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            ob, gc, Rb, tb = b["obj"], b["gt_cad"], b["R"], b["t"]
            if o.yaw_augment:
                ob, gc, Rb, tb = yaw_augment(ob, gc, Rb, tb, gen)
            pred = model(ob, b["cad"], b.get("sem"))
            loss, _ = ocam_loss(
                pred, tb, Rb, b["s"], b["cad"], gc, b["sym"], w, use_chamfer=use_sem, sym_aware=sym_aware
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(ob)
            n += len(ob)
        row = {"model": f"ocam{tag}", "epoch": ep, "loss": tot / n, "sec": time.perf_counter() - t0}
        _append_log(log_path, row)
        if ep == o.epochs - 1 or ep % 5 == 0:
            log(f"ocam{tag} ep {ep + 1}/{o.epochs} loss {tot / n:.4f} ({row['sec']:.1f}s)")
    return model.eval()


@torch.no_grad()
def predict_ocam(
    model: OCAM, obj: np.ndarray, cad: np.ndarray, sem: np.ndarray | None, device, batch: int = 128
) -> dict:
    """World-frame 9 DoF predictions for a batch."""
    model.eval()
    c = obj.mean(1, keepdims=True)
    Rs, ss, ts = [], [], []
    for i in range(0, len(obj), batch):
        ob = torch.as_tensor((obj[i : i + batch] - c[i : i + batch]).astype(np.float32)).to(device)
        cb = torch.as_tensor(cad[i : i + batch].astype(np.float32)).to(device)
        sb = torch.as_tensor(sem[i : i + batch].astype(np.float32)).to(device) if sem is not None else None
        p = model(ob, cb, sb)
        Rs.append(p["R"].cpu().numpy())
        ss.append(p["s"].cpu().numpy())
        ts.append(p["t"].cpu().numpy() + c[i : i + batch, 0])
    return {"R": np.concatenate(Rs), "s": np.concatenate(ss), "t": np.concatenate(ts)}
