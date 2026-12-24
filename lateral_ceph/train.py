"""Train / evaluate the lateral-ceph HRNet landmark model on Aariz.

The original training code was lost; this rebuilds it to match how the API
serves the model (router.py): the whole X-ray is resized (not letterboxed) to
imgsz x imgsz, normalised with ImageNet mean/std, the network outputs one
heatmap per landmark at stride 4, and points are decoded with
decode_heatmaps_subpixel. Coordinates convert with the same helpers.

Pause / resume
    Every epoch writes <out>/last.pt (model, optimiser, scheduler, epoch, best
    score). Stop any time with Ctrl+C (or --hours N to stop by itself); run the
    same command again with --resume to continue from the next epoch. The best
    model so far is kept separately in <out>/best.pt, never overwritten by a
    worse epoch.

Examples
    # check the pipeline reproduces the current model's score
    python -m lateral_ceph.train --eval-only --weights lateral_ceph/weights/best.pt --imgsz 256

    # 512 px run with the uncertainty head, warm-started from the 256 px model,
    # stopping by itself after 10 hours
    python -m lateral_ceph.train --name r512_unc --imgsz 512 --uncertainty \\
        --init lateral_ceph/weights/best.pt --hours 10
    # ...next night
    python -m lateral_ceph.train --name r512_unc --resume --hours 10

Never writes into lateral_ceph/weights/ or the dataset folder.
"""

import argparse
import csv
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .hrnet import build_hrnet
from .landmarks import LANDMARK_SYMBOLS, NUM_LANDMARKS, decode_heatmaps_subpixel

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/Volumes/T7 Shield/Work/Python/datasets/Aariz/extracted/Aariz")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# Landmarks the current model gets wrong most often (Aariz valid: >8% of
# points off by >4 mm, plus Ar); weighted up in the loss with --weak-weight.
WEAK = ["Ar", "Co", "Go", "Or", "Po", "R", "UMT"]


# --------------------------------------------------------------------------- data

def load_split(data: Path, split: str, annotators: str):
    px = {}
    with open(data / "cephalogram_machine_mappings.csv") as f:
        for r in csv.DictReader(f):
            px[r["cephalogram_id"]] = float(r["pixel_size"])
    items = []
    for img in sorted((data / split / "Cephalograms").iterdir()):
        cid = img.stem
        ann = data / split / "Annotations" / "Cephalometric Landmarks" / annotators / f"{cid}.json"
        if not ann.exists() or cid not in px:
            continue
        gt = {l["symbol"]: (l["value"]["x"], l["value"]["y"]) for l in json.loads(ann.read_text())["landmarks"]}
        pts = np.array([gt.get(s, (np.nan, np.nan)) for s in LANDMARK_SYMBOLS], np.float32)
        items.append({"id": cid, "path": img, "pts": pts, "px": px[cid]})
    return items


def cached_image(item, side: int, cache: Path):
    """Grey X-ray resized to side x side (uint8), cached on disk. Returns
    (image, original (w, h))."""
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{item['id']}_{side}.png"
    meta = cache / f"{item['id']}.json"
    if f.exists() and meta.exists():
        w, h = json.loads(meta.read_text())
        return cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), (w, h)
    # Same path as the API: PIL RGB -> bilinear resize. Grey is enough: the
    # cephs are greyscale and the API's RGB channels are identical.
    from PIL import Image
    im = Image.open(item["path"]).convert("RGB")
    w, h = im.size
    g = np.array(im.resize((side, side), Image.BILINEAR))[..., 0]
    cv2.imwrite(str(f), g)
    meta.write_text(json.dumps([w, h]))
    return g, (w, h)


def to_tensor(gray: np.ndarray) -> torch.Tensor:
    x = np.repeat(gray[..., None].astype(np.float32) / 255.0, 3, -1)
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).float()


def gaussian_heatmaps(pts_hm: np.ndarray, size: int, sigma: float) -> np.ndarray:
    ys, xs = np.mgrid[:size, :size].astype(np.float32)
    out = np.zeros((len(pts_hm), size, size), np.float32)
    for i, (x, y) in enumerate(pts_hm):
        if np.isfinite(x) and 0 <= x < size and 0 <= y < size:
            out[i] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma ** 2))
    return out


class TrainSet(Dataset):
    """Cached at 1.25x imgsz; each sample is a random affine crop to imgsz
    (rotation, scale, shift) plus intensity changes. No horizontal flip: Aariz
    cephs all face right, as the API expects."""

    def __init__(self, items, imgsz, sigma, cache, args):
        self.items, self.imgsz, self.sigma, self.args = items, imgsz, sigma, args
        self.side = int(round(imgsz * 1.25))
        self.cache = cache
        self.imgs = [cached_image(it, self.side, cache) for it in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a, it = self.args, self.items[i]
        g, (w, h) = self.imgs[i]
        pts = it["pts"] * np.array([self.side / w, self.side / h], np.float32)
        s = self.imgsz / self.side
        if not a.no_augment:
            s *= random.uniform(a.scale_low, a.scale_high)
            rot = random.uniform(-a.rotation, a.rotation)
            shift = np.random.uniform(-a.shift, a.shift, 2) * self.imgsz
        else:
            rot, shift = 0.0, np.zeros(2)
        c = self.side / 2
        M = cv2.getRotationMatrix2D((c, c), rot, s)
        M[:, 2] += np.array([self.imgsz / 2 - c, self.imgsz / 2 - c]) + shift
        img = cv2.warpAffine(g, M, (self.imgsz, self.imgsz), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        p = np.c_[pts, np.ones(len(pts))] @ M.T
        if not a.no_augment:
            img = img.astype(np.float32)
            if random.random() < 0.8:      # contrast / brightness
                img = (img - 128) * random.uniform(0.7, 1.4) + 128 + random.uniform(-25, 25)
            if random.random() < 0.5:      # gamma
                img = 255 * (np.clip(img, 0, 255) / 255) ** random.uniform(0.7, 1.5)
            if random.random() < 0.3:      # blur (softer machines)
                img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
            if random.random() < 0.3:      # noise
                img = img + np.random.normal(0, random.uniform(2, 8), img.shape)
            img = np.clip(img, 0, 255).astype(np.uint8)
        hm_size = self.imgsz // 4
        target = gaussian_heatmaps(p / 4.0, hm_size, self.sigma)
        valid = np.isfinite(p).all(1) & (p >= 0).all(1) & (p < self.imgsz).all(1)
        return to_tensor(img), torch.from_numpy(target), torch.from_numpy((p / 4.0).astype(np.float32)), \
            torch.from_numpy(valid)


# --------------------------------------------------------------------------- loss

def awing_loss(pred, target, weight_map_scale=10.0, alpha=2.1, omega=14.0, epsilon=1.0, theta=0.5):
    """Adaptive Wing loss (Wang et al. 2019) with the usual foreground weighting."""
    y, yh = target, pred
    delta = (y - yh).abs()
    A = omega * (1 / (1 + (theta / epsilon) ** (alpha - y))) * (alpha - y) * \
        ((theta / epsilon) ** (alpha - y - 1)) * (1 / epsilon)
    C = theta * A - omega * torch.log(1 + (theta / epsilon) ** (alpha - y))
    loss = torch.where(delta < theta,
                       omega * torch.log(1 + (delta / epsilon) ** (alpha - y)),
                       A * delta - C)
    with torch.no_grad():
        fg = F.max_pool2d((target > 0.2).float(), 3, 1, 1)
        w = 1 + weight_map_scale * fg
    return loss * w        # (B, N, H, W)


# --------------------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(model, items, imgsz, device, cache, unc=False):
    """Mean radial error in mm on the original images, exactly as the API
    computes coordinates. Returns summary + per-point arrays."""
    model.eval()
    errs, logb = [], []
    for it in items:
        g, (w, h) = cached_image(it, imgsz, cache)
        x = to_tensor(g)[None].to(device)
        out = model(x, return_uncertainty=unc)
        hm, lb = (out if unc else (out, None))
        coords, _ = decode_heatmaps_subpixel(hm.float().cpu())
        xy = coords[0].numpy() * 4.0 * np.array([w / imgsz, h / imgsz])
        e = np.hypot(*(xy - it["pts"]).T) * it["px"]
        errs.append(e)
        if lb is not None:
            logb.append(lb[0].float().cpu().numpy())
    E = np.array(errs)                                  # (images, 29)
    ok = np.isfinite(E)
    res = {"mre_mm": float(np.nanmean(E))}
    for t in (2.0, 2.5, 3.0, 4.0):
        res[f"sdr_{t}"] = float((E[ok] <= t).mean() * 100)
    res["per_landmark_mre"] = {s: round(float(np.nanmean(E[:, i])), 3) for i, s in enumerate(LANDMARK_SYMBOLS)}
    if logb:
        B = np.array(logb)
        big = (E > 4)[ok]
        s = B[ok]
        o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(len(s))
        p = big.sum(); n = len(big) - p
        res["unc_auc_gt4mm"] = float((r[big].sum() - p * (p - 1) / 2) / (p * n)) if p and n else None
    model.train()
    return res, E, (np.array(logb) if logb else None)


# --------------------------------------------------------------------------- main

def _worker_init(_):
    # Ctrl+C goes to the whole process group; only the main process should
    # react (it finishes the epoch and saves), workers keep loading.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    random.seed(torch.initial_seed() % 2**32); np.random.seed(torch.initial_seed() % 2**32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--cache", type=Path, default=None, help="default: <data>/../Aariz_cache")
    ap.add_argument("--annotators", default="Senior Orthodontists")
    ap.add_argument("--name", default="run")
    ap.add_argument("--out-root", type=Path, default=HERE / "runs")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=None, help="heatmap Gaussian sigma in heatmap px (default 3 at 256, 4 at 512)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=50, help="stop after this many epochs without a better val MRE")
    ap.add_argument("--rotation", type=float, default=15.0)
    ap.add_argument("--scale-low", type=float, default=0.85)
    ap.add_argument("--scale-high", type=float, default=1.15)
    ap.add_argument("--shift", type=float, default=0.05)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--weak-weight", type=float, default=1.5, help=f"loss weight for {WEAK}")
    ap.add_argument("--uncertainty", action="store_true", help="train the per-landmark uncertainty head")
    ap.add_argument("--unc-weight", type=float, default=0.05)
    ap.add_argument("--init", type=Path, default=None, help="warm-start weights (e.g. the current best.pt)")
    ap.add_argument("--resume", action="store_true", help="continue <out>/last.pt")
    ap.add_argument("--hours", type=float, default=None, help="pause by itself after this many hours")
    ap.add_argument("--limit", type=int, default=None, help="use only N train/val images (smoke test)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--weights", type=Path, default=None, help="checkpoint for --eval-only")
    ap.add_argument("--split", default="valid", help="split for --eval-only")
    args = ap.parse_args()
    if args.resume:
        # Same settings as the run being resumed; only session options
        # (--hours, --workers, --device) can differ.
        saved = json.loads((args.out_root / args.name / "args.json").read_text())
        for k, v in saved.items():
            if k not in ("resume", "hours", "workers", "device", "init"):
                setattr(args, k, Path(v) if k in ("data", "cache", "out_root", "weights") and v not in (None, "None") else v)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available()
                                          else "mps" if torch.backends.mps.is_available() else "cpu"))
    cache = args.cache or (args.data.parent / "Aariz_cache")
    sigma = args.sigma or (3.0 if args.imgsz <= 256 else 4.0)

    if args.eval_only:
        ck = torch.load(args.weights, map_location="cpu", weights_only=False)
        ta = ck.get("args", {}) or {}
        model = build_hrnet(ta.get("model", "hrnet_w32"), NUM_LANDMARKS,
                            uncertainty=any(k.startswith("uncertainty.") for k in ck["model"]))
        model.load_state_dict(ck["model"])
        model.to(device)
        items = load_split(args.data, args.split, args.annotators)[: args.limit]
        res, E, _ = evaluate(model, items, args.imgsz, device, cache, unc=model.uncertainty is not None)
        print(json.dumps(res, indent=1))
        return

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = args.out_root / args.name
    out.mkdir(parents=True, exist_ok=True)

    train_items = load_split(args.data, "train", args.annotators)[: args.limit]
    val_items = load_split(args.data, "valid", args.annotators)[: args.limit]
    print(f"[train] {len(train_items)} train / {len(val_items)} valid images, imgsz {args.imgsz}, "
          f"sigma {sigma}, device {device}; caching resized images in {cache} (first run only)")
    ds = TrainSet(train_items, args.imgsz, sigma, cache, args)
    for it in val_items:
        cached_image(it, args.imgsz, cache)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                    num_workers=args.workers, persistent_workers=args.workers > 0,
                    worker_init_fn=_worker_init)

    model = build_hrnet("hrnet_w32", NUM_LANDMARKS, uncertainty=args.uncertainty).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(dl)

    def lr_at(epoch_float):
        if epoch_float < args.warmup_epochs:
            return args.lr * max(epoch_float / args.warmup_epochs, 0.01)
        t = (epoch_float - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(t, 1.0)))

    start_epoch, best, since_best = 0, float("inf"), 0
    last = out / "last.pt"
    if args.resume:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best, since_best = ck["epoch"] + 1, ck["best_mre"], ck.get("since_best", 0)
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
        print(f"[train] resumed {last}: next epoch {start_epoch}, best val MRE {best:.3f} mm")
    elif args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        print(f"[train] warm start from {args.init} (new layers: {len(missing)}, ignored: {len(unexpected)})")
    if not args.resume:
        (out / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=1))

    lm_w = torch.ones(NUM_LANDMARKS)
    for s in WEAK:
        lm_w[LANDMARK_SYMBOLS.index(s)] = args.weak_weight
    lm_w = (lm_w / lm_w.mean()).to(device)

    stop = {"flag": False}
    def on_sigint(*_):
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        print("\n[train] Ctrl+C: pausing at the end of this epoch (press again to stop now; "
              "the last finished epoch is already saved).")
    signal.signal(signal.SIGINT, on_sigint)
    t_start = time.time()
    log_path = out / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    logw = csv.writer(log)
    if new_log:
        logw.writerow(["epoch", "lr", "loss", "unc_loss", "val_mre_mm", "sdr_2.0", "sdr_2.5", "sdr_3.0", "sdr_4.0",
                       "unc_auc_gt4mm", "minutes"])

    model.train()
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tot, tot_u, nb = 0.0, 0.0, 0
        for bi, (x, target, pts_hm, valid) in enumerate(dl):
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch + bi / steps_per_epoch)
            x, target, valid = x.to(device), target.to(device), valid.to(device)
            hm, logb = model(x, return_uncertainty=True)
            per = awing_loss(hm, target).mean((2, 3))                  # (B, N)
            m = valid.float() * lm_w
            loss = (per * m).sum() / m.sum().clamp(min=1)
            u = torch.zeros((), device=device)
            if logb is not None:
                with torch.no_grad():
                    c, _ = decode_heatmaps_subpixel(hm.detach().float().cpu())
                    d = (c - pts_hm).norm(dim=-1).to(device)            # heatmap px
                # 2-D Laplace NLL: d / b + 2 log b
                u = ((d / logb.exp() + 2 * logb) * valid.float()).sum() / valid.float().sum().clamp(min=1)
                loss = loss + args.unc_weight * u
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot += loss.item(); tot_u += u.item(); nb += 1
        res, _, _ = evaluate(model, val_items, args.imgsz, device, cache, unc=args.uncertainty)
        mins = (time.time() - t0) / 60
        improved = res["mre_mm"] < best
        if improved:
            best, since_best = res["mre_mm"], 0
        else:
            since_best += 1
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                 "best_mre": best, "since_best": since_best,
                 "args": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                          "model": "hrnet_w32", "sigma": sigma},
                 "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()},
                 "val": res}
        tmp = out / "last.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, last)
        if improved:
            torch.save({k: v for k, v in state.items() if k not in ("optimizer", "rng")}, out / "best.pt.tmp")
            os.replace(out / "best.pt.tmp", out / "best.pt")
        logw.writerow([epoch, f"{lr_at(epoch + 1):.2e}", f"{tot / nb:.5f}", f"{tot_u / nb:.4f}", f"{res['mre_mm']:.4f}",
                       *(f"{res[f'sdr_{t}']:.2f}" for t in (2.0, 2.5, 3.0, 4.0)),
                       f"{res.get('unc_auc_gt4mm') or ''}", f"{mins:.1f}"])
        log.flush()
        print(f"[train] epoch {epoch + 1}/{args.epochs}  loss {tot / nb:.4f}  val MRE {res['mre_mm']:.3f} mm  "
              f"SDR2mm {res['sdr_2.0']:.1f}%  {'(best) ' if improved else ''}{mins:.1f} min"
              + (f"  unc AUC {res['unc_auc_gt4mm']:.3f}" if res.get("unc_auc_gt4mm") else ""))
        if since_best >= args.patience:
            print(f"[train] no improvement for {args.patience} epochs: finished. Best: {out / 'best.pt'}")
            break
        if stop["flag"]:
            print(f"[train] paused after epoch {epoch + 1}. Resume with the same command plus --resume.")
            break
        if args.hours and (time.time() - t_start) / 3600 >= args.hours:
            print(f"[train] {args.hours} h reached: paused after epoch {epoch + 1}. Resume with --resume.")
            break
    log.close()


if __name__ == "__main__":
    main()
