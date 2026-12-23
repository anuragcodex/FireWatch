"""Train a Stage-1 detector for one input variant, then save val/test predictions.

    python scripts/train.py --root $FIGLIB --index data/index.csv --split data/split_fire.csv \
        --variant memory --out runs/fire/memory_s0 --seed 0

Variants: plain (E1), multiframe (E2), memory (E3), memory_motion (E3 + motion). See firewatch/data/dataset.py.
All variants train and evaluate on exactly the same frames (frames that have full memory + 2 previous frames).
"""
import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch.data.dataset import VARIANTS, FrameDataset  # noqa: E402
from firewatch.infer import predict, save_predictions  # noqa: E402
from firewatch.memory import ImageCache, MemoryConfig  # noqa: E402
from firewatch.models import SmokeMapNet  # noqa: E402
from firewatch.pipeline import best_device, load_planned, rows_for, safe_workers, save_json, seed_everything  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="FIgLib root folder")
ap.add_argument("--index", default="data/index.csv")
ap.add_argument("--split", default="data/split_fire.csv")
ap.add_argument("--variant", choices=list(VARIANTS), default="memory")
ap.add_argument("--backbone", default="resnet34")
ap.add_argument("--no-pretrained", action="store_true")
ap.add_argument("--size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
ap.add_argument("--crop-top", type=float, default=0.0)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--max-train", type=int, default=0, help="subsample training frames (0 = all), for quick tests")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lag", type=int, default=600, help="memory lag in seconds")
ap.add_argument("--mem-k", type=int, default=5)
ap.add_argument("--mem-step", type=int, default=60, help="seconds between memory frames")
ap.add_argument("--out", required=True)
a = ap.parse_args()
a.workers = safe_workers(a.workers)

seed_everything(a.seed)
device = best_device()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
mem_cfg = MemoryConfig(lag_s=a.lag, k=a.mem_k, mem_step_s=a.mem_step)
planned = load_planned(a.index, a.split, mem_cfg)
images = ImageCache(a.root, tuple(a.size), a.crop_top)

tr, va, te = rows_for(planned, "train"), rows_for(planned, "val"), rows_for(planned, "test")
if a.max_train and len(tr) > a.max_train:
    tr = np.random.default_rng(a.seed).choice(tr, a.max_train, replace=False)
print(f"frames  train {len(tr)}  val {len(va)}  test {len(te)}   (eligible = full memory + 2 previous frames)")

ds_tr = FrameDataset(planned, tr, images, a.variant, augment=True)
dl_tr = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=len(tr) > a.bs)
model = SmokeMapNet(a.backbone, in_chans=ds_tr.in_chans, pretrained=not a.no_pretrained).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.epochs * len(dl_tr)))
pos = planned.loc[tr, "label"].mean()
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=device))
scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

best_ap, history = -1.0, []
for ep in range(a.epochs):
    model.train()
    t0, tot, n = time.time(), 0.0, 0
    for x, y, _ in dl_tr:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logit, _ = model(x)
            loss = loss_fn(logit.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot, n = tot + loss.item() * len(y), n + len(y)
    pv, _ = predict(model, planned, va, images, a.variant, a.bs, a.workers, device)
    ap_val = average_precision_score(pv["label"], pv["score"]) if pv["label"].nunique() > 1 else float("nan")
    history.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_ap": ap_val, "sec": time.time() - t0})
    print(f"epoch {ep}  loss {tot / max(n, 1):.4f}  val AP {ap_val:.4f}  ({time.time() - t0:.0f}s)")
    if not (ap_val <= best_ap):  # also saves when AP is nan (single-class val in tiny tests)
        best_ap = ap_val if ap_val == ap_val else best_ap
        torch.save(model.state_dict(), out / "model.pt")

model.load_state_dict(torch.load(out / "model.pt", map_location=device))
for name, rows in (("val", va), ("test", te)):
    pred, maps = predict(model, planned, rows, images, a.variant, a.bs, a.workers, device)
    save_predictions(pred, maps, out, name)
save_json({"args": vars(a), "memory": asdict(mem_cfg), "history": history, "best_val_ap": best_ap,
           "in_chans": ds_tr.in_chans, "views": list(VARIANTS[a.variant])}, out / "run.json")
print(f"saved model + predictions to {out}")
