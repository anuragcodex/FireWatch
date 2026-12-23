"""Stage 2: send Stage-1 candidates to the VLM checker and write fused predictions.

    # E5 (ours): BEFORE | NOW pair
    python scripts/run_vlm.py --root $FIGLIB --run runs/fire/memory_motion_s0 --mode pair
    # E4 (SmokeBench-style baseline): single image
    python scripts/run_vlm.py --root $FIGLIB --run runs/fire/memory_motion_s0 --mode single

Candidates = frames whose Stage-1 score passes a LOOSE threshold, chosen on validation so that Stage 1 alone
would give --cand-fa-per-hour false alarms (default 6/hour). Only candidates are sent to the VLM, which keeps
cost low; the share of frames sent is reported.

Fused score:  candidate -> stage1_score * vlm_smoke_prob ;  non-candidate -> stage1_score * 0.1
Output: a new run folder  <run>+vlm_<mode>  with pred_val.csv / pred_test.csv (same format, so evaluate.py works),
verdicts_<split>.csv with the VLM's label and reason, and a few example composites.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch.infer import load_maps  # noqa: E402
from firewatch.memory import ImageCache, MemoryConfig, before_now_composite, reference_image  # noqa: E402
from firewatch.metrics import threshold_for_fa_rate  # noqa: E402
from firewatch.models import map_to_box  # noqa: E402
from firewatch.pipeline import load_json, load_planned, save_json  # noqa: E402
from firewatch.vlm import VLMChecker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--run", required=True, help="Stage-1 run folder (from train.py or run_novelty.py)")
ap.add_argument("--mode", choices=["pair", "single"], default="pair")
ap.add_argument("--backend", choices=["qwen", "mock"], default="qwen")
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct",
                help="on a free T4 GPU use Qwen/Qwen2.5-VL-3B-Instruct, or keep 7B with --4bit")
ap.add_argument("--4bit", dest="load_4bit", action="store_true", help="4-bit quantization (pip install bitsandbytes)")
ap.add_argument("--size", type=int, nargs=2, default=(896, 672), metavar=("W", "H"), help="resolution shown to the VLM")
ap.add_argument("--cand-fa-per-hour", type=float, default=6.0)
ap.add_argument("--weather", default="", help="optional CSV: sequence,epoch_hour,weather_text (from fetch_weather.py)")
ap.add_argument("--save-examples", type=int, default=20)
ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. _weather")
a = ap.parse_args()

run = Path(a.run)
cfg = load_json(run / "run.json")
args = cfg["args"]
mem = cfg["memory"]
planned = load_planned(args.get("index", "data/index.csv"), args["split"],
                       MemoryConfig(lag_s=mem["lag_s"], k=mem["k"], mem_step_s=mem["mem_step_s"]))
images = ImageCache(a.root, tuple(a.size))
checker = VLMChecker(a.backend, a.model, load_4bit=a.load_4bit)
weather = None
if a.weather:
    weather = pd.read_csv(a.weather).set_index(["sequence", "epoch_hour"])["weather_text"].to_dict()

out = Path(str(run) + f"+vlm_{a.mode}{a.tag}")
(out / "examples").mkdir(parents=True, exist_ok=True)
val = pd.read_csv(run / "pred_val.csv")
cand_thr = threshold_for_fa_rate(val, a.cand_fa_per_hour)
stats = {"cand_threshold": cand_thr}

for split in ("val", "test"):
    pred = pd.read_csv(run / f"pred_{split}.csv")
    maps = load_maps(run / f"maps_{split}.npz")
    is_cand = pred["score"] >= cand_thr
    verdicts, saved = [], 0
    for i in tqdm(np.where(is_cand)[0], desc=f"{split} VLM"):
        rid = int(pred.at[i, "row_id"])
        now = images(planned.at[rid, "path"])
        box = map_to_box(maps[rid], tuple(a.size), thr=0.5)
        if a.mode == "pair":
            ref = reference_image([images(planned.at[m, "path"]) for m in planned.at[rid, "mem_ids"]])
            img = before_now_composite(ref, now, box)
        else:
            img = before_now_composite(now, now, box).crop((a.size[0] + 8, 0, 2 * a.size[0] + 8, a.size[1] + 22))
        w_text = None
        if weather is not None:
            w_text = weather.get((pred.at[i, "sequence"], int(pred.at[i, "epoch"]) // 3600 * 3600))
        v = checker.check(img, a.mode, w_text)
        verdicts.append({"row_id": rid, "label_vlm": v.label, "confidence": v.confidence,
                         "smoke_prob": v.smoke_prob, "reason": v.reason})
        if saved < a.save_examples:
            img.save(out / "examples" / f"{split}_{rid}_{v.label}.jpg")
            saved += 1
    vd = pd.DataFrame(verdicts, columns=["row_id", "label_vlm", "confidence", "smoke_prob", "reason"])
    vd.to_csv(out / f"verdicts_{split}.csv", index=False)
    fused = pred.merge(vd[["row_id", "smoke_prob"]], on="row_id", how="left")
    fused["score"] = np.where(fused["smoke_prob"].notna(), fused["score"] * fused["smoke_prob"], fused["score"] * 0.1)
    fused.drop(columns="smoke_prob").to_csv(out / f"pred_{split}.csv", index=False)
    shutil.copy(run / f"maps_{split}.npz", out / f"maps_{split}.npz")
    stats[f"{split}_frames"] = int(len(pred))
    stats[f"{split}_sent_to_vlm"] = int(is_cand.sum())
    stats[f"{split}_share_sent"] = float(is_cand.mean())
    # deployment-relevant: in real life >99% of frames are no-smoke, so report the share of NO-SMOKE frames sent
    stats[f"{split}_share_nosmoke_sent"] = float(is_cand[pred["label"] == 0].mean())
    print(f"{split}: sent {int(is_cand.sum())}/{len(pred)} frames ({is_cand.mean():.1%}) to the VLM; "
          f"no-smoke frames sent: {stats[f'{split}_share_nosmoke_sent']:.1%}")

save_json({**cfg, "vlm": {**vars(a), **stats}}, out / "run.json")
print(f"wrote {out}")
