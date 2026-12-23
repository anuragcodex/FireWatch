"""FireWatch research toolkit (v2).

Three things live here:

1. ``extract_sequence``  - one pass over a recording with a frozen DINOv2 backbone. For every frame it computes
   per-patch *memory descriptors* (how new is this patch compared with the camera's normal view, how much does
   this patch normally vary, did it already look new one minute ago, ...) and the frame scores of all
   training-free methods. Descriptors are small (about 24 channels on a 34 x 46 patch grid), so they are cached
   once and every trained model afterwards trains in seconds.
2. ``MemoryHead``        - a small convolutional head trained on those descriptors (multiple-instance learning:
   frame labels only, a patch-level smoke map comes out for free). Choosing which descriptor groups it may see
   gives fair baselines with the *same* model: single-frame, previous-frames (SmokeyNet-style motion), and
   ablations of our memory components.
3. Fast, leakage-free evaluation - grouped k-fold cross-validation (by fire or by camera site), thresholds chosen
   on a held-out validation fold, operating points defined by false alarms per camera-hour, alert-budget curves,
   and paired bootstrap confidence intervals over fires.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PROJ = 8
DESC_NAMES = (["nov_mem", "nov_mem_r2", "self_var", "nov_norm", "nov_prev1", "nov_prev2", "pers_anch", "ypos"]
              + [f"now_p{i}" for i in range(N_PROJ)] + [f"diff_p{i}" for i in range(N_PROJ)])
GROUPS = {
    "appearance": ["ypos"] + [f"now_p{i}" for i in range(N_PROJ)],
    "motion": ["nov_prev1", "nov_prev2"],
    "memory": ["nov_mem", "nov_mem_r2"] + [f"diff_p{i}" for i in range(N_PROJ)],
    "normality": ["self_var", "nov_norm"],
    "persistence": ["pers_anch"],
}
ALL_GROUPS = tuple(GROUPS)

# training-free methods (column names in the score table)
TF_BASELINES = ["pixel_prev (frame differencing)", "pixel_memory (background subtraction)",
                "dino_prev (feature differencing)", "dino_memory (FireWatch v1)", "dino_memory + persistence (FireWatch v1)"]
TF_OURS = ["normalized memory (OURS, training-free)", "normalized memory + anchored persistence (OURS, training-free)"]

# trained heads: name -> descriptor groups it may use
HEADS = {
    "single-frame head (no memory)": ["appearance"],
    "motion head (previous frames, SmokeyNet-style)": ["appearance", "motion"],
    "FireWatch head (OURS, full)": list(ALL_GROUPS),
    "OURS without normality": [g for g in ALL_GROUPS if g != "normality"],
    "OURS without persistence": [g for g in ALL_GROUPS if g != "persistence"],
    "OURS without memory (motion + normality only)": ["appearance", "motion", "normality", "persistence"],
}
OURS_HEAD = "FireWatch head (OURS, full)"


def channels(groups) -> list[int]:
    names = [n for g in groups for n in GROUPS[g]]
    return [DESC_NAMES.index(n) for n in names]


# ============================================================================ 1. descriptors
class Backbone:
    """Frozen DINOv2 that returns L2-normalised patch features N x D x h x w."""

    def __init__(self, name="vit_small_patch14_dinov2.lvd142m", pretrained=True, device=None, size_wh=(644, 476)):
        import timm
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = timm.create_model(name, pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        self.model.eval().to(self.device).to(self.dtype)
        self.patch = self.model.patch_embed.patch_size[0]
        self.W, self.H = size_wh
        self.gh, self.gw = self.H // self.patch, self.W // self.patch
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        d = self.model.num_features
        g = torch.Generator().manual_seed(0)  # fixed random projection: no fitting, no leakage
        self.proj = torch.linalg.qr(torch.randn(d, N_PROJ, generator=g))[0].to(self.device)

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray, batch=16) -> torch.Tensor:
        out = []
        for b in range(0, len(imgs), batch):
            x = torch.from_numpy(np.ascontiguousarray(imgs[b:b + batch])).permute(0, 3, 1, 2).to(self.device, self.dtype)
            tok = self.model.forward_features((x - self.mean) / self.std)[:, self.model.num_prefix_tokens:]
            f = F.normalize(tok.float(), dim=-1).transpose(1, 2).reshape(len(x), -1, self.gh, self.gw)
            out.append(f.to(self.dtype))
        return torch.cat(out)


def novelty(cur: torch.Tensor, refs: torch.Tensor, r: int = 1) -> torch.Tensor:
    """1 - best cosine similarity of each patch of `cur` (D x h x w) to the same place (+/- r patches) in any ref."""
    k = 2 * r + 1
    K, D, h, w = refs.shape
    u = F.unfold(refs.float(), k, padding=r).view(K, D, k * k, h * w)
    return (1 - (u * cur.float().view(1, D, 1, h * w)).sum(1).amax(dim=(0, 1))).view(h, w)


def top_mean(a, frac=0.01) -> float:
    v = np.sort(np.asarray(a, dtype=np.float32).ravel())[::-1]
    return float(v[:max(1, int(len(v) * frac))].mean())


@torch.no_grad()
def extract_sequence(P: pd.DataFrame, ids: np.ndarray, imgs: np.ndarray, bb: Backbone):
    """Descriptors + training-free scores for every eligible frame of one recording.

    P: planned frame table (plan_frames + 'ok' column). ids: row ids of this recording in time order.
    imgs: the recording's frames (N x H x W x 3, [0,1]). Returns (desc float16 n x C x h x w, list of score dicts).
    """
    feats = bb(imgs)
    pos = {int(i): k for k, i in enumerate(ids)}
    small = imgs[:, ::4, ::4].mean(-1)
    h, w = feats.shape[2:]
    ypos = torch.linspace(0, 1, h, device=feats.device).view(h, 1).expand(h, w)
    nov_norm_maps: dict[int, torch.Tensor] = {}
    descs, rows = [], []
    for gid in ids:
        mem = P.at[gid, "mem_ids"]
        if len(mem) == 0:
            continue
        k = pos[int(gid)]
        km = [pos[int(m)] for m in mem]
        cur, refs = feats[k], feats[km]
        nov_mem = novelty(cur, refs, 1)
        # how much does this patch normally vary? novelty of each memory frame w.r.t. the other memory frames
        self_var = torch.stack([novelty(refs[j], torch.cat([refs[:j], refs[j + 1:]]), 1)
                                for j in range(len(km))]).amax(0) if len(km) > 1 else torch.zeros_like(nov_mem)
        nov_norm = torch.relu(nov_mem - self_var)
        nov_norm_maps[int(gid)] = nov_norm
        if not bool(P.at[gid, "ok"]):
            continue
        kp1, kp2 = pos[int(P.at[gid, "prev1_id"])], pos[int(P.at[gid, "prev2_id"])]
        prev_norm = nov_norm_maps.get(int(P.at[gid, "prev1_id"]))
        if prev_norm is None:
            pers = torch.zeros_like(nov_norm)
        else:  # "anchored": new now AND new one minute ago at (almost) the same place
            pers = torch.minimum(nov_norm, F.max_pool2d(prev_norm[None, None], 3, 1, 1)[0, 0])
        nov_prev1 = novelty(cur, feats[kp1:kp1 + 1], 1)
        nov_prev2 = novelty(cur, feats[kp2:kp2 + 1], 1)
        now_p = torch.einsum("dhw,dk->khw", cur.float(), bb.proj)
        diff_p = torch.einsum("dhw,dk->khw", (cur.float() - refs.float().mean(0)), bb.proj)
        d = torch.cat([torch.stack([nov_mem, novelty(cur, refs, 2), self_var, nov_norm, nov_prev1, nov_prev2,
                                    pers, ypos]), now_p, diff_p])
        descs.append(d.half().cpu().numpy())
        rows.append({
            "row_id": int(gid), "sequence": P.at[gid, "sequence"], "epoch": int(P.at[gid, "epoch"]),
            "offset_s": int(P.at[gid, "offset_s"]), "label": int(P.at[gid, "label"]),
            "fire_id": f"{P.at[gid, 'date']}_{P.at[gid, 'fire']}", "site": P.at[gid, "site"],
            TF_BASELINES[0]: top_mean(np.abs(small[k] - small[kp1])),
            TF_BASELINES[1]: top_mean(np.abs(small[k] - np.median(small[km], 0))),
            TF_BASELINES[2]: top_mean(nov_prev1.cpu().numpy()),
            TF_BASELINES[3]: top_mean(nov_mem.cpu().numpy()),
            TF_OURS[0]: top_mean(nov_norm.cpu().numpy()),
            TF_OURS[1]: top_mean(pers.cpu().numpy()),
        })
    desc = np.stack(descs) if descs else np.zeros((0, len(DESC_NAMES), h, w), np.float16)
    return desc, rows


def add_frame_persistence(R: pd.DataFrame) -> pd.DataFrame:
    """FireWatch v1 persistence: frame score = min(score now, score one frame earlier)."""
    R = R.sort_values(["sequence", "epoch"]).reset_index(drop=True)
    R[TF_BASELINES[4]] = R.groupby("sequence")[TF_BASELINES[3]].transform(
        lambda s: np.minimum(s, s.shift(1).fillna(0)))
    return R


# ============================================================================ 2. trained head
class MemoryHead(nn.Module):
    """Small fully-convolutional head: descriptors -> patch smoke logits -> frame logit (smooth-max MIL)."""

    def __init__(self, c_in: int, width: int = 48, depth: int = 3, dropout: float = 0.1, r: float = 5.0):
        super().__init__()
        layers, c = [], c_in
        for _ in range(depth):
            layers += [nn.Conv2d(c, width, 3, padding=1), nn.BatchNorm2d(width), nn.GELU()]
            c = width
        layers += [nn.Dropout2d(dropout), nn.Conv2d(width, 1, 1)]
        self.net = nn.Sequential(*layers)
        self.r = r

    def patch_logits(self, x):
        return self.net(x)[:, 0]

    def forward(self, x):
        m = self.patch_logits(x).flatten(1)
        return (torch.logsumexp(self.r * m, 1) - math.log(m.shape[1])) / self.r


@dataclass
class TrainConfig:
    epochs: int = 12
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    width: int = 48
    depth: int = 3


def _standardise(X, idx, chans, device):
    x = torch.as_tensor(X[idx][:, chans]).to(device).float()
    return x


def train_head(X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, chans: list[int], seed: int,
               cfg: TrainConfig, device: str):
    """Train on rows `tr`, keep the epoch with the best validation AP. Returns (model, mean, std)."""
    from sklearn.metrics import average_precision_score
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr = torch.as_tensor(X[tr][:, chans]).float()
    mu = Xtr.mean((0, 2, 3), keepdim=True)
    sd = Xtr.std((0, 2, 3), keepdim=True) + 1e-4
    Xtr = ((Xtr - mu) / sd).to(device)
    ytr = torch.as_tensor(y[tr]).float().to(device)
    model = MemoryHead(len(chans), cfg.width, cfg.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * max(1, math.ceil(len(tr) / cfg.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state = -1.0, None
    for _ in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=g)
        for b in range(0, len(tr), cfg.batch):
            j = perm[b:b + cfg.batch].to(device)
            xb = Xtr[j]
            if torch.rand(1, generator=g).item() < 0.5:
                xb = xb.flip(-1)  # horizontal flip; every descriptor is flip-safe
            loss = F.binary_cross_entropy_with_logits(model(xb), ytr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        pv = predict_head(model, mu, sd, X, va, chans, device)
        ap = average_precision_score(y[va], pv) if len(np.unique(y[va])) > 1 else 0.0
        if ap > best:
            best, best_state = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), mu, sd


@torch.no_grad()
def predict_head(model, mu, sd, X, idx, chans, device, batch=256, maps=False):
    model.eval()
    out, mp = [], []
    for b in range(0, len(idx), batch):
        x = ((torch.as_tensor(X[idx[b:b + batch]][:, chans]).float() - mu) / sd).to(device)
        out.append(torch.sigmoid(model(x)).cpu().numpy())
        if maps:
            mp.append(torch.sigmoid(model.patch_logits(x)).cpu().numpy())
    p = np.concatenate(out) if out else np.zeros(0)
    return (p, np.concatenate(mp)) if maps else p


# ============================================================================ 3. evaluation
def group_folds(groups: pd.Series, k: int = 5, seed: int = 0) -> np.ndarray:
    """Assign whole groups (fires or camera sites) to k folds, balancing the number of frames per fold."""
    rng = np.random.default_rng(seed)
    sizes = groups.value_counts()
    order = list(sizes.index)
    rng.shuffle(order)
    order.sort(key=lambda gname: -sizes[gname])  # largest first, ties in random order
    load, assign = np.zeros(k), {}
    for gname in order:
        f = int(np.argmin(load))
        assign[gname] = f
        load[f] += sizes[gname]
    return groups.map(assign).to_numpy()


class FastEval:
    """Vectorised alarm metrics on one frame table (same definitions as firewatch.metrics)."""

    def __init__(self, df: pd.DataFrame, horizon_min: float = 40.0):
        df = df.sort_values(["sequence", "epoch"])
        self.order = df.index.to_numpy()
        self.seq = df["sequence"].to_numpy()
        self.label = df["label"].to_numpy().astype(bool)
        self.offset = df["offset_s"].to_numpy()
        self.fire = df["fire_id"].to_numpy()
        codes, self.seq_names = pd.factorize(self.seq)
        self.codes = codes
        self.nseq = len(self.seq_names)
        sp = df.groupby("sequence")["epoch"].diff().dropna()
        self.spacing = float(sp.median()) if len(sp) else 60.0
        self.neg_hours = self.label.__invert__().sum() * self.spacing / 3600.0
        self.eligible_pos = self.label & (self.offset <= horizon_min * 60)
        self.has_fire = np.zeros(self.nseq, bool)
        self.has_fire[np.unique(codes[self.eligible_pos])] = True
        # order of negative frames inside each sequence, for rising-edge counting
        self.neg_idx = np.where(~self.label)[0]
        self.pos_idx = np.where(self.eligible_pos)[0]

    def fa_events(self, alarm):
        a = alarm[self.neg_idx].astype(int)
        c = self.codes[self.neg_idx]
        prev = np.concatenate([[0], a[:-1]])
        prev[np.concatenate([[True], c[1:] != c[:-1]])] = 0
        return int(((a == 1) & (prev == 0)).sum())

    def per_sequence_ttd(self, alarm):
        """minutes to first alarm on eligible smoke frames per sequence (nan = missed, -inf = no smoke)."""
        ttd = np.full(self.nseq, np.nan)
        hit = self.pos_idx[alarm[self.pos_idx]]
        # first hit per sequence (frames are time ordered)
        c = self.codes[hit]
        first = np.unique(c, return_index=True)
        ttd[first[0]] = self.offset[hit[first[1]]] / 60.0
        ttd[~self.has_fire] = -np.inf
        return ttd

    def metrics_at(self, s_sorted, thr):
        alarm = s_sorted >= thr
        ttd = self.per_sequence_ttd(alarm)
        fired = ttd[self.has_fire]
        det = ~np.isnan(fired)
        ev = self.fa_events(alarm)
        return {"detection_rate": float(det.mean()) if len(fired) else np.nan,
                "fires_caught": int(det.sum()), "n_fires": int(len(fired)),
                "ttd_median_min": float(np.median(fired[det])) if det.any() else np.nan,
                "ttd_mean_min": float(fired[det].mean()) if det.any() else np.nan,
                "fa_events": ev, "fa_per_cam_hour": ev / self.neg_hours if self.neg_hours > 0 else np.nan,
                "seq_ttd": ttd}

    def fa_events_for(self, s_sorted, thresholds):
        """False-alarm EVENTS for many thresholds at once (exact, vectorised).

        An event starts at a no-smoke frame that alarms while the previous no-smoke frame of the same recording
        does not: count(thr) = #{s_i >= thr} - #{min(s_i, s_prev(i)) >= thr}. Note that this count is NOT monotone in
        the threshold (removing one alarming frame from the middle of a run splits one event into two), which is why
        the threshold search below scans every candidate instead of using binary search.
        """
        neg = s_sorted[self.neg_idx]
        c = self.codes[self.neg_idx]
        prev = np.concatenate([[-np.inf], neg[:-1]])
        if len(c):
            prev[np.concatenate([[True], c[1:] != c[:-1]])] = -np.inf
        a, m = np.sort(neg), np.sort(np.minimum(neg, prev))
        t = np.asarray(thresholds, float)
        return (len(a) - np.searchsorted(a, t, side="left")) - (len(m) - np.searchsorted(m, t, side="left"))

    def threshold_for(self, s_sorted, max_fa_per_hour):
        """Lowest threshold whose false-alarm rate on this table is <= max_fa_per_hour (exact scan of all candidates).

        The false-alarm rate only changes at no-smoke scores, so the candidates are 'below every score' and 'just above
        each no-smoke score' (the next representable float, so no other score can fall in between). Detection can only fall as the threshold rises, so the lowest feasible threshold is optimal.
        """
        neg = np.unique(s_sorted[~self.label])
        cands = np.concatenate([[np.nextafter(s_sorted.min(), -np.inf)], np.nextafter(neg, np.inf)])
        if self.neg_hours <= 0:
            return float(cands[0])
        ok = self.fa_events_for(s_sorted, cands) / self.neg_hours <= max_fa_per_hour
        return float(cands[np.argmax(ok)]) if ok.any() else float(cands[-1])


def cv_operating_points(R: pd.DataFrame, score_col: str, fold: np.ndarray, val_of: dict, budgets_per_day,
                        val_scores: dict | None = None):
    """For each budget: per test fold pick the threshold on its validation fold, apply it to the test fold.

    val_scores: optional {test_fold: Series of scores on the validation rows} (trained models score the validation
    fold with the model of that test fold). Training-free methods just use R[score_col].
    Returns {budget: pooled metrics incl. recording- and unique-fire detection rates and per-recording ttd}.
    "Recordings" are camera views (one camera watching one fire); a fire seen by several cameras has several.
    """
    fire_of = R.groupby("sequence")["fire_id"].first()
    out = {b: [] for b in budgets_per_day}
    for f in np.unique(fold):
        te = R[fold == f]
        va = R[fold == val_of[f]].copy()
        if val_scores is not None:
            va[score_col] = val_scores[f].loc[va.index]
        ev_va, ev_te = FastEval(va), FastEval(te)
        s_va = va[score_col].loc[ev_va.order].to_numpy(float)
        s_te = te[score_col].loc[ev_te.order].to_numpy(float)
        for b in budgets_per_day:
            thr = ev_va.threshold_for(s_va, b / 24.0)
            m = ev_te.metrics_at(s_te, thr)
            out[b].append((ev_te, m))
    res = {}
    for b, parts in out.items():
        caught = sum(m["fires_caught"] for _, m in parts)
        n = sum(m["n_fires"] for _, m in parts)
        ev = sum(m["fa_events"] for _, m in parts)
        hours = sum(e.neg_hours for e, _ in parts)
        ttd = pd.concat([pd.Series(m["seq_ttd"], index=e.seq_names) for e, m in parts])
        det = ttd[np.isfinite(ttd)]
        # unique fires: a fire counts as detected if ANY of its cameras (recordings) detected it
        rec = ttd[np.isfinite(ttd.fillna(0))]                       # recordings that contain smoke
        fire_det = (~rec.isna()).groupby(fire_of.reindex(rec.index).to_numpy()).any()
        res[b] = {"detection_rate": caught / n if n else np.nan, "fires_caught": caught, "n_fires": n,
                  "fire_detection_rate": float(fire_det.mean()) if len(fire_det) else np.nan,
                  "n_unique_fires": int(len(fire_det)),
                  "ttd_median_min": float(det.median()) if len(det) else np.nan,
                  "fa_per_cam_hour": ev / hours if hours else np.nan, "seq_ttd": ttd}
    return res


def paired_bootstrap(R: pd.DataFrame, a: str, b: str, n: int = 1000, seed: int = 0, early_min: float | None = None,
                     cluster: str = "fire_id"):
    """Bootstrap over fires of ROC-AUC(a) - ROC-AUC(b) and AP(a) - AP(b). Returns dict of mean and 95% CI."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    D = R if early_min is None else R[(R.label == 0) | (R.offset_s < early_min * 60)]
    groups = {g: idx.to_numpy() for g, idx in D.groupby(cluster).groups.items()}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    ya, sa, sb = D["label"].to_numpy(), D[a].to_numpy(), D[b].to_numpy()
    pos_of = {g: D.index.get_indexer(ix) for g, ix in groups.items()}
    dauc, dap = [], []
    for _ in range(n):
        pick = np.concatenate([pos_of[k] for k in rng.choice(keys, len(keys))])
        y = ya[pick]
        if y.min() == y.max():
            continue
        dauc.append(roc_auc_score(y, sa[pick]) - roc_auc_score(y, sb[pick]))
        dap.append(average_precision_score(y, sa[pick]) - average_precision_score(y, sb[pick]))
    q = lambda v: (float(np.mean(v)), *map(float, np.percentile(v, [2.5, 97.5])))
    return {"d_auc": q(dauc), "d_ap": q(dap)}


def bootstrap_detection_gain(ttd_a: pd.Series, ttd_b: pd.Series, fire_of: pd.Series, n=1000, seed=0):
    """Bootstrap over fires of (share of recordings detected by a) - (share detected by b)."""
    common = ttd_a.index.intersection(ttd_b.index)
    common = common[np.isfinite(ttd_a.loc[common].fillna(0)) & np.isfinite(ttd_b.loc[common].fillna(0))]
    da = (~ttd_a.loc[common].isna()).astype(float)
    db = (~ttd_b.loc[common].isna()).astype(float)
    fires = fire_of.loc[common]
    keys = fires.unique()
    by = {k: np.where(fires.to_numpy() == k)[0] for k in keys}
    rng = np.random.default_rng(seed)
    va, vb = da.to_numpy(), db.to_numpy()
    diffs = []
    for _ in range(n):
        pick = np.concatenate([by[k] for k in rng.choice(keys, len(keys))])
        diffs.append(va[pick].mean() - vb[pick].mean())
    return float(np.mean(diffs)), *map(float, np.percentile(diffs, [2.5, 97.5]))


def fmt_ci(m, lo, hi):
    tag = "better" if lo > 0 else ("worse" if hi < 0 else "n.s.")
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] {tag}"


def timer():
    t0 = time.time()
    return lambda: f"{time.time() - t0:.0f}s"
