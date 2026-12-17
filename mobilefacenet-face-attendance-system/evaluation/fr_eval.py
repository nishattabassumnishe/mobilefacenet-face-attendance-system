"""
fr_eval.py - dataset scanning, augmentation, pair generation, metrics, statistics, plots.
Everything here is plain NumPy / pandas / scikit-learn / scipy / matplotlib.
"""
import os, re, zlib, math
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

from fr_core import read_image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# Augmentation settings used to (re)create the augmented test images. Every value is saved
# next to the images (augmentation_log.csv) and in config_used.json.
AUG_PARAMS = {
    "p_each": 0.5,                 # chance that each transform is applied to an image
    "flip_prob": 0.5,              # random horizontal flip
    "rotation_deg": [-15.0, 15.0], # rotation angle range (degrees)
    "shear_x": [-0.15, 0.15],      # horizontal shear factor range
    "brightness": [0.6, 1.4],      # multiplicative brightness factor range
    "noise_sigma": [2.0, 12.0],    # std-dev of Gaussian noise on the 0-255 scale
    "jpeg_quality": 95,
}


# ------------------------------------------------------------------ dataset
_AUG_RE = re.compile(r"^(?P<src>.*?)(?:\.(?:jpg|jpeg|png|bmp))?_aug_\d+$", re.IGNORECASE)


def source_id_of(stem):
    """'image_8_aug_1' or 'image_8.jpg_aug_1' -> 'image_8'; ordinary names are returned unchanged."""
    m = _AUG_RE.match(stem)
    return m.group("src") if m else stem


def scan_dataset(root, root_dir=None):
    """Return a DataFrame with one row per image: path, rel_path, identity, source_id, is_aug."""
    root = Path(root)
    rows = []
    if not root.exists():
        return pd.DataFrame(columns=["path", "rel_path", "identity", "source_id", "is_aug"])
    for ident in sorted(os.listdir(root)):
        d = root / ident
        if not d.is_dir():
            continue
        for fn in sorted(os.listdir(d)):
            p = d / fn
            if p.suffix.lower() not in IMG_EXT:
                continue
            stem = p.stem
            is_aug = bool(_AUG_RE.match(stem))
            rows.append({"path": str(p),
                         "rel_path": str(p.relative_to(root.parent)).replace("\\", "/"),
                         "identity": ident, "source_id": source_id_of(stem), "is_aug": is_aug})
    return pd.DataFrame(rows)


def _affine_3x3(angle_deg, shear, w, h):
    cx, cy = w / 2.0, h / 2.0
    R = np.eye(3)
    R[:2, :] = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    S = np.array([[1, shear, -shear * cy], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    return S @ R


def augment_image(img, rng, P=AUG_PARAMS):
    """Apply a random subset of: flip, rotation, shear, brightness, Gaussian noise.
    Returns (augmented image, dict of the parameters actually used)."""
    h, w = img.shape[:2]
    use_flip = rng.random() < P["flip_prob"]
    use_rot = rng.random() < P["p_each"]
    use_shear = rng.random() < P["p_each"]
    use_bri = rng.random() < P["p_each"]
    use_noise = rng.random() < P["p_each"]
    if not (use_flip or use_rot or use_shear or use_bri or use_noise):
        use_bri = True                                  # always change something
    angle = float(rng.uniform(*P["rotation_deg"])) if use_rot else 0.0
    shear = float(rng.uniform(*P["shear_x"])) if use_shear else 0.0
    bri = float(rng.uniform(*P["brightness"])) if use_bri else 1.0
    sigma = float(rng.uniform(*P["noise_sigma"])) if use_noise else 0.0
    out = img
    if use_flip:
        out = cv2.flip(out, 1)
    if use_rot or use_shear:
        M = _affine_3x3(angle, shear, w, h)[:2, :]
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32)
    if use_bri:
        out = out * bri
    if use_noise:
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, {"flip": int(use_flip), "rotation_deg": round(angle, 3), "shear_x": round(shear, 4),
                 "brightness": round(bri, 3), "noise_sigma": round(sigma, 3)}


def make_augmented_dataset(orig_df, out_root, seed, params=AUG_PARAMS, log=print):
    """Create ONE augmented copy of every original image. Each image's random parameters depend only on
    (seed, file name), so the result is identical if the step is stopped and restarted."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    n = len(orig_df)
    for k, r in enumerate(orig_df.itertuples(index=False)):
        stem = Path(r.path).stem
        dst_dir = out_root / r.identity
        dst = dst_dir / f"{stem}_aug_1.jpg"
        rng = np.random.default_rng([int(seed), zlib.crc32(r.rel_path.encode("utf-8"))])
        if dst.exists():
            # still need the parameters for the log: regenerate them without writing
            img = read_image(r.path)
            if img is None:
                continue
            _, p = augment_image(img, rng, params)
        else:
            img = read_image(r.path)
            if img is None:
                continue
            aug, p = augment_image(img, rng, params)
            dst_dir.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", aug, [int(cv2.IMWRITE_JPEG_QUALITY), int(params["jpeg_quality"])])
            buf.tofile(str(dst))
        p.update({"identity": r.identity, "source_file": r.rel_path, "aug_file": str(dst.relative_to(out_root.parent)).replace("\\", "/")})
        rows.append(p)
        if (k + 1) % 1000 == 0:
            log(f"  augmented {k + 1}/{n}")
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "augmentation_log.csv", index=False, encoding="utf-8-sig")
    return df


# ------------------------------------------------------------------ similarity
def l2norm(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def pair_similarities(emb, pairs):
    """Cosine similarity of each pair. Pairs that contain an undetected face (NaN embedding) get -1."""
    a = emb[pairs["i1"].values]
    b = emb[pairs["i2"].values]
    bad = np.isnan(a).any(1) | np.isnan(b).any(1)
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    sims = (l2norm(a) * l2norm(b)).sum(1)
    sims[bad] = -1.0
    return sims.astype(np.float32), ~bad


# ------------------------------------------------------------------ pairs
def make_pairs(man, identities, n_pos, n_neg, seed, use_aug):
    """Random positive / negative pairs of manifest rows.
    * images are sampled from ALL images (also those where no face was found - those pairs count as misses)
    * the two images of a positive pair never come from the same source photo (no original/augmented twins)
    * identities are drawn uniformly, pairs are unique."""
    rng = np.random.default_rng(seed)
    pool = man[man["identity"].isin(identities)]
    if not use_aug:
        pool = pool[~pool["is_aug"]]
    groups = {k: v.index.values for k, v in pool.groupby("identity")}
    src = man["source_id"].values
    pos_ids = [k for k, v in groups.items() if len(v) >= 2]
    all_ids = [k for k, v in groups.items() if len(v) >= 1]
    seen, rows = set(), []
    tries = 0
    while sum(1 for r in rows if r[2] == 1) < n_pos and tries < n_pos * 50 and pos_ids:
        tries += 1
        ident = pos_ids[rng.integers(len(pos_ids))]
        a, b = rng.choice(groups[ident], 2, replace=False)
        if src[a] == src[b]:
            continue
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        rows.append((int(a), int(b), 1, ident, ident))
    tries = 0
    while sum(1 for r in rows if r[2] == 0) < n_neg and tries < n_neg * 50 and len(all_ids) >= 2:
        tries += 1
        i1, i2 = rng.choice(len(all_ids), 2, replace=False)
        a = rng.choice(groups[all_ids[i1]])
        b = rng.choice(groups[all_ids[i2]])
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        rows.append((int(a), int(b), 0, all_ids[i1], all_ids[i2]))
    df = pd.DataFrame(rows, columns=["i1", "i2", "label", "id1", "id2"])
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------ metrics
def confusion_counts(sims, labels, thr):
    pred = sims >= thr
    lab = labels.astype(bool)
    return {"TP": int((pred & lab).sum()), "TN": int((~pred & ~lab).sum()),
            "FP": int((pred & ~lab).sum()), "FN": int((~pred & lab).sum())}


def metrics_from_counts(c):
    TP, TN, FP, FN = c["TP"], c["TN"], c["FP"], c["FN"]
    n = TP + TN + FP + FN
    acc = (TP + TN) / n if n else float("nan")
    prec = TP / (TP + FP) if (TP + FP) else float("nan")
    rec = TP / (TP + FN) if (TP + FN) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and (prec + rec) > 0) else float("nan")
    spec = TN / (TN + FP) if (TN + FP) else float("nan")
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "specificity": spec, "n_pairs": n}


def eval_at_threshold(sims, labels, thr):
    c = confusion_counts(sims, labels, thr)
    m = metrics_from_counts(c)
    m.update(c)
    return m


def best_threshold(sims, labels):
    """Threshold with the highest accuracy (ties -> the one closest to 0.5)."""
    cand = np.unique(np.round(sims, 4))
    accs = np.array([((sims >= t) == labels.astype(bool)).mean() for t in cand])
    best = np.flatnonzero(accs >= accs.max() - 1e-12)
    return float(cand[best[np.argmin(np.abs(cand[best] - 0.5))]])


def roc_stats(sims, labels):
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, thr = roc_curve(labels, sims)
    auc = float(roc_auc_score(labels, sims))
    fnr = 1 - tpr
    k = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[k] + fnr[k]) / 2)
    out = {"auc": auc, "eer": eer, "eer_threshold": float(thr[k])}
    for far in (1e-2, 1e-3):
        ok = np.where(fpr <= far)[0]
        out[f"tar_at_far_{far:g}"] = float(tpr[ok].max()) if len(ok) else 0.0
    return out, (fpr, tpr, thr)


def cluster_bootstrap(sims, labels, clusters, thr, n_boot=2000, seed=0):
    """95% confidence intervals by resampling identities (clusters) instead of pairs.
    clusters = identity of the first image of each pair. This respects that pairs of the same
    person are not independent, so the intervals are wider (more honest) than pair-level ones."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    pred = sims >= thr
    lab = labels.astype(bool)
    C = np.zeros((len(uniq), 4))
    for j, arr in enumerate(((pred & lab), (~pred & ~lab), (pred & ~lab), (~pred & lab))):
        C[:, j] = np.bincount(inv, weights=arr.astype(float), minlength=len(uniq))
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    S = C[idx].sum(1)
    TP, TN, FP, FN = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = (TP + TN) / (TP + TN + FP + FN)
        prec = TP / (TP + FP)
        rec = TP / (TP + FN)
        f1 = 2 * prec * rec / (prec + rec)
    res = {}
    for name, v in (("accuracy", acc), ("precision", prec), ("recall", rec), ("f1", f1)):
        res[name] = (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return res


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - a) / d, (c + a) / d)


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test on paired correct/incorrect decisions of two systems (same pairs)."""
    from scipy.stats import binomtest
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())     # A right, B wrong
    n10 = int((~a & b).sum())     # A wrong, B right
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    return {"A_right_B_wrong": n01, "A_wrong_B_right": n10, "p_value": p}


def paired_ttest(x, y):
    from scipy.stats import ttest_rel
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return {"t": float("nan"), "p_value": float("nan")}
    r = ttest_rel(x, y)
    return {"t": float(r.statistic), "p_value": float(r.pvalue)}


# ------------------------------------------------------------------ one full pair evaluation (one seed)
def evaluate_seed(emb, man, cfg, seed, use_aug, thr=None):
    """Create the dev/test identity split + pairs for one seed and compute every metric.
    Pairs depend only on (manifest, seed), so every recognizer is evaluated on identical pairs."""
    thr = cfg["cosine_threshold"] if thr is None else thr
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(man["identity"].unique()))
    perm = rng.permutation(len(ids))
    n_dev = max(2, int(round(cfg["dev_identity_fraction"] * len(ids))))
    dev_ids, test_ids = list(ids[perm[:n_dev]]), list(ids[perm[n_dev:]])
    pairs = make_pairs(man, test_ids, cfg["n_pos_pairs"], cfg["n_neg_pairs"], seed, use_aug)
    dev_pairs = make_pairs(man, dev_ids, max(50, cfg["n_pos_pairs"] // 5), max(50, cfg["n_neg_pairs"] // 5), seed + 10_000, use_aug)
    sims, ok = pair_similarities(emb, pairs)
    dsims, _ = pair_similarities(emb, dev_pairs)
    y = pairs["label"].values
    res = {"seed": seed, "n_pairs_generated": len(pairs), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
           "n_pairs_with_undetected_face": int((~ok).sum())}
    # (a) detected pairs only: pairs with an undetected face are skipped
    a = eval_at_threshold(sims[ok], y[ok], thr)
    res.update({f"detected_only_{k}": v for k, v in a.items()})
    # (b) end-to-end: an undetected face = "no match"
    b = eval_at_threshold(sims, y, thr)
    res.update({f"end_to_end_{k}": v for k, v in b.items()})
    # (c) threshold chosen on the development identities, applied to the test identities
    dev_thr = best_threshold(dsims, dev_pairs["label"].values)
    c = eval_at_threshold(sims, y, dev_thr)
    res["dev_threshold"] = dev_thr
    res.update({f"devthr_{k}": v for k, v in c.items()})
    r, curve = roc_stats(sims[ok], y[ok])
    res.update(r)
    pairs = pairs.copy()
    pairs["sim"] = sims
    pairs["detected"] = ok
    pairs["seed"] = seed
    return res, pairs, curve


def summarize_seeds(res_list, keys):
    df = pd.DataFrame(res_list)
    rows = []
    for k in keys:
        v = df[k].astype(float).values
        rows.append({"metric": k, "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else float("nan"),
                     "min": v.min(), "max": v.max(), "n_runs": len(v)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 1:N identification (what the attendance system really does)
def identification_eval(emb, man, K, seed, thr):
    """Enrol K random original images per student (mean of the raw embeddings, as the web app does),
    then identify every other original image of that student against the whole gallery.
    The app's rule: best cosine similarity, accepted only if >= thr, otherwise 'Unknown'."""
    rng = np.random.default_rng(seed)
    ident = man["identity"].values
    status = man["status"].values
    is_aug = man["is_aug"].values
    orig_idx = np.flatnonzero(~is_aug)
    by_id = {}
    for i in orig_idx:
        by_id.setdefault(ident[i], []).append(i)
    gallery_ids, gallery, enrolled = [], [], set()
    for name in sorted(by_id):
        idxs = np.array(by_id[name])
        good = idxs[status[idxs] == "ok"]
        if len(good) < K + 1:
            continue
        chosen = rng.choice(good, K, replace=False)
        enrolled.update(int(i) for i in chosen)
        gallery_ids.append(name)
        gallery.append(np.asarray(emb[chosen]).mean(0))
    if not gallery:       # no student has K+1 detected photos
        empty = {"K": K, "seed": seed, "n_students": 0, "n_probes": 0, "n_probes_detected": 0,
                 "rank1_closed_set_accuracy": float("nan")}
        for name in ("correct", "misidentified", "rejected_unknown", "no_face"):
            empty[f"{name}_count"] = 0
            empty[f"{name}_rate_all"] = float("nan")
        for name in ("correct", "misidentified", "rejected_unknown"):
            empty[f"{name}_rate_detected"] = float("nan")
        return empty, pd.DataFrame(columns=["idx", "true", "pred", "best_sim", "outcome", "top1_is_true"])
    gid = np.array(gallery_ids)
    G = l2norm(np.vstack(gallery))
    gset = set(gallery_ids)
    probes = np.array([i for i in orig_idx if i not in enrolled and ident[i] in gset])
    true = ident[probes]
    det = status[probes] == "ok"
    pred = np.array(["NO_FACE"] * len(probes), dtype=object)
    best = np.full(len(probes), np.nan)
    top1_true = np.zeros(len(probes), bool)
    if det.any():
        S = l2norm(emb[probes[det]]) @ G.T
        top = S.argmax(1)
        bs = S[np.arange(len(top)), top]
        pr = np.where(bs >= thr, gid[top], "Unknown").astype(object)
        pred[det] = pr
        best[det] = bs
        top1_true[det] = gid[top] == true[det]
    outcome = np.where(~det, "no_face",
                       np.where(pred == true, "correct", np.where(pred == "Unknown", "rejected_unknown", "misidentified")))
    df = pd.DataFrame({"idx": probes, "true": true, "pred": pred, "best_sim": best,
                       "outcome": outcome, "top1_is_true": top1_true})
    n_all, n_det = len(df), int(det.sum())
    out = {"K": K, "seed": seed, "n_students": len(gallery_ids), "n_probes": n_all, "n_probes_detected": n_det}
    for name in ("correct", "misidentified", "rejected_unknown", "no_face"):
        out[f"{name}_count"] = int((df["outcome"] == name).sum())
        out[f"{name}_rate_all"] = out[f"{name}_count"] / n_all if n_all else float("nan")
    for name in ("correct", "misidentified", "rejected_unknown"):
        out[f"{name}_rate_detected"] = out[f"{name}_count"] / n_det if n_det else float("nan")
    out["rank1_closed_set_accuracy"] = float(top1_true[det].mean()) if n_det else float("nan")
    return out, df


# ------------------------------------------------------------------ plots (300 dpi, font >= 8 pt)
def set_plot_style():
    import matplotlib as mpl
    mpl.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "font.family": "DejaVu Sans"})


def plot_roc(curves, path):
    """curves: {label: (fpr, tpr, auc)}"""
    import matplotlib.pyplot as plt
    set_plot_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig


def plot_score_hist(sims, labels, thr, path, title=""):
    import matplotlib.pyplot as plt
    set_plot_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    bins = np.linspace(-0.2, 1.0, 61)
    ax.hist(sims[labels == 1], bins=bins, alpha=0.65, label="same person")
    ax.hist(sims[labels == 0], bins=bins, alpha=0.65, label="different people")
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"threshold {thr:.2f}")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of pairs")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig


def plot_threshold_sweep(sims, labels, path, thr_marks=(0.3, 0.5)):
    import matplotlib.pyplot as plt
    set_plot_style()
    ts = np.linspace(0.0, 0.9, 91)
    acc, far, frr = [], [], []
    lab = labels.astype(bool)
    for t in ts:
        p = sims >= t
        acc.append((p == lab).mean())
        far.append((p & ~lab).sum() / max(1, (~lab).sum()))
        frr.append((~p & lab).sum() / max(1, lab.sum()))
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot(ts, acc, label="Accuracy")
    ax.plot(ts, far, label="False accept rate")
    ax.plot(ts, frr, label="False reject rate")
    for t in thr_marks:
        ax.axvline(t, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Cosine threshold")
    ax.set_ylabel("Rate")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig, pd.DataFrame({"threshold": ts, "accuracy": acc, "FAR": far, "FRR": frr})


def plot_confusion(c, path, title=""):
    import matplotlib.pyplot as plt
    set_plot_style()
    M = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    fig, ax = plt.subplots(figsize=(3.2, 2.9))
    ax.imshow(M, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred. different", "Pred. same"])
    ax.set_yticklabels(["Actual different", "Actual same"])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig


def failure_grid(crops, pairs_rows, path, title, ncols=4):
    """pairs_rows: DataFrame with i1, i2, sim, label. Shows the two aligned crops side by side.
    No names are printed (privacy)."""
    import matplotlib.pyplot as plt
    set_plot_style()
    n = len(pairs_rows)
    if n == 0:
        return None
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.9 * ncols, 1.1 * nrows + 0.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, r in enumerate(pairs_rows.itertuples(index=False)):
        a = crops[r.i1][..., ::-1]
        b = crops[r.i2][..., ::-1]
        ax = axes[k // ncols][k % ncols]
        ax.imshow(np.concatenate([a, b], axis=1))
        ax.set_title(f"cos = {r.sim:.2f}", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig


def thumbnails_grid(paths, path, title, ncols=4, size=160):
    import matplotlib.pyplot as plt
    set_plot_style()
    n = len(paths)
    if n == 0:
        return None
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.9 * ncols, 1.5 * nrows + 0.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, p in enumerate(paths):
        img = read_image(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        s = size / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        axes[k // ncols][k % ncols].imshow(img[..., ::-1])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig


def crop_grid(crops, idx_list, captions, path, title, ncols=6):
    """Grid of single aligned crops with a caption under each (no names)."""
    import matplotlib.pyplot as plt
    set_plot_style()
    n = len(idx_list)
    if n == 0:
        return None
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.35 * ncols, 1.5 * nrows + 0.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (i, cap) in enumerate(zip(idx_list, captions)):
        ax = axes[k // ncols][k % ncols]
        ax.imshow(np.asarray(crops[i])[..., ::-1])
        ax.set_title(cap, fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig
