"""
fr_steps.py - the long-running steps, written as functions so the notebooks stay short.
All results are saved to disk (outputs/...), and long steps can be stopped and restarted.
"""
import os, time, json, glob
from pathlib import Path
import numpy as np
import pandas as pd

import fr_core as fc
import fr_eval as fe
import fr_repro as rp

CROP_DIR = "01_crops"
EMB_DIR = "02_embeddings"


# ------------------------------------------------------------------ manifest
def build_manifest(cfg, include_aug=True):
    orig = fe.scan_dataset(cfg["dataset_dir"])
    aug_in_orig = orig[orig["is_aug"]]
    orig = orig[~orig["is_aug"]].copy()
    parts = [orig]
    if include_aug:
        aug = fe.scan_dataset(cfg["augmented_dir"])
        if len(aug):
            parts.append(aug)
        if len(aug_in_orig):
            parts.append(aug_in_orig)
    man = pd.concat(parts, ignore_index=True)
    return man


# ------------------------------------------------------------------ detection + alignment (long step, resumable)
def detect_and_crop(cfg, man, step_dir, log, shard_size=500, detector=None):
    """For every image: detect faces, keep the highest-scoring one,
    align it to 112x112 and store it. Results are written shard by shard so the step can be resumed."""
    shard_dir = Path(step_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    det = detector or fc.build_detector(cfg)
    n = len(man)
    import hashlib
    fp = hashlib.sha256("|".join(man["rel_path"].astype(str)).encode("utf-8")).hexdigest()
    fp_file = shard_dir / "fingerprint.txt"
    if fp_file.exists() and fp_file.read_text() != fp:
        raise RuntimeError("The list of images changed since the last run. Delete the folder "
                           f"{shard_dir} (and outputs/{CROP_DIR}/crops.npy) and run this step again.")
    fp_file.write_text(fp)
    n_shards = (n + shard_size - 1) // shard_size
    t_start = time.time()
    done_imgs = 0
    for s in range(n_shards):
        f_npz = shard_dir / f"shard_{s:04d}.npz"
        f_csv = shard_dir / f"shard_{s:04d}.csv"
        lo, hi = s * shard_size, min(n, (s + 1) * shard_size)
        if f_npz.exists() and f_csv.exists():
            done_imgs += hi - lo
            continue
        crops = np.zeros((hi - lo, 112, 112, 3), np.uint8)
        rows = []
        for k, i in enumerate(range(lo, hi)):
            r = man.iloc[i]
            img = fc.read_image(r["path"])
            row = {"idx": i, "status": "read_error", "n_faces": 0, "det_score": np.nan, "x1": np.nan, "y1": np.nan,
                   "x2": np.nan, "y2": np.nan, "img_h": np.nan, "img_w": np.nan, "det_ms": np.nan}
            for j in range(10):
                row[f"k{j}"] = np.nan
            if img is not None:
                t0 = time.perf_counter()
                dets, kps = det.detect(img)
                row["det_ms"] = (time.perf_counter() - t0) * 1000
                row["img_h"], row["img_w"] = img.shape[:2]
                row["n_faces"] = int(len(dets))
                if len(dets) == 0:
                    row["status"] = "no_face"
                else:
                    row["status"] = "ok"
                    row.update({"det_score": float(dets[0, 4]), "x1": float(dets[0, 0]), "y1": float(dets[0, 1]),
                                "x2": float(dets[0, 2]), "y2": float(dets[0, 3])})
                    for j in range(10):
                        row[f"k{j}"] = float(kps[0].reshape(-1)[j])
                    crops[k] = fc.norm_crop(img, kps[0])
            rows.append(row)
        np.savez_compressed(f_npz, crops=crops)
        pd.DataFrame(rows).to_csv(f_csv, index=False)
        done_imgs += hi - lo
        el = time.time() - t_start
        # speed is measured only on the work done in this session
        log(f"  shard {s + 1}/{n_shards} finished ({done_imgs}/{n} images) - elapsed {rp.format_seconds(el)}")
    # merge
    all_crops = np.zeros((n, 112, 112, 3), np.uint8)
    all_rows = []
    for s in range(n_shards):
        lo, hi = s * shard_size, min(n, (s + 1) * shard_size)
        all_crops[lo:hi] = np.load(shard_dir / f"shard_{s:04d}.npz")["crops"]
        all_rows.append(pd.read_csv(shard_dir / f"shard_{s:04d}.csv"))
    det_df = pd.concat(all_rows, ignore_index=True)
    out = pd.concat([man.reset_index(drop=True), det_df.drop(columns=["idx"])], axis=1)
    out["face_w"] = out["x2"] - out["x1"]
    out["face_h"] = out["y2"] - out["y1"]
    np.save(Path(step_dir) / "crops.npy", all_crops)
    out.to_csv(Path(step_dir) / "manifest.csv", index=False, encoding="utf-8-sig")
    return out, all_crops


# ------------------------------------------------------------------ embeddings
def compute_embeddings(cfg, name, man, crops, step_dir, log):
    """Embed every successfully detected crop with one recognizer and save emb_<name>.npy (+ meta)."""
    rec = fc.build_recognizer(cfg, name)
    ok = np.flatnonzero(man["status"].values == "ok")
    emb = np.full((len(man), 512), np.nan, np.float32)
    t0 = time.time()
    bs = 64
    for a in range(0, len(ok), bs):
        idx = ok[a:a + bs]
        emb[idx] = rec.embed(crops[idx])
        if (a // bs) % 20 == 0:
            log(f"  {name}: {a + len(idx)}/{len(ok)} faces embedded")
    total = time.time() - t0
    # latency for one face at a time (what a live system does)
    sample = crops[ok[:min(100, len(ok))]]
    rec.embed(sample[:3])
    t1 = time.perf_counter()
    for c in sample:
        rec.embed(c[None])
    ms_single = (time.perf_counter() - t1) / max(1, len(sample)) * 1000
    np.save(Path(step_dir) / f"emb_{name}.npy", emb)
    meta = {"recognizer": name, "n_embedded": int(len(ok)), "total_seconds": round(total, 1),
            "latency_ms_per_face_batch1": round(ms_single, 2)}
    if name.startswith("custom"):
        meta.update({"weights_file": cfg["model_weights"], "weights_sha256": rp.sha256_file(cfg["model_weights"]),
                     "parameters": rec.count_params(), "macs_per_face": rec.count_macs(),
                     "file_size_mb": round(os.path.getsize(cfg["model_weights"]) / 1e6, 2),
                     "channel_order": rec.channel_order,
                     "preprocessing": "pixel/255, then (x-0.5)/0.5, HWC->CHW, 112x112 aligned crop"})
    else:
        meta.update({"onnx_file": rec.model_path, "weights_sha256": rp.sha256_file(rec.model_path),
                     "parameters": fc.count_onnx_params(rec.model_path),
                     "file_size_mb": round(os.path.getsize(rec.model_path) / 1e6, 2),
                     "preprocessing": "(pixel-127.5)/127.5, RGB, 112x112 aligned crop (InsightFace convention)"})
    rp.save_json(meta, Path(step_dir) / f"emb_{name}.json")
    log(f"  {name}: done in {rp.format_seconds(total)} | {ms_single:.1f} ms/face (one at a time)")
    return emb, meta


# ------------------------------------------------------------------ loading
def load_artifacts(cfg):
    base = Path(cfg["output_dir"])
    man = pd.read_csv(base / CROP_DIR / "manifest.csv", encoding="utf-8-sig").reset_index(drop=True)
    crops = np.load(base / CROP_DIR / "crops.npy", mmap_mode="r")
    embs, metas = {}, {}
    for f in sorted(glob.glob(str(base / EMB_DIR / "emb_*.npy"))):
        name = Path(f).stem[4:]
        embs[name] = np.load(f)
        mj = Path(f).with_suffix(".json")
        metas[name] = json.load(open(mj, encoding="utf-8")) if mj.exists() else {}
    return man, crops, embs, metas


def crop_quality(crops, batch=1000):
    """Brightness and sharpness (variance of Laplacian) of every aligned crop - used to explain errors."""
    import cv2
    n = len(crops)
    bright = np.zeros(n, np.float32)
    sharp = np.zeros(n, np.float32)
    for i in range(n):
        g = cv2.cvtColor(np.asarray(crops[i]), cv2.COLOR_BGR2GRAY)
        bright[i] = g.mean()
        sharp[i] = cv2.Laplacian(g, cv2.CV_64F).var()
    return bright, sharp
