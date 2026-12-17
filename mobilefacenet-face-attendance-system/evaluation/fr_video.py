"""
fr_video.py - video evaluation, matching, degradations and benchmarks.
"""
import os, time, math
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

import fr_core as fc
import fr_eval as fe


# ------------------------------------------------------------------ gallery (registration)
def build_gallery(emb, man, K, seed, students=None, status_ok_only=True):
    """Register every student with the mean of K random original-photo embeddings (the web app's rule:
    mean of the raw embeddings). Returns (ids, normalized gallery matrix, mean raw vectors)."""
    rng = np.random.default_rng(seed)
    ident = man["identity"].values
    ok = man["status"].values == "ok"
    orig = ~man["is_aug"].values
    ids, raw = [], []
    names = sorted(set(ident)) if students is None else list(students)
    for name in names:
        idx = np.flatnonzero((ident == name) & ok & orig)
        if len(idx) == 0:
            continue
        k = min(K, len(idx))
        ch = rng.choice(idx, k, replace=False)
        ids.append(name)
        raw.append(np.asarray(emb[ch]).mean(0))
    raw = np.vstack(raw).astype(np.float32)
    return np.array(ids), fe.l2norm(raw), raw


# ------------------------------------------------------------------ video processing
def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = {"path": str(path), "opened": bool(cap.isOpened())}
    if cap.isOpened():
        info.update({"fps": float(cap.get(cv2.CAP_PROP_FPS)), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                     "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
        info["duration_s"] = info["frames"] / info["fps"] if info["fps"] else float("nan")
    cap.release()
    return info


def process_video(pipe, video_path, stride=3, max_frames=None, log=print, annotate_path=None, gallery_norm=None,
                  gallery_ids=None, thr=0.5):
    """Run detector + recognizer on every `stride`-th frame. Per detected face we keep box, detector score and the
    embedding (so every later analysis - thresholds, enrolment size - needs no re-run).
    Per processed frame we keep the time of each stage."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    face_rows, frame_rows, embs = [], [], []
    k = 0
    n_proc = 0
    t_all = time.time()
    while True:
        t_r = time.perf_counter()
        ok, frame = cap.read()
        read_ms = (time.perf_counter() - t_r) * 1000
        if not ok:
            break
        if k % stride == 0:
            faces = pipe.get(frame)
            last = dict(pipe.last)
            t_m = time.perf_counter()
            if gallery_norm is not None:
                for f in faces:
                    s = gallery_norm @ fe.l2norm(f["embedding"])
                    top = int(s.argmax())
                    f["_top"], f["_sim"] = gallery_ids[top], float(s[top])
            match_ms = (time.perf_counter() - t_m) * 1000
            for fi, f in enumerate(faces):
                face_rows.append({"frame": k, "t_sec": k / fps, "face": fi, "n_faces": len(faces),
                                  "x1": float(f["bbox"][0]), "y1": float(f["bbox"][1]), "x2": float(f["bbox"][2]),
                                  "y2": float(f["bbox"][3]), "det_score": f["det_score"]})
                embs.append(f["embedding"])
            frame_rows.append({"frame": k, "t_sec": k / fps, "n_faces": len(faces), "read_ms": read_ms,
                               "detect_ms": last["detect"] * 1000, "align_ms": last["align"] * 1000,
                               "embed_ms": last["embed"] * 1000, "match_ms": match_ms})
            if annotate_path is not None and gallery_norm is not None:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(annotate_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
                for f in faces:
                    x1, y1, x2, y2 = [int(v) for v in f["bbox"]]
                    name = f["_top"] if f["_sim"] >= thr else "Unknown"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0) if name != "Unknown" else (0, 0, 255), 2)
                    cv2.putText(frame, f"{name} {f['_sim']:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2)
                writer.write(frame)
            n_proc += 1
            if max_frames and n_proc >= max_frames:
                break
            if n_proc % 100 == 0:
                el = time.time() - t_all
                log(f"  {n_proc} frames processed (video frame {k}/{total}) - {el:.0f}s elapsed")
        k += 1
    cap.release()
    if writer is not None:
        writer.release()
    faces_df = pd.DataFrame(face_rows)
    E = np.vstack(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
    return faces_df, pd.DataFrame(frame_rows), E, {"fps": fps, "total_frames": total, "processed_frames": n_proc,
                                                   "stride": stride, "wall_seconds": time.time() - t_all}


# ------------------------------------------------------------------ matching + summary
def match_faces(E, gallery_norm, gallery_ids):
    """Best gallery match for each face (independent of any threshold)."""
    if len(E) == 0:
        return np.array([]), np.array([])
    S = fe.l2norm(E) @ gallery_norm.T
    top = S.argmax(1)
    return gallery_ids[top], S[np.arange(len(top)), top]


def summarize_video(faces_df, top, best, subjects, thr, min_frames):
    """Identification summary. `subjects` = the students who really appear in the video.
    A subject counts as identified if the system labelled at least `min_frames` of the detected faces with that student's name.
    False identification = a face labelled with a student who does NOT appear in the video."""
    pred = np.where(best >= thr, top, "Unknown") if len(top) else np.array([])
    s = set(subjects)
    cnt = pd.Series(pred).value_counts() if len(pred) else pd.Series(dtype=int)
    identified = [x for x in subjects if cnt.get(x, 0) >= min_frames]
    false_labels = {k: int(v) for k, v in cnt.items() if k != "Unknown" and k not in s}
    n_faces = len(pred)
    out = {"threshold": thr, "min_frames": min_frames, "n_subjects": len(subjects), "n_identified": len(identified),
           "identification_rate": len(identified) / len(subjects) if subjects else float("nan"),
           "faces_detected": n_faces,
           "faces_labelled_unknown": int((pred == "Unknown").sum()) if n_faces else 0,
           "faces_labelled_correct_student": int(sum(cnt.get(x, 0) for x in subjects)),
           "faces_labelled_wrong_student": int(sum(false_labels.values())),
           "distinct_wrong_students": len(false_labels)}
    if len(subjects):
        from scipy.stats import binomtest
        ci = binomtest(len(identified), len(subjects)).proportion_ci(confidence_level=0.95, method="exact")
        out["identification_rate_ci95"] = (float(ci.low), float(ci.high))
    out["missed_subjects"] = [x for x in subjects if x not in identified]
    return out, cnt


def clopper_pearson(k, n, conf=0.95):
    from scipy.stats import binomtest
    ci = binomtest(k, n).proportion_ci(confidence_level=conf, method="exact")
    return float(ci.low), float(ci.high)


# ------------------------------------------------------------------ degradations (applied to aligned 112x112 crops)
def deg_mask_lower(c, rng=None):
    o = c.copy(); o[60:, :, :] = (170, 170, 170); return o


def deg_sunglasses(c, rng=None):
    o = c.copy(); o[38:60, 10:102, :] = 20; return o


def deg_random_block(c, rng):
    o = c.copy(); s = 61
    y, x = rng.integers(0, 112 - s + 1, 2)
    o[y:y + s, x:x + s, :] = 128
    return o


def _motion_kernel(k, angle):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    return ker / max(ker.sum(), 1e-6)


def deg_motion(k):
    def f(c, rng):
        return cv2.filter2D(c, -1, _motion_kernel(k, float(rng.uniform(0, 180))))
    return f


def deg_lowres(factor):
    def f(c, rng=None):
        s = max(2, 112 // factor)
        return cv2.resize(cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_LINEAR)
    return f


def deg_gain(alpha):
    def f(c, rng=None):
        return np.clip(c.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return f


def deg_noise(sigma):
    def f(c, rng):
        return np.clip(c.astype(np.float32) + rng.normal(0, sigma, c.shape), 0, 255).astype(np.uint8)
    return f


DEGRADATIONS = {
    "none": lambda c, rng=None: c,
    "mask over lower face (occlusion)": deg_mask_lower,
    "sunglasses band (occlusion)": deg_sunglasses,
    "random block, ~30% of face (occlusion)": deg_random_block,
    "motion blur, length 9 px (fast movement)": deg_motion(9),
    "motion blur, length 15 px (fast movement)": deg_motion(15),
    "low resolution x4 (far from camera)": deg_lowres(4),
    "low resolution x8 (very far)": deg_lowres(8),
    "dark (x0.35)": deg_gain(0.35),
    "very bright (x1.8)": deg_gain(1.8),
    "Gaussian noise sigma=20": deg_noise(20),
}


# ------------------------------------------------------------------ matching cost
def app_style_search(frame_df, feature_col, vec, thr=0.5):
    """The matching routine of the web application (recognition.ml_search_algorithm), reproduced for timing."""
    from sklearn.metrics import pairwise
    d = frame_df.copy()
    X = np.asarray(d[feature_col].tolist())
    d["cosine"] = np.array(pairwise.cosine_similarity(X, vec.reshape(1, -1))).flatten()
    f = d.query(f"cosine >= {thr}")
    if len(f) > 0:
        f = f.reset_index(drop=True)
        return f.loc[f["cosine"].argmax()]["name"]
    return "Unknown"


def vectorized_search(G_norm, ids, vec, thr=0.5):
    s = G_norm @ (vec / max(np.linalg.norm(vec), 1e-12))
    t = int(s.argmax())
    return ids[t] if s[t] >= thr else "Unknown"
