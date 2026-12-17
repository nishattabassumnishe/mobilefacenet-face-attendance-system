"""
mfn_variants.py - MobileFaceNet variants, ArcFace/CosFace heads and a resumable training loop for the ablation study.

Used by Kaggle_ablation_training.ipynb (training) and 07_ablation_evaluation.ipynb (evaluation).

All variants share the backbone (conv1, dw_conv, 15 inverted-residual blocks, conv2); only the head differs:
  head="gdc"     original MobileFaceNet head: global depthwise convolution (7x7) + 1x1 convolution to `emb` + BatchNorm
  head="refine"  proposed head: 1x1 conv 512->512 + BN, PReLU, 1x1 conv 512->64, PReLU, flatten (7*7*64 = 3136),
                 Linear 3136->emb, then `norm`
  norm="ln"      LayerNorm(emb)          norm="bn"  BatchNorm1d(emb)
Variant D has the layer names of MobileFaceNet512_model.pth, so that file loads into it (checked by test_equivalence).
"""
import os, time, json, math, shutil, random, platform, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================================== model
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
                         nn.BatchNorm2d(out_planes), nn.ReLU6(inplace=True))


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, padding, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_planes, in_planes, kernel_size=kernel_size, padding=padding, groups=in_planes, bias=bias)
        self.pointwise = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=bias)
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        return self.relu(self.bn2(self.pointwise(x)))


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.append(ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, stride=stride, groups=hidden_dim))
        layers.append(nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(oup))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


class MFNVariant(nn.Module):
    def __init__(self, head="refine", emb=512, norm="ln"):
        super().__init__()
        assert head in ("refine", "gdc") and norm in ("ln", "bn")
        self.head_type, self.emb, self.norm_type = head, emb, norm
        setting = [[2, 64, 5, 2], [4, 128, 1, 2], [2, 128, 6, 1], [4, 128, 1, 2], [2, 128, 2, 1]]
        c_in = 64
        self.conv1 = ConvBNReLU(3, c_in, stride=2)
        self.dw_conv = DepthwiseSeparableConv(c_in, c_in, 3, 1)
        feats = []
        for t, c, n, s in setting:
            for i in range(n):
                feats.append(InvertedResidual(c_in, c, s if i == 0 else 1, expand_ratio=t))
                c_in = c
        self.features = nn.Sequential(*feats)
        self.conv2 = ConvBNReLU(c_in, 512, kernel_size=1)
        if head == "refine":
            self.conv3 = nn.Conv2d(512, 512, kernel_size=1)
            self.bn = nn.BatchNorm2d(512)
            last_norm = nn.LayerNorm(emb) if norm == "ln" else nn.BatchNorm1d(emb)
            self.additional_layers = nn.Sequential(nn.PReLU(), nn.Conv2d(512, 64, kernel_size=1), nn.PReLU(),
                                                   nn.Flatten(), nn.Linear(3136, emb), last_norm)
        else:
            self.gdc = nn.Sequential(nn.Conv2d(512, 512, kernel_size=7, groups=512, bias=False), nn.BatchNorm2d(512))
            self.linear = nn.Conv2d(512, emb, kernel_size=1, bias=False)
            self.final_norm = nn.LayerNorm(emb) if norm == "ln" else nn.BatchNorm1d(emb)

    def forward(self, x):
        x = self.conv2(self.features(self.dw_conv(self.conv1(x))))
        if self.head_type == "refine":
            return self.additional_layers(self.bn(self.conv3(x)))
        x = self.linear(self.gdc(x)).flatten(1)
        return self.final_norm(x)


# name -> architecture + loss. A-D: original head, refinement block only, 512-D only, full head; E: LayerNorm vs. BatchNorm; F: ArcFace vs. CosFace.
VARIANTS = {
    "A_original_gdc_128_bn":   dict(head="gdc",    emb=128, norm="bn", loss="arcface"),   # original MobileFaceNet head, 128-D
    "B_refine_128_bn":         dict(head="refine", emb=128, norm="bn", loss="arcface"),   # + convolutional refinement head only
    "C_gdc_512_bn":            dict(head="gdc",    emb=512, norm="bn", loss="arcface"),   # + 512-D embedding only
    "D_full_refine_512_ln":    dict(head="refine", emb=512, norm="ln", loss="arcface"),   # full proposed head (all three changes)
    "E_refine_512_bn":         dict(head="refine", emb=512, norm="bn", loss="arcface"),   # proposed head with BatchNorm instead of LayerNorm
    "F_full_cosface":          dict(head="refine", emb=512, norm="ln", loss="cosface"),   # proposed head trained with CosFace loss
}


def build_model(variant):
    v = VARIANTS[variant]
    return MFNVariant(v["head"], v["emb"], v["norm"])


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def count_macs(model, size=112):
    macs = [0]
    hooks = []
    def conv_hook(m, i, o):
        macs[0] += o.numel() // o.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def lin_hook(m, i, o):
        macs[0] += m.in_features * m.out_features
    for m in model.modules():
        if isinstance(m, nn.Conv2d): hooks.append(m.register_forward_hook(conv_hook))
        if isinstance(m, nn.Linear): hooks.append(m.register_forward_hook(lin_hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    model.train(was)
    for h in hooks: h.remove()
    return int(macs[0])


def test_equivalence(pth_path, MobileFaceNet_class):
    """Variant D must give the same output as the reference MobileFaceNet class loaded with the trained weights."""
    ref = MobileFaceNet_class()
    sd = torch.load(pth_path, map_location="cpu", weights_only=True)
    ref.load_state_dict(sd, strict=True)
    d = build_model("D_full_refine_512_ln")
    d.load_state_dict(sd, strict=True)
    ref.eval(); d.eval()
    x = torch.randn(4, 3, 112, 112)
    with torch.no_grad():
        diff = (ref(x) - d(x)).abs().max().item()
    return {"max_abs_difference": diff, "params_D": count_params(d), "params_original_class": count_params(ref)}


# =========================================================================================== margin heads
class MarginHead(nn.Module):
    """ArcFace:  s*cos(theta_y + m)   |   CosFace:  s*(cos(theta_y) - m)    (all other classes: s*cos(theta_i))"""
    def __init__(self, emb, n_classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, emb))
        nn.init.normal_(self.weight, std=0.01)

    def forward(self, emb, labels, kind="arcface", s=64.0, m=0.5):
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight.float())).clamp(-1 + 1e-7, 1 - 1e-7)
        onehot = F.one_hot(labels, cos.shape[1]).bool()
        if m <= 0:
            target = cos
        elif kind == "arcface":
            sin = torch.sqrt(1.0 - cos * cos)
            phi = cos * math.cos(m) - sin * math.sin(m)
            th, mm = math.cos(math.pi - m), math.sin(math.pi - m) * m      # keeps cos(theta+m) monotonic (standard ArcFace trick)
            target = torch.where(cos > th, phi, cos - mm)
        else:
            target = cos - m
        logits = torch.where(onehot, target, cos) * s
        return logits, cos


# =========================================================================================== data
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def _is_img(n):
    return n.lower().endswith(IMG_EXT)


def find_class_root(base, log=print, min_classes=100, max_depth=5):
    """Search `base` (not too deep) for the folder whose sub-folders look like identities (many sub-folders that contain images)."""
    best, best_n = None, 0
    for dp, dns, fns in os.walk(base):
        depth = dp[len(str(base)):].count(os.sep)
        if len(dns) >= min_classes:
            n = 0
            for d in dns[:50]:
                try:
                    with os.scandir(os.path.join(dp, d)) as it:
                        if any(e.is_file() and _is_img(e.name) for e in it):
                            n += 1
                except OSError:
                    pass
            if n >= min(50, len(dns)) * 0.9 and len(dns) > best_n:
                best, best_n = dp, len(dns)
            dns[:] = []                                   # do not walk into the identity folders
        elif depth >= max_depth:
            dns[:] = []
    if best is None:
        log("Could not find identity folders. First levels of " + str(base) + ":")
        for dp, dns, fns in os.walk(base):
            depth = dp[len(str(base)):].count(os.sep)
            if depth <= 2:
                log(f"  {dp}  ({len(dns)} folders, {len(fns)} files) e.g. {(dns + fns)[:4]}")
            else:
                dns[:] = []
        raise RuntimeError("No folder with identity sub-folders found under the given path.")
    return best


def list_identities(root):
    ids = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            files = sorted(os.path.join(p, f) for f in os.listdir(p) if _is_img(f))
            if files:
                ids[d] = files
    return ids


def choose_subset(ids, n_train, n_val, min_imgs, max_per_id, seed):
    rng = np.random.default_rng(seed)
    eligible = [k for k, v in ids.items() if len(v) >= min_imgs]
    rng.shuffle(eligible)
    train_ids, val_ids = eligible[:n_train], eligible[n_train:n_train + n_val]
    def pick(keys):
        out = []
        for lab, k in enumerate(keys):
            f = ids[k]
            if len(f) > max_per_id:
                f = [f[i] for i in rng.choice(len(f), max_per_id, replace=False)]
            out += [(p, lab) for p in f]
        return out
    return train_ids, val_ids, pick(train_ids), pick(val_ids)


def _read_rgb112(path):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    if im.shape[0] != 112 or im.shape[1] != 112:
        im = cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)
    return im[:, :, ::-1]                                                  # BGR -> RGB (the order used in training)


def load_images(items, workers=8, log=print):
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    n = len(items)
    arr = np.zeros((n, 112, 112, 3), np.uint8)
    ok = np.ones(n, bool)
    t0 = time.time()
    def job(i):
        im = _read_rgb112(items[i][0])
        if im is None: ok[i] = False
        else: arr[i] = im
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(job, range(n))):
            if k % 20000 == 0 and k:
                log(f"  loaded {k}/{n} images ({time.time() - t0:.0f}s)")
    labels = np.array([l for _, l in items], np.int64)
    if ok.all():
        return arr, labels, 0
    return arr[ok], labels[ok], int((~ok).sum())


def make_val_pairs(labels, n_pos, n_neg, seed):
    rng = np.random.default_rng(seed)
    by = {}
    for i, l in enumerate(labels):
        by.setdefault(int(l), []).append(i)
    multi = [k for k, v in by.items() if len(v) >= 2]
    pairs, y = [], []
    for _ in range(n_pos):
        k = multi[rng.integers(len(multi))]
        a, b = rng.choice(by[k], 2, replace=False)
        pairs.append((a, b)); y.append(1)
    keys = list(by)
    if len(keys) < 2 or not multi:
        raise RuntimeError('The validation set needs at least 2 identities with 2 images each.')
    for _ in range(n_neg):
        k1, k2 = rng.choice(len(keys), 2, replace=False)
        pairs.append((rng.choice(by[keys[k1]]), rng.choice(by[keys[k2]]))); y.append(0)
    return np.array(pairs), np.array(y)


def verification_metrics(emb, pairs, y):
    from sklearn.metrics import roc_curve, roc_auc_score
    e = F.normalize(torch.as_tensor(emb).float(), dim=1).numpy()
    sim = (e[pairs[:, 0]] * e[pairs[:, 1]]).sum(1)
    fpr, tpr, thr = roc_curve(y, sim)
    npos, nneg = y.sum(), (1 - y).sum()
    acc = (tpr * npos + (1 - fpr) * nneg) / (npos + nneg)
    i = int(acc.argmax()); j = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return {"val_acc": float(acc[i]), "val_thr": float(thr[i]), "val_auc": float(roc_auc_score(y, sim)),
            "val_eer": float((fpr[j] + 1 - tpr[j]) / 2),
            "val_acc_at_0.5": float((((sim >= 0.5) == y.astype(bool)).mean()))}


@torch.no_grad()
def embed_images(model, arr, device, bs=512):
    model.eval()
    out = []
    for a in range(0, len(arr), bs):
        x = torch.from_numpy(arr[a:a + bs]).to(device).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            e = model(x.contiguous(memory_format=torch.channels_last))
        out.append(e.float().cpu())
    return torch.cat(out).numpy()


# =========================================================================================== training
DEFAULT_HP = dict(batch_size=256, max_epochs=30, lr=0.1, momentum=0.9, weight_decay=1e-4,
                  warmup_epochs=1, margin_warmup_epochs=2, arc_margin=0.5, cos_margin=0.35, scale=64.0,
                  plateau_factor=0.1, plateau_patience=2, min_lr=1e-4, early_stop_patience=6, min_delta=1e-4,
                  amp=True, flip_augmentation=True)


def _atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def environment_info():
    info = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(), "numpy": np.__version__}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def plot_run(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ep = [h["epoch"] for h in history]
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", ms=2); ax[0].set_ylabel("training loss")
    ax[1].plot(ep, [100 * h["val_acc"] for h in history], marker="o", ms=2, label="accuracy")
    ax[1].plot(ep, [100 * h["val_auc"] for h in history], marker="s", ms=2, label="AUC"); ax[1].set_ylabel("validation (%)"); ax[1].legend()
    ax[2].semilogy(ep, [h["lr"] for h in history], marker="o", ms=2); ax[2].set_ylabel("learning rate")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def train_variant(variant, seed, data, out_root, hp=None, log=print, deadline=None, device=None):
    """Train one variant. Safe to stop and call again: it continues from ckpt_last.pt. Returns 'done' / 'paused' (time budget)."""
    hp = {**DEFAULT_HP, **(hp or {})}
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = VARIANTS[variant]
    run_dir = Path(out_root) / f"{variant}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        log(f"{variant} seed {seed}: already finished")
        return "done"
    Xtr, ytr, Xva, yva, pairs, pair_y, n_classes = (data[k] for k in ("Xtr", "ytr", "Xva", "yva", "pairs", "pair_y", "n_classes"))

    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.benchmark = True
    model = build_model(variant).to(device).to(memory_format=torch.channels_last)
    head = MarginHead(spec["emb"], n_classes).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=hp["lr"], momentum=hp["momentum"], weight_decay=hp["weight_decay"], nesterov=False)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=hp["plateau_factor"],
                                                       patience=hp["plateau_patience"], min_lr=hp["min_lr"])
    use_amp = bool(hp["amp"]) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history, best, bad, start_epoch, wall_prev = [], -1.0, 0, 0, 0.0
    ck = run_dir / "ckpt_last.pt"
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(c["model"]); head.load_state_dict(c["head"]); opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        history, best, bad, start_epoch, wall_prev = c["history"], c["best"], c["bad"], c["epoch"], c.get("wall", 0.0)
        log(f"{variant} seed {seed}: resuming after epoch {start_epoch}")
    else:
        rp_cfg = {"variant": variant, "seed": seed, "architecture": spec, "hyperparameters": hp,
                  "n_train_images": int(len(Xtr)), "n_train_identities": int(n_classes), "n_val_images": int(len(Xva)),
                  "n_val_pairs": int(len(pairs)), "parameters": count_params(model), "macs_per_face": count_macs(build_model(variant)),
                  "environment": environment_info(), "image_order": "RGB, (pixel/255-0.5)/0.5"}
        (run_dir / "config_used.json").write_text(json.dumps(rp_cfg, indent=2), encoding="utf-8")
        log(f"{variant}: {rp_cfg['parameters']:,} parameters, {rp_cfg['macs_per_face']/1e6:.1f} M MACs")

    n = len(Xtr)
    steps_per_epoch = n // hp["batch_size"]
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    t_start = time.time()
    stop_reason = None
    for epoch in range(start_epoch, hp["max_epochs"]):
        if deadline is not None and time.time() > deadline:
            log(f"time budget reached - {variant} paused after epoch {epoch}; run the notebook again to continue")
            return "paused"
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(n, generator=g)
        loss_sum, correct, seen = 0.0, 0, 0
        t_ep = time.time()
        for it in range(steps_per_epoch):
            frac = epoch + it / steps_per_epoch
            if frac < hp["warmup_epochs"]:                       # linear learning-rate warm-up
                for pg in opt.param_groups:
                    pg["lr"] = hp["lr"] * (0.01 + 0.99 * frac / hp["warmup_epochs"])
            m_target = hp["arc_margin"] if spec["loss"] == "arcface" else hp["cos_margin"]
            m_eff = m_target * min(1.0, frac / max(hp["margin_warmup_epochs"], 1e-9)) if hp["margin_warmup_epochs"] > 0 else m_target
            idx = perm[it * hp["batch_size"]:(it + 1) * hp["batch_size"]]
            xb = Xtr_t[idx].to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5)
            yb = ytr_t[idx].to(device, non_blocking=True)
            if hp["flip_augmentation"]:
                flip = torch.rand(xb.shape[0], device=device) < 0.5
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            xb = xb.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                emb = model(xb)
            logits, cos = head(emb, yb, spec["loss"], hp["scale"], m_eff)
            loss = F.cross_entropy(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{variant}: loss became NaN at epoch {epoch + 1}. Lower lr in HP (e.g. 0.05) and delete the run folder.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update()
            loss_sum += float(loss) * len(yb)
            correct += int((cos.argmax(1) == yb).sum())
            seen += len(yb)
        model.eval()
        vm = verification_metrics(embed_images(model, Xva, device), pairs, pair_y)
        rec = {"epoch": epoch + 1, "train_loss": loss_sum / seen, "train_acc": correct / seen, "lr": opt.param_groups[0]["lr"],
               "margin": m_eff, "seconds": time.time() - t_ep, **vm}
        history.append(rec)
        if epoch + 1 == hp["warmup_epochs"]:
            for pg in opt.param_groups:
                pg["lr"] = hp["lr"]
        elif epoch + 1 > hp["warmup_epochs"]:
            sched.step(vm["val_acc"])
        improved = vm["val_acc"] > best + hp["min_delta"]
        if improved:
            best, bad = vm["val_acc"], 0
            _atomic_save({k: v.cpu() for k, v in model.state_dict().items()}, run_dir / "model_best.pth")
        else:
            bad += 1
        log(f"{variant} s{seed} epoch {epoch + 1}/{hp['max_epochs']}: loss {rec['train_loss']:.3f}  train-acc {100 * rec['train_acc']:.1f}%  "
            f"val-acc {100 * vm['val_acc']:.2f}%  val-AUC {100 * vm['val_auc']:.2f}%  lr {rec['lr']:.4f}  ({rec['seconds']:.0f}s)")
        if epoch == 2 and n_classes > 100 and rec["train_acc"] < 0.02:
            log("  WARNING: after 3 epochs the training accuracy is still below 2%. If it does not rise in the next 2-3 epochs, "
                "stop, set HP = dict(lr=0.05), delete this run folder and start again.")
        import pandas as pd
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        _atomic_save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "scaler": scaler.state_dict(), "history": history, "best": best, "bad": bad, "epoch": epoch + 1,
                      "wall": wall_prev + time.time() - t_start}, ck)
        if bad >= hp["early_stop_patience"]:
            stop_reason = f"early stopping: no validation improvement for {hp['early_stop_patience']} epochs"
            break
    if stop_reason is None:
        stop_reason = f"reached the maximum of {hp['max_epochs']} epochs"
    best_ep = max(history, key=lambda h: h["val_acc"])
    _atomic_save({k: v.cpu() for k, v in model.state_dict().items()}, run_dir / "model_last.pth")
    plot_run(history, run_dir / "fig_training_curves.png", f"{variant} (seed {seed})")
    (run_dir / "done.json").write_text(json.dumps({
        "variant": variant, "seed": seed, "stop_reason": stop_reason, "epochs_run": len(history), "best_epoch": best_ep["epoch"],
        "best_val": {k: best_ep[k] for k in ("val_acc", "val_auc", "val_eer", "val_thr", "val_acc_at_0.5")},
        "final_train_loss": history[-1]["train_loss"], "wall_seconds": wall_prev + time.time() - t_start}, indent=2), encoding="utf-8")
    ck.unlink(missing_ok=True)
    del model, head, opt, sched, scaler, Xtr_t, ytr_t
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"{variant} seed {seed} finished: {stop_reason}; best epoch {best_ep['epoch']} (val-acc {100 * best_ep['val_acc']:.2f}%)")
    return "done"
