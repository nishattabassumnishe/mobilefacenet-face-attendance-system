"""
fr_repro.py - configuration, seeds, hashing and logging helpers.

Every notebook calls start_step(...) first. It creates outputs/<step>/ and writes
  config_used.json   settings used in the run
  environment.json   Python, package versions, CPU, RAM and date
  pip_freeze.txt     exact package versions
  run_log.txt        time-stamped messages of the notebook
"""
import os, sys, json, time, platform, hashlib, random, datetime, subprocess
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, cls=_Enc)
    return path


def load_config(path=None):
    """Read config.json (next to this file) and turn relative paths into absolute ones."""
    path = Path(path) if path else ROOT_DIR / "config.json"
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ("dataset_dir", "augmented_dir", "video_path", "video_subjects_csv",
              "model_weights", "insightface_root", "output_dir"):
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else ROOT_DIR / p)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def capture_environment(save_dir=None):
    env = {
        "date_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import psutil
        env["cpu_count_physical"] = psutil.cpu_count(logical=False)
        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        f = psutil.cpu_freq()
        if f:
            env["cpu_max_mhz"] = f.max
    except Exception:
        pass
    pk = {}
    for name in ("numpy", "cv2", "onnxruntime", "torch", "torchvision", "sklearn",
                 "scipy", "pandas", "matplotlib", "skimage", "PIL", "redis"):
        try:
            m = __import__(name)
            pk[name] = getattr(m, "__version__", "unknown")
        except Exception:
            pk[name] = None
    env["packages"] = pk
    try:
        import onnxruntime as ort
        env["onnxruntime_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import torch
        env["torch_cuda_available"] = bool(torch.cuda.is_available())
        env["torch_threads"] = torch.get_num_threads()
    except Exception:
        pass
    if save_dir is not None:
        save_json(env, Path(save_dir) / "environment.json")
        try:
            out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                 text=True, timeout=120).stdout
            (Path(save_dir) / "pip_freeze.txt").write_text(out, encoding="utf-8")
        except Exception:
            pass
    return env


class StepLogger:
    def __init__(self, step_dir):
        self.path = Path(step_dir) / "run_log.txt"

    def __call__(self, msg):
        line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def start_step(name, cfg, extra=None, seed=None):
    """Create outputs/<name>/, save settings + environment, return (step_dir, log)."""
    step_dir = Path(cfg["output_dir"]) / name
    step_dir.mkdir(parents=True, exist_ok=True)
    used = dict(cfg)
    if extra:
        used["step_extra"] = extra
    save_json(used, step_dir / "config_used.json")
    capture_environment(step_dir)
    log = StepLogger(step_dir)
    log(f"=== step '{name}' started ===")
    if seed is not None:
        set_seed(seed)
        log(f"random seed set to {seed}")
    return step_dir, log


def format_seconds(s):
    s = int(s)
    return f"{s // 3600:d}h {(s % 3600) // 60:02d}m {s % 60:02d}s"
