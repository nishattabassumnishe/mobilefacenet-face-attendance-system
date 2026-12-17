"""
fr_core.py - face detection, alignment and embedding without the 'insightface' package.

Implements the SCRFD face detector ('det_10g.onnx' and 'det_500m.onnx' of the InsightFace model zoo)
and the 5-point alignment ('norm_crop') with onnxruntime, OpenCV and NumPy, following the reference
implementation of the toolkit.

Pipeline: image (BGR) -> detector -> boxes and 5 landmarks -> similarity-transform alignment to the
standard 112x112 ArcFace template -> recognizer -> 512-D embedding -> cosine matching.
"""
import os, time
import numpy as np
import cv2

# ------------------------------------------------------------------ alignment
# Standard 5-point ArcFace template for a 112x112 face (left eye, right eye, nose, left/right mouth corner)
ARCFACE_DST = np.array([[38.2946, 51.6963],
                        [73.5318, 51.5014],
                        [56.0252, 71.7366],
                        [41.5493, 92.3655],
                        [70.7299, 92.2041]], dtype=np.float32)


def umeyama_similarity(src, dst):
    """Least-squares similarity transform (rotation + uniform scale + translation) mapping
    src -> dst (both N x 2).  Returns the 2 x 3 matrix used by cv2.warpAffine."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num, dim = src.shape
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    A = dst_d.T @ src_d / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    T[:dim, :dim] = U @ np.diag(d) @ Vt
    scale = 1.0 / src_d.var(axis=0).sum() * (S @ d)
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T[:2, :]


def norm_crop(img_bgr, kps, image_size=112):
    """Align a face to the 112x112 ArcFace template using its 5 landmarks."""
    M = umeyama_similarity(np.asarray(kps, dtype=np.float32), ARCFACE_DST)
    return cv2.warpAffine(img_bgr, M, (image_size, image_size), borderValue=0.0)


# ------------------------------------------------------------------ image I/O
def read_image(path):
    """cv2.imread fails on Windows for file names with non-ASCII letters; this does not."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ------------------------------------------------------------------ detector (SCRFD)
def _distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, i % 2] + distance[:, i])
        preds.append(points[:, i % 2 + 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _nms(dets, thresh):
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


def _make_session(path, threads=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads = int(threads)
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


class SCRFDDetector:
    """InsightFace SCRFD detector with 5 facial landmarks ('det_10g.onnx', 'det_500m.onnx')."""

    def __init__(self, model_path, det_size=(640, 640), det_thresh=0.5, nms_thresh=0.4, threads=None):
        self.model_path = str(model_path)
        self.sess = _make_session(model_path, threads)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]
        n = len(self.output_names)
        if n == 9:
            self.fmc, self.strides, self.num_anchors, self.use_kps = 3, [8, 16, 32], 2, True
        elif n == 6:
            self.fmc, self.strides, self.num_anchors, self.use_kps = 3, [8, 16, 32], 2, False
        else:
            raise ValueError(f"Unexpected number of detector outputs: {n}")
        self.det_size = tuple(det_size)          # (width, height)
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.input_mean, self.input_std = 127.5, 128.0
        self._centers = {}

    def _forward(self, det_img):
        input_size = tuple(det_img.shape[0:2][::-1])
        blob = cv2.dnn.blobFromImage(det_img, 1.0 / self.input_std, input_size,
                                     (self.input_mean,) * 3, swapRB=True)
        outs = self.sess.run(self.output_names, {self.input_name: blob})
        H, W = blob.shape[2], blob.shape[3]
        scores_list, bboxes_list, kps_list = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx]
            bbox_preds = outs[idx + self.fmc] * stride
            kps_preds = outs[idx + self.fmc * 2] * stride if self.use_kps else None
            h, w = H // stride, W // stride
            key = (h, w, stride)
            if key in self._centers:
                centers = self._centers[key]
            else:
                centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
                centers = (centers * stride).reshape((-1, 2))
                if self.num_anchors > 1:
                    centers = np.stack([centers] * self.num_anchors, axis=1).reshape((-1, 2))
                if len(self._centers) < 100:
                    self._centers[key] = centers
            pos = np.where(scores >= self.det_thresh)[0]
            bboxes = _distance2bbox(centers, bbox_preds)
            scores_list.append(scores[pos])
            bboxes_list.append(bboxes[pos])
            if self.use_kps:
                kps = _distance2kps(centers, kps_preds).reshape((-1, 5, 2))
                kps_list.append(kps[pos])
        return scores_list, bboxes_list, kps_list

    def detect(self, img_bgr, max_num=0):
        """Return (boxes[N,5] = x1,y1,x2,y2,score sorted by score, kps[N,5,2])."""
        in_w, in_h = self.det_size
        im_ratio = float(img_bgr.shape[0]) / img_bgr.shape[1]
        model_ratio = float(in_h) / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / img_bgr.shape[0]
        resized = cv2.resize(img_bgr, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized
        scores_list, bboxes_list, kps_list = self._forward(det_img)
        scores = np.vstack(scores_list)
        order = scores.ravel().argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kps_list) / det_scale if self.use_kps else None
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)[order, :]
        keep = _nms(pre_det, self.nms_thresh)
        det = pre_det[keep, :]
        if self.use_kps:
            kpss = kpss[order, :, :][keep, :, :]
        if max_num > 0 and det.shape[0] > max_num:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
            center = (img_bgr.shape[0] // 2, img_bgr.shape[1] // 2)
            offsets = np.vstack([(det[:, 0] + det[:, 2]) / 2 - center[1],
                                 (det[:, 1] + det[:, 3]) / 2 - center[0]])
            values = area - np.sum(np.power(offsets, 2.0), 0) * 2.0
            idx = np.argsort(values)[::-1][:max_num]
            det = det[idx, :]
            kpss = kpss[idx, :] if kpss is not None else None
        return det, kpss


# ------------------------------------------------------------------ recognizers
def count_onnx_params(path):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(path))
    return int(sum(int(np.prod(numpy_helper.to_array(t).shape)) for t in m.graph.initializer))


class OnnxArcFace:
    """InsightFace recognition models (e.g. w600k_mbf.onnx = MobileFaceNet, w600k_r50.onnx = ResNet-50,
    both trained with ArcFace loss on WebFace600K).  Input: aligned 112x112 BGR crops."""

    def __init__(self, model_path, threads=None, name=None):
        self.model_path = str(model_path)
        self.name = name or os.path.basename(model_path)
        self.sess = _make_session(model_path, threads)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def embed(self, crops_bgr, batch_size=32):
        crops = np.asarray(crops_bgr)
        out = []
        for i in range(0, len(crops), batch_size):
            batch = list(crops[i:i + batch_size])
            blob = cv2.dnn.blobFromImages(batch, 1.0 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
            try:
                e = self.sess.run([self.output_name], {self.input_name: blob})[0]
                if e.shape[0] != len(batch):
                    raise ValueError("batch output mismatch")
            except Exception:
                e = np.vstack([self.sess.run([self.output_name], {self.input_name: blob[j:j + 1]})[0]
                               for j in range(len(batch))])
            out.append(e.astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 512), np.float32)


class CustomMobileFaceNet:
    """The proposed modified MobileFaceNet (MobileFaceNet.py + trained .pth weights), run on CPU.
    Pre-processing exactly as in the original evaluation notebook:
        x = pixel/255 ; x = (x - 0.5)/0.5 ; HWC -> CHW
    channel_order='bgr' feeds the OpenCV (BGR) crop unchanged, as the original evaluation notebook did;
    channel_order='rgb' swaps to RGB, as a PIL/torchvision training pipeline would."""

    def __init__(self, weights_path, channel_order="bgr", threads=None, name=None):
        import torch
        from MobileFaceNet import MobileFaceNet
        self.torch = torch
        if threads:
            torch.set_num_threads(int(threads))
        self.model = MobileFaceNet()
        try:
            sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(str(weights_path), map_location="cpu")
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.channel_order = channel_order
        self.weights_path = str(weights_path)
        self.name = name or f"custom_{channel_order}"

    def preprocess(self, crops_bgr):
        x = np.asarray(crops_bgr).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        if self.channel_order == "rgb":
            x = x[..., ::-1]
        return np.ascontiguousarray(np.transpose(x, (0, 3, 1, 2)))

    def embed(self, crops_bgr, batch_size=64):
        torch = self.torch
        crops = np.asarray(crops_bgr)
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), batch_size):
                x = torch.from_numpy(self.preprocess(crops[i:i + batch_size]))
                out.append(self.model(x).cpu().numpy().astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 512), np.float32)

    def count_params(self):
        return int(sum(p.numel() for p in self.model.parameters()))

    def count_macs(self):
        """Multiply-accumulates for one 112x112 face (convolution + linear layers only)."""
        torch = self.torch
        total = [0]
        hooks = []

        def conv_hook(m, i, o):
            total[0] += int(o.numel() // o.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1])

        def lin_hook(m, i, o):
            total[0] += int(m.in_features * m.out_features)

        for mod in self.model.modules():
            if isinstance(mod, torch.nn.Conv2d):
                hooks.append(mod.register_forward_hook(conv_hook))
            elif isinstance(mod, torch.nn.Linear):
                hooks.append(mod.register_forward_hook(lin_hook))
        with torch.no_grad():
            self.model(torch.zeros(1, 3, 112, 112))
        for h in hooks:
            h.remove()
        return total[0]


# ------------------------------------------------------------------ full pipeline (used by video + web app)
class FacePipeline:
    """detector -> alignment -> recognizer.  get() mimics insightface's FaceAnalysis.get()
    so that the Streamlit code (res['bbox'], res['embedding']) can use it unchanged."""

    def __init__(self, detector, recognizer):
        self.detector = detector
        self.recognizer = recognizer
        self.timing = {"detect": 0.0, "align": 0.0, "embed": 0.0, "frames": 0, "faces": 0}
        self.last = {"detect": 0.0, "align": 0.0, "embed": 0.0}

    def reset_timing(self):
        self.timing = {"detect": 0.0, "align": 0.0, "embed": 0.0, "frames": 0, "faces": 0}

    def get(self, img_bgr, max_num=0):
        t0 = time.perf_counter()
        det, kpss = self.detector.detect(img_bgr, max_num=max_num)
        t1 = time.perf_counter()
        faces = []
        crops = []
        for i in range(det.shape[0]):
            crops.append(norm_crop(img_bgr, kpss[i]))
        t2 = time.perf_counter()
        embs = self.recognizer.embed(np.stack(crops)) if crops else np.zeros((0, 512), np.float32)
        t3 = time.perf_counter()
        for i in range(det.shape[0]):
            faces.append({"bbox": det[i, :4].astype(np.float32), "det_score": float(det[i, 4]),
                          "kps": kpss[i].astype(np.float32), "embedding": embs[i], "crop": crops[i]})
        self.last = {"detect": t1 - t0, "align": t2 - t1, "embed": t3 - t2}
        self.timing["detect"] += t1 - t0
        self.timing["align"] += t2 - t1
        self.timing["embed"] += t3 - t2
        self.timing["frames"] += 1
        self.timing["faces"] += len(faces)
        return faces


# ------------------------------------------------------------------ model packs
PACK_URLS = {
    "buffalo_l": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "buffalo_sc": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
}
PACK_FILES = {
    "buffalo_l": ["det_10g.onnx", "w600k_r50.onnx"],
    "buffalo_sc": ["det_500m.onnx", "w600k_mbf.onnx"],
}


def ensure_model_pack(root, pack, log=print):
    """Download + unzip an InsightFace model pack into <root>/models/<pack>/ if it is not there yet."""
    import zipfile, urllib.request
    folder = os.path.join(root, "models", pack)
    need = PACK_FILES[pack]
    if all(os.path.exists(os.path.join(folder, f)) for f in need):
        return folder
    os.makedirs(folder, exist_ok=True)
    zpath = os.path.join(root, f"{pack}.zip")
    log(f"Downloading {pack} from GitHub (one time only)...")
    urllib.request.urlretrieve(PACK_URLS[pack], zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(folder)
    os.remove(zpath)
    return folder


def model_path(root, pack, filename):
    return os.path.join(root, "models", pack, filename)


def build_detector(cfg, which=None, det_size=None):
    which = which or cfg["primary_detector"]
    pack = "buffalo_l" if which == "det_10g" else "buffalo_sc"
    ensure_model_pack(cfg["insightface_root"], pack)
    return SCRFDDetector(model_path(cfg["insightface_root"], pack, which + ".onnx"),
                         det_size=tuple(det_size or cfg["det_size"]), det_thresh=cfg["det_thresh"],
                         threads=cfg["threads"])


def build_recognizer(cfg, name):
    """name in: custom_bgr, custom_rgb, w600k_mbf, w600k_r50"""
    if name.startswith("custom"):
        return CustomMobileFaceNet(cfg["model_weights"], channel_order=name.split("_")[1],
                                   threads=cfg["threads"], name=name)
    pack = "buffalo_sc" if name == "w600k_mbf" else "buffalo_l"
    ensure_model_pack(cfg["insightface_root"], pack)
    return OnnxArcFace(model_path(cfg["insightface_root"], pack, name + ".onnx"),
                       threads=cfg["threads"], name=name)
