"""Model loading, preprocessing and explanations for the demo app.

The two trained Keras models were converted once to ONNX (see export_onnx.py), so the app needs neither
TensorFlow nor PyTorch. ONNX Runtime runs them on the GPU through DirectML on Windows (any DirectX 12
GPU: NVIDIA, AMD or Intel, no CUDA install), and on the CPU everywhere else.

Preprocessing matches the notebook (notebooks/PneuNet_Brain_MRI_V2_executed.ipynb):
grayscale -> crop black margins -> resize to 224x224 -> scale to [0, 1] -> repeat to 3 channels.
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError as e:
    raise SystemExit("ONNX Runtime is missing. Install the app's packages with:  pip install -r requirements.txt") from e

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
IMG_SIZE = 224
LABEL_NAMES = {0: "No tumor", 1: "Tumor"}


# ---------------------------------------------------------------- files

def find_file(name, folders):
    """Return the first existing PROJECT_DIR/<folder>/<name>."""
    for folder in folders:
        path = PROJECT_DIR / folder / name
        if path.is_file():
            return path
    return None


MODEL_FOLDERS = [os.environ.get("PNEUNET_MODEL_DIR", "models/V2"), "models/V2", "models"]
OUTPUT_FOLDERS = [os.environ.get("PNEUNET_OUTPUT_DIR", "outputs/V2"), "outputs/V2", "outputs"]


def load_results():
    """Test-set metrics and the decision threshold saved by the notebook (results.json)."""
    path = find_file("results.json", OUTPUT_FOLDERS)
    if path is None:
        return {"threshold": 0.5, "results": {}, "test_size": None, "path": None}
    data = json.loads(path.read_text())
    cfg = data.get("config", {})
    return {
        "threshold": float(cfg.get("THRESHOLD", 0.5)),
        "results": data.get("results", {}),
        "test_size": cfg.get("split_sizes", {}).get("test"),
        "path": path,
    }


# ---------------------------------------------------------------- ONNX Runtime

def _providers():
    """GPU first when this ONNX Runtime build has one, CPU as the fallback.
    PNEUNET_DEVICE=cpu forces the CPU."""
    available = ort.get_available_providers()
    wanted = ["CPUExecutionProvider"]
    if os.environ.get("PNEUNET_DEVICE", "").lower() != "cpu":
        for gpu in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if gpu in available:
                wanted.insert(0, gpu)
                break
    return wanted


def gpu_hint():
    """On Windows the GPU needs the onnxruntime-directml package. If the plain onnxruntime package is
    installed too, the two clash and the GPU provider disappears; say how to fix it."""
    if os.name == "nt" and "DmlExecutionProvider" not in ort.get_available_providers():
        return ("GPU not available: the onnxruntime-directml package is not active. Fix with:\n"
                "  pip uninstall -y onnxruntime onnxruntime-directml\n"
                "  pip install onnxruntime-directml")
    return None


def _session(path):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3                       # errors only
    providers = _providers()
    if "DmlExecutionProvider" in providers:           # required by the DirectML provider
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


def _session_cpu(path):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def device_name(session):
    used = session.get_providers()[0]
    return {"DmlExecutionProvider": "GPU (DirectML)",
            "CUDAExecutionProvider": "GPU (CUDA)"}.get(used, "CPU")


class OnnxModel:
    """One ONNX model. If the GPU provider fails (at start-up or on a run), it switches to the CPU
    and carries on, so the app always works."""

    def __init__(self, path):
        self.path = path
        try:
            self.session = _session(path)
        except Exception as e:
            print(f"GPU start-up failed ({e}); using the CPU.")
            self.session = _session_cpu(path)
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]

    def run(self, x):
        try:
            values = self.session.run(None, {self.input: x})
        except Exception as e:
            if self.session.get_providers()[0] == "CPUExecutionProvider":
                raise
            print(f"GPU run failed ({e}); switching to the CPU.")
            self.session = _session_cpu(self.path)
            values = self.session.run(None, {self.input: x})
        return dict(zip(self.outputs, values))


def to_gray(image):
    """Any uploaded image (gray, RGB or RGBA numpy array) -> uint8 grayscale."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif img.ndim == 3 and img.shape[-1] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif img.ndim == 3:
        img = img[..., 0]
    return img


def crop_brain(gray):
    """Crop the black margins around the brain (threshold, largest contour, bounding box)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 45, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(cv2.erode(mask, None, iterations=2), None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray, False
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 0.2 * gray.shape[1] or h < 0.2 * gray.shape[0]:   # crop failed -> keep full image
        return gray, False
    return gray[y:y + h, x:x + w], True


def preprocess(image):
    """Return (224x224 uint8 image shown to the user, model input array, crop_applied)."""
    gray = to_gray(image)
    cropped, ok = crop_brain(gray)
    small = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(np.repeat(small[None, ..., None].astype(np.float32) / 255.0, 3, axis=-1))  # (1, 224, 224, 3)
    return small, x, ok


# ---------------------------------------------------------------- explanations

class Explainer:
    """PneuNet prediction, Grad-CAM on the last convolution (ASPP fuse) and the learnable-pooling
    attention map (Section 8 of the notebook). All three come out of the ONNX model in one run,
    on the GPU when there is one; export_onnx.py explains how Grad-CAM is stored in the graph."""

    def __init__(self, onnx_path):
        self.model = OnnxModel(onnx_path)

    def __call__(self, x):
        out = self.model.run(x)
        p = float(out["p_tumor"][0, 0])
        cam = out["gradcam"][0]
        cam = cv2.resize(cam / (cam.max() + 1e-8), (IMG_SIZE, IMG_SIZE))
        att = cv2.resize(out["attention"][0], (IMG_SIZE, IMG_SIZE))
        return cam, att, p


class Predictor:
    """Plain prediction (used for the baseline CNN)."""

    def __init__(self, onnx_path):
        self.model = OnnxModel(onnx_path)

    def __call__(self, x):
        return float(self.model.run(x)["p_tumor"][0, 0])


def load_models():
    pn = find_file("pneunet_brain_mri.onnx", MODEL_FOLDERS)
    if pn is None:
        raise SystemExit(
            f"Could not find pneunet_brain_mri.onnx in {PROJECT_DIR / 'models' / 'V2'}. "
            "Create it with: python app/export_onnx.py")
    base = find_file("baseline_cnn_brain_mri.onnx", MODEL_FOLDERS)
    return Explainer(pn), (Predictor(base) if base else None)


def overlay(gray, heat, colormap=cv2.COLORMAP_TURBO, alpha=0.45):
    """Blend a [0, 1] heat map over a grayscale image -> RGB uint8."""
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    color = cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), colormap)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 1 - alpha, color, alpha, 0)


def colorize(heat, colormap=cv2.COLORMAP_VIRIDIS):
    color = cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), colormap)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - start) * 1000
