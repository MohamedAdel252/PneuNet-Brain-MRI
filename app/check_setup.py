"""Check that the demo app works on this computer: loads both ONNX models and classifies two test
scans that PneuNet gets right (one tumor, one no tumor), first on the default device (GPU if there is
one) and then on the CPU only. Used by setup.bat; you can also run it yourself:
    python app/check_setup.py
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import inference as inf  # noqa: E402

# Two scans from the held-out test split that both models classify correctly.
CHECK_SCANS = {"005_glioma_tumor_Tr-gl_676.jpg": "Tumor", "006_notumor_Tr-no_627.jpg": "No tumor"}


def read(path):
    data = np.fromfile(str(path), dtype=np.uint8)          # works with non-English folder names too
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if bgr is None else bgr[..., ::-1]


def run(label):
    explain, baseline = inf.load_models()
    ok = True
    for name, truth in CHECK_SCANS.items():
        image = read(APP_DIR / "examples" / name)
        if image is None:
            print(f"  {label}: {name} not found in app/examples, skipped")
            continue
        _, x, _ = inf.preprocess(image)
        _cam, _att, p = explain(x)
        pred = inf.LABEL_NAMES[int(p >= 0.5)]
        ok &= pred == truth
        print(f"  {label}: {inf.device_name(explain.model.session):15s} {name:32s} true {truth:8s} "
              f"PneuNet {pred} (p = {p:.3f})" + (f", baseline p = {baseline(x):.3f}" if baseline else ""))
    return ok


print("Checking the demo app ...")
ok = run("default device")
os.environ["PNEUNET_DEVICE"] = "cpu"
ok &= run("CPU only      ")
if not ok:
    print("App check FAILED: PneuNet gave a wrong answer on a scan it should get right.")
    sys.exit(1)
print("App check passed.")
