# PneuNet demo app

A Gradio app for the trained PneuNet model. Upload a brain MRI slice (or click one of the test
scans) and it shows:

- the PneuNet prediction and p(tumor), next to the baseline CNN on the same image,
- both probabilities on a 0 to 1 scale with the 0.50 decision threshold,
- the exact 224 × 224 image the network receives, the Grad-CAM map and the learnable-pooling attention map,
- the test-set metrics from `outputs/V2/results.json` (under "About the model").

## Run it

From the project folder, run the setup once. It installs `app/requirements.txt` into your normal Python,
skipping what you already have (`setup.bat venv` puts it in a private `.venv` folder instead; see the main README):

Double-click **`setup.bat`** in the project folder.

Then double-click **`run_local.bat`** (in this `app` folder), or **`run_share.bat`**
for a public link. By hand:

```bash
python app.py            # local, opens http://127.0.0.1:7860
python app.py --share    # also prints a public https://....gradio.live link
```

The launchers use the Python that the setup used (saved in `.pneunet_python`).

On Windows the setup installs `onnxruntime-directml`, which runs the models on the **GPU** through
DirectML (any DirectX 12 GPU, NVIDIA, AMD or Intel; no CUDA needed). Laptops without such a GPU use the
CPU automatically, with the same results; each model takes well under a second per scan on a CPU. If you already have
another ONNX Runtime package (`onnxruntime` or `onnxruntime-gpu`), the setup keeps it and does not add a
second one, because they clash; the app then runs on the CPU (or on CUDA with `onnxruntime-gpu`).

`python app/check_setup.py` loads both models and classifies two test scans (one tumor, one no tumor), once on the default device and
once on the CPU only, so you can check a laptop in a few seconds.

The console prints `Running on GPU (DirectML)`. If the GPU cannot be used, the app switches to the CPU
by itself.

### Sharing with teammates

`run_share.bat` (or `--share`) prints a link like `https://a1b2c3d4e5.gradio.live`. Anyone with the link can
use the app from their browser, on a laptop or a phone, with nothing to install. The model still runs on
your computer, so:

- keep the window open; the link stops working when you close it or the laptop sleeps,
- Gradio links expire after about a week; run it again for a new link,
- on the first share Gradio downloads a small tunnel program (`frpc`). If Windows Defender or an
  antivirus blocks it, allow it, or use `--host 0.0.0.0` for teammates on the same Wi-Fi (they open
  `http://<your-IP>:7860`).

Other options: `--port 8000`, `--no-browser`. Set `PNEUNET_DEVICE=cpu` to force the CPU.

## How it works

The trained Keras models (`models/V2/*.keras`) were converted once to ONNX (`models/V2/*.onnx`) with
`export_onnx.py`, so the app needs neither TensorFlow nor PyTorch; ONNX Runtime runs them. The
preprocessing is the notebook's (grayscale, crop black margins, resize to 224 × 224, scale to [0, 1],
repeat to 3 channels).

Grad-CAM needs a gradient, which ONNX models do not compute. After the last convolution PneuNet has
only three small layers, so `export_onnx.py` writes that gradient out with the chain rule and stores it in
the ONNX graph; the formula is in its docstring. Checked against the Keras models with
`tf.GradientTape` on 16 scans: probabilities and both maps agree to within 0.000005.

To re-create the ONNX files after retraining: `pip install tensorflow tf2onnx onnx`, then
`python app/export_onnx.py` from the project folder.

## Files

| File | What it does |
|---|---|
| `app.py` | The interface and the options (`--share`, `--port`, `--host`) |
| `requirements.txt` | The packages the app needs |
| `check_setup.py` | Quick check that the models run on this computer (GPU and CPU) |
| `inference.py` | Preprocessing, ONNX Runtime on GPU or CPU, the maps |
| `export_onnx.py` | One-time conversion of the Keras models to ONNX (with Grad-CAM) |
| `style.css` | The look of the page |
| `run_local.bat`, `run_share.bat` | Windows launchers |
| `examples/` | 60 scans from the held-out test set; 4 are shown at a time |
| `kaggle/export_app_examples.py` | Kaggle cell that exported those 60 scans |

### About the example scans

`examples/` holds 60 original scans from the V2 test split (15 glioma, 12 meningioma, 17 pituitary,
16 no tumor, the same mix as the test set), exported with `kaggle/export_app_examples.py`. The page shows
4 at random, and "Show 4 other scans" draws 4 new ones. The file name gives the true label (`tumor` /
`notumor`), which the app shows next to the prediction. Some of them are scans the model gets wrong, which is
expected with 95% test accuracy.

To use other images, put `.jpg` or `.png` files in `examples/` (name them `..._tumor.jpg` or
`..._notumor.jpg` to show the true label) and restart the app.

If the project sits in a folder whose path has non-English letters, OpenCV cannot read the example scans
on Windows; move the project to a path with English letters only.

Not a medical device. For the course project only.
