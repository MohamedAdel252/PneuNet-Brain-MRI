# PneuNet on Brain Tumor MRI

Deep Learning course project. We took **PneuNet**, a small CNN that was built for spotting pneumonia in chest X-rays, rebuilt it from the paper, and trained it on brain MRI scans to tell tumor from no tumor.

Paper: Saranyaraj D, Shrinaath V, Nayak A, Vishal R. *PneuNet: a lightweight convolutional neural network with multiscale feature fusion for automated pneumonia detection from chest X-rays.* Front. Med. 12:1713587, 2026. [doi:10.3389/fmed.2025.1713587](https://doi.org/10.3389/fmed.2025.1713587)

Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar on Kaggle. It has four classes; we merged glioma, meningioma and pituitary into one "Tumor" class and kept "No tumor" as the other.

## Results

Test set of 728 images:

| Model | Accuracy | ROC-AUC | Macro F1 | Parameters |
|---|---|---|---|---|
| PneuNet in the paper (chest X-ray, 624 images) | 0.91 | 0.94 | 0.90 | ~1.84 M (as stated in the paper) |
| Our PneuNet (brain MRI) | 0.952 | 0.990 | 0.938 | 159,018 |
| Our baseline CNN (brain MRI) | 0.940 | 0.986 | 0.923 | 94,273 |

PneuNet got 0.976 sensitivity for tumors and 0.888 specificity, so most of its mistakes are healthy scans called tumor (22 of 196) rather than missed tumors (13 of 532).

PneuNet scored a bit higher than the baseline, but McNemar's test on the same test images gives p = 0.25. With this test set we can't say the gap is real. The per-class numbers, training curves and the full discussion are in the notebook and in the report.

## Repository layout

```
notebooks/PneuNet_Brain_MRI_V2_executed.ipynb   the whole project, run on Kaggle, with all outputs
outputs/V2/      figures, metrics (results.json, results_table.csv), split files, training logs
models/V2/       trained PneuNet and baseline (.keras), plus .onnx copies for the app
app/             Gradio demo app (see app/README.md)
deliverables/    Report.docx, Presentation.pptx, block diagram
docs/            the PneuNet paper and the course guidelines
setup.bat        installs what the demo app needs (Windows)
requirements.txt packages the notebook uses
```

The dataset isn't in the repo (about 150 MB). On Kaggle the notebook reads it directly, and the demo app doesn't need it at all.

## The notebook

Everything is in one notebook, in six parts:

1. Setup and loading the data, with a quick look at it (EDA)
2. Duplicate check, the 80/10/10 split and preprocessing
3. The PneuNet model, checked layer by layer against Table 1 of the paper
4. The baseline CNN and training both models
5. Test evaluation: confusion matrices, ROC curves, McNemar's test, comparison with the paper
6. Grad-CAM (where the model looks), then saving the models and loading them back to check they give the same predictions

You can read it straight on GitHub. To train again:

1. On Kaggle: *Create* → *New Notebook* → *File* → *Import Notebook*, and pick `notebooks/PneuNet_Brain_MRI_V2_executed.ipynb`.
2. *Add Input* → search for "Brain Tumor MRI Dataset" (Masoud Nickparvar) → *Add*.
3. *Settings* → *Accelerator* → *GPU T4 x2* (P100 works too). No internet needed.
4. *Run All*. Our run took about 40 minutes: 36 for PneuNet, 4 for the baseline.
5. Results land in `/kaggle/working/outputs` and models in `/kaggle/working/models`. Download them into a new folder (`outputs/V3/`, `models/V3/`) so V2 stays as it is.

The seed is fixed at 42, so you get the same split every time. The trained weights can still come out slightly different because of the GPU.

Colab also works (*Runtime* → *T4 GPU* → *Run All*). There the dataset is downloaded with `kagglehub`, which may ask for your Kaggle API key.

If you retrain, rebuild the app's ONNX files afterwards:

```
pip install tf2onnx onnx
python app/export_onnx.py
```

## What we did, briefly

- **Data.** 7,200 JPEGs. We removed 203 images that were already augmented copies of other images, which leaves 5,197 tumor and 1,800 no-tumor images.
- **Split.** Near-duplicate scans (found with a perceptual hash) always go into the same split, so the test set doesn't contain near-copies of training images. Stratified 80/10/10 with seed 42 gave 5,571 / 690 / 728 images.
- **Preprocessing.** Grayscale, crop the black border, resize to 224 × 224, scale to [0, 1], repeat to 3 channels. No augmentation, same as the paper.
- **Training.** Adam (lr 0.001), batch 32, up to 50 epochs with early stopping (patience 7), dropout 0.3, L2 0.001.
- **Baseline.** A plain 3-block CNN trained the same way, so the comparison is fair.

A few details weren't clear in the paper, so we had to choose them ourselves: batch-norm momentum 0.9, dividing the learnable pooling by H·W, how the stem and the three blocks are concatenated, and the border cropping. Each choice is explained in the notebook and the report.

## Demo app

A small Gradio app: upload an MRI slice (or click one of the example scans) and it shows PneuNet's prediction next to the baseline's, along with the Grad-CAM map. It runs on any Windows laptop, on the GPU through DirectML if there is one and on the CPU otherwise.

You need Python 3.11 to 3.14 from [python.org](https://www.python.org/downloads/). Tick *Add python.exe to PATH* when you install it.

1. Double-click `setup.bat`. It installs only the packages you're missing and won't downgrade anything you already have. Run `setup.bat venv` instead if you want everything in a separate `.venv` folder.
2. Double-click `app\run_local.bat`. The app opens in your browser.

`app\run_share.bat` does the same and also gives you a public link you can send to someone. On Mac or Linux: `pip install -r app/requirements.txt`, then `python app/app.py`.

More detail in [app/README.md](app/README.md).

## Versions

V2 is the final run. Our first run (V1) still had the 203 augmented copies in it, and we dropped it. Its numbers were close (PneuNet 0.940 accuracy, on a slightly different test set).

---

The dataset belongs to its authors on Kaggle, and the paper is open access (Frontiers in Medicine). This is a course project, not a medical tool.
