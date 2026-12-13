# models/

`V2/` holds the final trained models (best validation-loss weights) of the V2 Kaggle run:

- `pneunet_brain_mri.keras`: PneuNet (Keras 3)
- `baseline_cnn_brain_mri.keras`: baseline CNN
- `*.onnx`: the same two models converted by `app/export_onnx.py` for the demo app (PneuNet's ONNX file also outputs Grad-CAM and the attention map)

Loading PneuNet in Keras needs the custom `WeightedSpatialSum` layer, so run the model cell of the notebook (Section 4), which defines it, before `keras.models.load_model(...)`.

A new training run writes to `models/` directly; move its files into a new folder (for example `V3/`).
