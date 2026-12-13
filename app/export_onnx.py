"""Convert the trained Keras models to ONNX for the app. Run once, after training:

    pip install tensorflow tf2onnx onnx      (TensorFlow environment, Linux/Colab/Kaggle is fine)
    python app/export_onnx.py                (from the project folder)

Writes, next to the .keras files in models/V2/:
    pneunet_brain_mri.onnx       outputs p_tumor, gradcam (112x112) and attention (112x112)
    baseline_cnn_brain_mri.onnx  outputs p_tumor

Grad-CAM needs the gradient of p(tumor) with respect to the last convolution's output F.
After F, PneuNet has only three small layers (learnable pooling and the classifier):
    R = relu(F W1 + b1)                    1x1 conv  (lp_conv1)
    A = sigmoid(R v + b2)                  1x1 conv  (lp_attention)
    z = mean_hw(A * F) . w + b3, p = sigmoid(z)    (lp_pool, output)
so the gradient is written out with the chain rule, which ONNX can store as ordinary operations:
    dz/dF = (1/HW) [ A w  +  (F.w) A (1 - A) ((v * [R > 0]) W1^T) ],   dp/dF = p (1 - p) dz/dF
This gives the same map as tf.GradientTape in the notebook (checked: max difference 5e-6).
"""
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import onnx
import tensorflow as tf
import tf2onnx
from keras import layers

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_DIR / "models" / "V2"


@keras.saving.register_keras_serializable(package="pneunet")
class WeightedSpatialSum(layers.Layer):      # same as Section 4 of the notebook
    def __init__(self, mode="mean", **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, inputs):
        features, attention = inputs
        pooled = keras.ops.sum(features * attention, axis=(1, 2))
        if self.mode == "mean":
            hw = keras.ops.cast(keras.ops.shape(features)[1] * keras.ops.shape(features)[2], pooled.dtype)
            pooled = pooled / hw
        return pooled

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


pn = keras.models.load_model(MODEL_DIR / "pneunet_brain_mri.keras", compile=False)
base = keras.models.load_model(MODEL_DIR / "baseline_cnn_brain_mri.keras", compile=False)

# The written-out gradient assumes exactly this head; stop if the model is different
F_out = pn.get_layer("aspp_fuse_relu").output
assert pn.get_layer("lp_conv1").input is F_out
assert pn.get_layer("lp_pool").input[0] is F_out and pn.get_layer("lp_pool").mode == "mean"
assert pn.get_layer("output").input is pn.get_layer("head_drop").output

sub = keras.Model(pn.inputs, [F_out, pn.get_layer("lp_conv1").output,
                              pn.get_layer("lp_attention").output, pn.output])
W1_np = pn.get_layer("lp_conv1").get_weights()[0][0, 0]            # (C, C)
v_np = pn.get_layer("lp_attention").get_weights()[0][0, 0, :, 0]   # (C,)
w_np = pn.get_layer("output").get_weights()[0][:, 0]               # (C,)

spec = (tf.TensorSpec((1, 224, 224, 3), tf.float32, name="image"),)


@tf.function(input_signature=spec)
def pneunet_with_maps(x):
    F, R, A, p = sub(x, training=False)          # F, R: (1, H, W, C)  A: (1, H, W, 1)  p: (1, 1)
    W1, v, w = tf.constant(W1_np), tf.constant(v_np), tf.constant(w_np)   # created inside: stored as constants
    hw = tf.cast(tf.shape(F)[1] * tf.shape(F)[2], tf.float32)
    s = tf.tensordot(F, w, axes=1)[..., None]                                       # F.w  (1, H, W, 1)
    back = tf.tensordot(tf.cast(R > 0, tf.float32) * v, tf.transpose(W1), axes=1)  # (1, H, W, C)
    dz = (A * w + s * A * (1 - A) * back) / hw                                      # dz/dF
    pp = p[:, :, None, None]
    weights = tf.reduce_mean(pp * (1 - pp) * dz, axis=(1, 2))                       # (1, C) channel weights
    cam = tf.nn.relu(tf.reduce_sum(F * weights[:, None, None, :], axis=-1))          # (1, H, W)
    return {"p_tumor": p, "gradcam": cam, "attention": A[..., 0]}


@tf.function(input_signature=spec)
def baseline(x):
    return {"p_tumor": base(x, training=False)}


for fn, name in [(pneunet_with_maps, "pneunet_brain_mri.onnx"), (baseline, "baseline_cnn_brain_mri.onnx")]:
    model_proto, _ = tf2onnx.convert.from_function(fn, input_signature=spec, opset=17)
    onnx.checker.check_model(model_proto)
    assert [i.name for i in model_proto.graph.input] == ["image"], "the model must have one input"
    onnx.save(model_proto, MODEL_DIR / name)
    print("Saved", MODEL_DIR / name)
