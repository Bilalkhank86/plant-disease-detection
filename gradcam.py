"""Grad-CAM: shows which leaf regions drove the prediction."""
import numpy as np
import tensorflow as tf
from PIL import Image
from matplotlib import cm


def make_gradcam(img_batch, model, last_conv="out_relu", pred_index=None):
    """img_batch: preprocessed array of shape (1, 224, 224, 3)."""
    grad_model = tf.keras.Model(model.inputs, [model.get_layer(last_conv).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_batch)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        score = preds[:, pred_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-8)
    return heat.numpy()


def overlay(pil_img, heat, alpha=0.4):
    pil_img = pil_img.convert("RGB").resize((224, 224))
    heat_img = Image.fromarray(np.uint8(255 * heat)).resize((224, 224))
    colored = cm.jet(np.array(heat_img) / 255.0)[..., :3]
    blended = (1 - alpha) * np.array(pil_img) / 255.0 + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))
