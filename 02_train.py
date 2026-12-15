"""Step 2: train a baseline CNN and a MobileNetV2 transfer-learning model."""
import json, os, argparse
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from common import *

p = argparse.ArgumentParser()
p.add_argument("--baseline_epochs", type=int, default=15)
p.add_argument("--head_epochs", type=int, default=8)
p.add_argument("--finetune_epochs", type=int, default=5)
a = p.parse_args()

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

train_ds, class_names = load_split("train", train=True)
val_ds, _ = load_split("val")
n_classes = len(class_names)
json.dump(class_names, open(f"{MODEL_DIR}/class_names.json", "w"))
print("Classes:", n_classes)


def callbacks():
    return [tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=2)]


def plot_history(hist, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["accuracy"], label="train"); ax[0].plot(hist["val_accuracy"], label="val")
    ax[0].set_title(f"{title} - accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["loss"], label="train"); ax[1].plot(hist["val_loss"], label="val")
    ax[1].set_title(f"{title} - loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ---------- Model A: baseline CNN from scratch ----------
def build_baseline():
    inp = layers.Input((*IMG_SIZE, 3))
    x = inp
    for f in (32, 64, 128, 128):
        x = layers.Conv2D(f, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="baseline_cnn")


print("\n=== Training baseline CNN ===")
baseline = build_baseline()
baseline.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
h = baseline.fit(train_ds, validation_data=val_ds, epochs=a.baseline_epochs, callbacks=callbacks())
baseline.save(f"{MODEL_DIR}/baseline_cnn.keras")
plot_history(h.history, "Baseline CNN", f"{OUT_DIR}/baseline_curves.png")


# ---------- Model B: MobileNetV2 transfer learning ----------
base = tf.keras.applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False
x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.3)(x)
out = layers.Dense(n_classes, activation="softmax")(x)
mobilenet = Model(base.input, out, name="mobilenetv2_plant")

print("\n=== Stage 1: train classifier head (base frozen) ===")
mobilenet.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = mobilenet.fit(train_ds, validation_data=val_ds, epochs=a.head_epochs, callbacks=callbacks())

print("\n=== Stage 2: fine-tune last 30 layers ===")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
mobilenet.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = mobilenet.fit(train_ds, validation_data=val_ds, epochs=a.finetune_epochs, callbacks=callbacks())

mobilenet.save(f"{MODEL_DIR}/mobilenetv2.keras")
merged = {k: h1.history[k] + h2.history[k] for k in h1.history}
plot_history(merged, "MobileNetV2", f"{OUT_DIR}/mobilenet_curves.png")
print("\nDone. Models saved in", MODEL_DIR)
