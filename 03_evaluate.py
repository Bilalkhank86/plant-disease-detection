"""Step 3: evaluate both models on the test set (or on your own real photos).

Usage:
  python 03_evaluate.py                       # PlantVillage test split
  python 03_evaluate.py --data real_photos    # folder laid out like data/split/test
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_recall_fscore_support)
from common import *

p = argparse.ArgumentParser()
p.add_argument("--data", default=None, help="custom folder of class sub-folders (real-world test)")
a = p.parse_args()
os.makedirs(OUT_DIR, exist_ok=True)

if a.data:
    parent = os.path.dirname(os.path.abspath(a.data))
    ds, _ = load_split(os.path.basename(os.path.abspath(a.data)), data_dir=parent)
    tag = "real"
else:
    ds, _ = load_split("test")
    tag = "test"

class_names = json.load(open(f"{MODEL_DIR}/class_names.json"))
y_true = np.concatenate([y.numpy() for _, y in ds])
rows = []

for name, path in [("Baseline CNN", "baseline_cnn.keras"), ("MobileNetV2", "mobilenetv2.keras")]:
    model = tf.keras.models.load_model(f"{MODEL_DIR}/{path}")
    y_pred = np.argmax(model.predict(ds), axis=1)
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    rows.append({"Model": name, "Accuracy": acc, "Precision": pr, "Recall": rc, "F1": f1})

    labels = list(range(len(class_names)))
    print(f"\n===== {name} ({tag}) =====")
    print(classification_report(y_true, y_pred, labels=labels, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels); ax.set_yticks(labels)
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{name} - confusion matrix")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cm_{name.replace(' ', '_').lower()}_{tag}.png", dpi=150)
    plt.close()

df = pd.DataFrame(rows).round(4)
print("\n", df.to_string(index=False))
df.to_csv(f"{OUT_DIR}/comparison_{tag}.csv", index=False)
