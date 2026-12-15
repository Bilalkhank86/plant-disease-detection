"""Step 1: pick crops from raw PlantVillage and split 70/15/15.

Usage:
  python 01_prepare_data.py --src data/raw/color --crops Tomato Potato Corn Grape
"""
import argparse, os, random, shutil
from collections import Counter

p = argparse.ArgumentParser()
p.add_argument("--src", required=True, help="folder containing one sub-folder per class")
p.add_argument("--dst", default="data/split")
p.add_argument("--crops", nargs="+", default=["Tomato", "Potato", "Corn", "Grape"])
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

random.seed(a.seed)
if os.path.exists(a.dst):
    shutil.rmtree(a.dst)

classes = [c for c in sorted(os.listdir(a.src))
           if os.path.isdir(os.path.join(a.src, c)) and any(c.startswith(k) for k in a.crops)]
print(f"Selected {len(classes)} classes")

counts = Counter()
for c in classes:
    files = [f for f in os.listdir(os.path.join(a.src, c))
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(files)
    n = len(files)
    cut1, cut2 = int(0.70 * n), int(0.85 * n)
    parts = {"train": files[:cut1], "val": files[cut1:cut2], "test": files[cut2:]}
    for split, fs in parts.items():
        os.makedirs(os.path.join(a.dst, split, c), exist_ok=True)
        for f in fs:
            shutil.copy(os.path.join(a.src, c, f), os.path.join(a.dst, split, c, f))
        counts[split] += len(fs)
    print(f"{c:55s} total={n}")

print("\nImages per split:", dict(counts))
