"""Shared settings and data-loading helpers."""
import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH = 32
DATA_DIR = "data/split"
MODEL_DIR = "models"
OUT_DIR = "outputs"
SEED = 42

preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input  # scales to [-1, 1]

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomContrast(0.15),
    tf.keras.layers.RandomBrightness(0.15),
])


def load_split(name, train=False, data_dir=DATA_DIR):
    """Load train/val/test. Augmentation is applied only when train=True."""
    ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/{name}", image_size=IMG_SIZE, batch_size=BATCH,
        shuffle=train, seed=SEED, label_mode="int")
    class_names = ds.class_names
    if train:
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess_input(x), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE), class_names
