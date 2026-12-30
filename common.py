from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedGroupKFold
from preprocess import prepare, SIZE

CLASSES = {"PatNO": 0, "PatMA": 1, "PatBE": 2}  # normal, malignant, benign

def load(prefixes):
    x, y, g = [], [], []
    for p in sorted(Path("data").rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        pat = next((s for s in p.parts[:-1] if s.startswith(prefixes)), None)
        if pat:
            x.append(prepare(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)))
            y.append(CLASSES[pat[:5]])
            g.append(pat)
    return np.stack(x), np.array(y), np.array(g)

def split(idx, y, g, seed=42):
    """Patient-level 80/20 split of the given image indices."""
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    a, b = next(cv.split(idx, y[idx], g[idx]))
    return idx[a], idx[b]

def build(arch, n=1):
    inp = layers.Input((SIZE, SIZE, 1))
    x = layers.RandomRotation(0.03, fill_mode="constant")(inp)
    x = layers.RandomZoom(0.1, fill_mode="constant")(x)
    if arch == "cnn":
        x = layers.Rescaling(1 / 255)(x)
        for f in (32, 64, 128):
            x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
    else:
        if arch == "mobilenet":
            x = layers.Rescaling(1 / 127.5, offset=-1)(x)
            net = tf.keras.applications.MobileNetV2
        else:  # EfficientNet rescales internally
            net = tf.keras.applications.EfficientNetB0
        x = layers.Concatenate()([x, x, x])
        base = net(input_tensor=x, include_top=False, weights="imagenet")
        base.trainable = False
        x = base.output
    x = layers.Dropout(0.4)(layers.GlobalAveragePooling2D()(x))
    out = layers.Dense(n, activation="sigmoid" if n == 1 else "softmax")(x)
    model = tf.keras.Model(inp, out)
    loss = "binary_crossentropy" if n == 1 else "sparse_categorical_crossentropy"
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    return model

def fit(model, x, y, tr, va):
    counts = np.bincount(y[tr])
    weights = {c: len(tr) / (len(counts) * k) for c, k in enumerate(counts)}
    stop = tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
    model.fit(x[tr], y[tr], validation_data=(x[va], y[va]), epochs=40,
              batch_size=16, class_weight=weights, callbacks=[stop], verbose=2)
