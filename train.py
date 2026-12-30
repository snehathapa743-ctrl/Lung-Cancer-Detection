import json
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from preprocess import prepare, SIZE

tf.keras.utils.set_random_seed(42)

def load(name):
    df = pd.read_csv(f"{name}.csv")
    x = np.stack([prepare(cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in df.path])
    return x, df.label.values, df

(xtr, ytr, _), (xva, yva, _), (xte, yte, test) = load("train"), load("val"), load("test")

inp = layers.Input((SIZE, SIZE, 1))
x = layers.RandomRotation(0.03, fill_mode="constant")(inp)
x = layers.RandomZoom(0.1, fill_mode="constant")(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = layers.Concatenate()([x, x, x])
base = tf.keras.applications.MobileNetV2(input_tensor=x, include_top=False, weights="imagenet")
base.trainable = False  # reuse pretrained features
x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.4)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inp, out)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
n = len(ytr)
weights = {c: n / (2 * np.sum(ytr == c)) for c in (0, 1)}
stop = tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
model.fit(xtr, ytr, validation_data=(xva, yva), epochs=40, batch_size=16,
          class_weight=weights, callbacks=[stop])

# pick the decision threshold on validation data, never on test data
fpr, tpr, thr = roc_curve(yva, model.predict(xva).ravel())
threshold = float(min(thr[np.argmax(tpr - fpr)], 0.99))

prob = model.predict(xte).ravel()
pred = (prob >= threshold).astype(int)
print("Threshold:", round(threshold, 3))
print(confusion_matrix(yte, pred))
print(classification_report(yte, pred, target_names=["normal", "cancer"]))

test["prob"] = prob
pts = test.groupby("patient")[["label", "prob"]].mean()
print("Patient-level confusion matrix:")
print(confusion_matrix(pts.label.astype(int), (pts.prob >= threshold).astype(int)))

model.save("model.keras")
with open("config.json", "w") as f:
    json.dump({"threshold": threshold}, f)
