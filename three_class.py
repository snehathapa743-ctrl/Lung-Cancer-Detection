import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from common import load, split, build, fit

tf.keras.utils.set_random_seed(42)
x, y, g = load(("PatNO", "PatMA", "PatBE"))
train, test = split(np.arange(len(y)), y, g)
tr, va = split(train, y, g)
model = build("mobilenet", 3)
fit(model, x, y, tr, va)
pred = model.predict(x[test]).argmax(axis=1)
print(confusion_matrix(y[test], pred))
print(classification_report(y[test], pred, labels=[0, 1, 2],
                            target_names=["normal", "malignant", "benign"], zero_division=0))
model.save("model3.keras")
