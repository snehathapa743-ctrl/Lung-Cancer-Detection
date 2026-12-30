import cv2
import numpy as np
import tensorflow as tf

def gradcam(model, x):
    """Return the cancer score, the model's input image and its heatmap overlay."""
    grad_model = tf.keras.Model(model.inputs, [model.get_layer("out_relu").output, model.output])
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x[None], training=False)
        score = pred[:, 0]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * w[0], axis=-1)).numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (448, 448))
    base = cv2.resize(x[..., 0].astype(np.uint8), (448, 448))
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_TURBO)
    alpha = 0.65 * cam[..., None]  # tint only where the model looked
    overlay = np.uint8(base * (1 - alpha) + heat * alpha)
    return float(pred[0, 0]), base, overlay
