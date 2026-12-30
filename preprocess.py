import cv2
import numpy as np

SIZE = 224

def crop_body(gray):
    """Remove the scanner table and background, then crop to the patient."""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return cv2.resize(gray, (SIZE, SIZE))
    body = max(cnts, key=cv2.contourArea)
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [body], -1, 255, cv2.FILLED)
    x, y, w, h = cv2.boundingRect(body)
    out = cv2.bitwise_and(gray, mask)[y:y + h, x:x + w]
    return cv2.resize(out, (SIZE, SIZE))

def prepare(gray):
    return crop_body(gray).astype("float32")[..., None]
