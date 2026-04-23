"""
Modern port of testHandPrediction.py — uses MediaPipe Tasks (HandLandmarker)
instead of OpenPose.



Run:
    python testHandPrediction_mediapipe.py
Press q to quit.
"""

import os

# Force Keras 2 (tf-keras) so the legacy 2019 .h5 model loads cleanly.
# MUST be set before any tensorflow import.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.preprocessing import Normalizer
from tensorflow.keras.models import load_model

MODEL_PATH = "normalized_epochs85_42_data_points_extended_9_outputs10_06_2019_09_43_22.h5"
TASK_PATH = "hand_landmarker.task"
TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
LABELS = [
    "Front Fist", "Back Fist", "Front Peace Sign", "Back Peace Sign",
    "Front Palm", "Back Palm", "Thumbs Up", "Thumbs Down", "Ok Sign",
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_task_file():
    if not os.path.exists(TASK_PATH):
        print(f"Downloading {TASK_PATH} ...")
        urllib.request.urlretrieve(TASK_URL, TASK_PATH)
        print("Done.")


def draw_label(img, text, pos):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)


def draw_hand(img, xs, ys):
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, (int(xs[a]), int(ys[a])), (int(xs[b]), int(ys[b])), (0, 255, 0), 2)
    for x, y in zip(xs, ys):
        cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)


def main():
    ensure_task_file()

    model = load_model(MODEL_PATH, compile=False)
    normalizer = Normalizer()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=TASK_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    window_name = "Hand Classification Window"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            xs = [lm.x * w for lm in landmarks]
            ys = [lm.y * h for lm in landmarks]
            draw_hand(frame, xs, ys)

            xy = np.asarray(xs + ys, dtype=np.float32).reshape(1, -1)
            xy = normalizer.fit_transform(xy)
            probs = model(xy, training=False).numpy().flatten()
            idx = int(np.argmax(probs))
            text = f"{LABELS[idx]} ({probs[idx] * 100:.0f}%)"
            pos = (int(xs[8]), int(ys[8]) + 20)
            draw_label(frame, text, pos)
        else:
            draw_label(frame, "Please put hand in frame", (10, 30))

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
