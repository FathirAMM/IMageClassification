"""Classify one chest X-ray image with a trained model.

    python predict.py path/to/image.png [--model models/xray_cnn.keras]

For learning only. This is not a medical device and must not be used for diagnosis.
"""

import argparse

import numpy as np

import xray_utils as xu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="models/xray_cnn.keras")
    args = parser.parse_args()

    import cv2
    import tensorflow as tf

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read {args.image}")
    img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (xu.IMAGE_SIZE, xu.IMAGE_SIZE),
                     interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    prob = float(tf.keras.models.load_model(args.model).predict(img[np.newaxis], verbose=0)[0][0])
    label = xu.CLASSES[int(prob >= 0.5)]
    print(f"{label} (COVID-19 probability {prob:.2f})")


if __name__ == "__main__":
    main()
