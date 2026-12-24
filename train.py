"""Train the chest X-ray CNN (COVID-19 vs Normal) reproducibly.

    python train.py --data COVID-19_Radiography_Dataset --epochs 15

Download the data first (Kaggle "COVID-19 Radiography Database"):
    kaggle datasets download tawsifurrahman/covid19-radiography-database && unzip covid19-radiography-database.zip
"""

import argparse
import json
from pathlib import Path

import numpy as np

import xray_utils as xu


def load_folder(folder: Path, label: int):
    import cv2

    images, labels = [], []
    for path in xu.list_images(folder):
        img = cv2.imread(str(path))
        if img is None:  # unreadable file: skip instead of crashing
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (xu.IMAGE_SIZE, xu.IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        images.append(img.astype("float32") / 255.0)
        labels.append(label)
    return images, labels


def build_model():
    import tensorflow as tf
    from tensorflow.keras import layers

    model = tf.keras.Sequential([
        layers.Input((xu.IMAGE_SIZE, xu.IMAGE_SIZE, 3)),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Recall(name="recall")])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="COVID-19_Radiography_Dataset")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    data = Path(args.data)
    covid_x, covid_y = load_folder(data / "COVID" / "images", 1)
    normal_x, normal_y = load_folder(data / "Normal" / "images", 0)
    x = np.asarray(covid_x + normal_x, dtype="float32")
    y = np.asarray(covid_y + normal_y)
    print(f"Loaded {len(covid_y)} COVID-19 and {len(normal_y)} Normal images")

    # train / validation / test, all stratified. The notebook reported accuracy on the
    # same data it watched during training; here the test set is only used once, at the end.
    train_val, test = xu.stratified_split(y, 0.15, args.seed)
    train_idx, val_idx = xu.stratified_split(y[train_val], 0.15, args.seed + 1)
    train_idx, val_idx = train_val[train_idx], train_val[val_idx]

    model = build_model()
    model.fit(
        x[train_idx], y[train_idx],
        validation_data=(x[val_idx], y[val_idx]),
        epochs=args.epochs, batch_size=32,
        class_weight=xu.class_weights(y[train_idx]),
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
    )

    report = xu.binary_report(y[test], model.predict(x[test], verbose=0))
    print(json.dumps(report, indent=2))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    model.save(out / "xray_cnn.keras")
    (out / "test_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved model and report to {out}/")


if __name__ == "__main__":
    main()
