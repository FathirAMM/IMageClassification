# 🩻 Chest X-ray Classification (COVID-19 vs Normal)

A small convolutional neural network (CNN) in TensorFlow/Keras that classifies chest
X-ray images as **COVID-19** or **Normal**, using the public
[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

> ⚠️ A learning project, not a medical tool. Never use it to diagnose anyone.

## Two ways to use it

- **Notebook:** `X_ray_image_Classification_CNN.ipynb` is the original exploration
  (Colab/Jupyter): load images, train a CNN for 5 epochs, plot accuracy and loss.
- **Scripts (reproducible):** `train.py`, `predict.py` and `xray_utils.py`.

## Data

3,616 COVID-19 images and 10,192 Normal images, resized to 100×100.
Because about 74% of images are Normal, a model that always says "Normal" already
scores ~74% accuracy, so recall on COVID-19 matters more than accuracy alone.

```bash
pip install -r requirements.txt
# put your kaggle.json in ~/.kaggle/ (never in the notebook)
kaggle datasets download tawsifurrahman/covid19-radiography-database
unzip covid19-radiography-database.zip
```

## Train

```bash
python train.py --data COVID-19_Radiography_Dataset --epochs 15
```

What the script adds over the notebook:

- **Fixed seed** and **stratified** train / validation / test split (70 / 15 / 15)
- **Class weights**, so the smaller COVID-19 class isn't ignored
- Light **augmentation** (small rotations and zoom), **dropout** and **early stopping**
- A **test report** on images never seen during training: accuracy, COVID-19 recall
  and precision, specificity, F1, the confusion counts, and the "always Normal" baseline
- Saves the model to `models/xray_cnn.keras` and the report to `models/test_report.json`

## Predict

```bash
python predict.py some_xray.png
```

## Notebook results (for reference)

5 epochs, 25% hold-out also used for validation: about **93.6% accuracy**. COVID-19
recall wasn't measured there; `train.py` reports it.

## Tests

```bash
python -m unittest discover -s tests -v
```
