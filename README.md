# Pneumonia Detection on Chest X-Rays: Random Forest vs. CNN

Comparison of a classical machine learning model and a deep learning model
for classifying chest X-ray images as Normal or Pneumonia.
The goal is to assist doctors, not replace them.

## Dataset
Chest X-Ray Images (Pneumonia) by Paul Mooney on Kaggle, about 5,800 images.
The dataset is imbalanced, with more Pneumonia than Normal cases.

## Preprocessing
- Grayscale conversion and resizing to 64x64
- Min-max normalization (pixel values divided by 255)
- Label encoding, shuffling and an 80/20 train-test split

## Models
- **Random Forest:** 100 trees on flattened images (4,096 pixel values).
  Loses the spatial structure of the image.
- **CNN:** 3 convolution + max-pooling layers, dropout 0.5, sigmoid output,
  trained with Adam and binary cross-entropy for 10 epochs.
  Learns spatial features like edges, textures and shapes.

## Results
| Metric (Pneumonia class) | Random Forest | CNN |
|---|---|---|
| Accuracy | 94.54 % | 95.59 % |
| Precision | 95 % | 94 % |
| Recall | 98 % | 99 % |
| F1-Score | 96 % | 97 % |
| Missed pneumonia cases | 18 | 1 |

The CNN is the safer model. It missed only 1 pneumonia case compared to 18
for the Random Forest, because it recognizes the shape of fluid patterns
instead of relying only on pixel brightness.

## Tech Stack
Python, scikit-learn, TensorFlow/Keras, OpenCV, NumPy, Matplotlib, Seaborn

## Team
Majd Ammari, Waseem Saadeh
