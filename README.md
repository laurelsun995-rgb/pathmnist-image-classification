# PathMNIST Histopathology Image Classification: SVM vs MLP vs CNN

Comparing three machine learning algorithms — SVM, a Multilayer Perceptron, and a Convolutional Neural Network — for nine-class colorectal histopathology tissue classification.

## Overview

Colorectal cancer diagnosis relies heavily on histopathological examination of tissue sections, a process that is labour-intensive and prone to inter-observer variability. This project investigates whether automated image classification can support that process, and more broadly compares how algorithms with fundamentally different inductive biases — flat-vector kernel methods, fully-connected networks, and convolutional networks — perform on the same image classification task.

## My Contribution

> This was a 4-member group project (COMP5318 Assignment 2). My individual responsibilities were:
> - Designing, implementing, and tuning the **MLP** classifier — architecture (Dense → BatchNorm → Dropout blocks), 81-combination grid search over units/dropout/learning rate/depth, and final model training
> - Report sections **3.2 (MLP Model Design and Hyperparameter Setup)**, **4.1.2 (MLP Results and Critical Discussion)**, and the personal reflection on the MLP component

## Dataset

A subset of **PathMNIST** (from the MedMNIST benchmark), containing 32,000 training and 8,000 test images (28×28 RGB) across 9 colorectal tissue categories: Adipose, Background, Debris, Lymphocytes, Mucus, Smooth Muscle, Normal Colon Mucosa, Cancer-associated Stroma, and Colorectal Adenocarcinoma Epithelium.

> Raw `.npy` data files are not included in this repository due to size. See `report/report.pdf` (Section 2) for the dataset source and preprocessing pipeline (pixel normalisation, per-channel Z-score standardisation computed on the training set only, stratified validation split).

## Methodology

- **SVM**: RBF kernel, StandardScaler + PCA (95% variance retained) pipeline, hyperparameter search over C and gamma via GridSearchCV with a predefined validation split
- **MLP**: Dense–BatchNorm–Dropout blocks, ReLU activations, Softmax output, Adam optimiser, 81-combination grid search over `units`, `dropout_rate`, `learning_rate`, `num_layers`, with early stopping
- **CNN**: Stacked Conv2D–MaxPool–BatchNorm–Dropout blocks with progressive filter expansion, 16-combination grid search over filters/dropout/learning rate/depth, early stopping

All three models were evaluated on the same train/validation/test split for a fair comparison.

## Results

| Model | Best Hyperparameters | Test Accuracy | Weighted F1 | Macro F1 | Training Time |
|---|---|---|---|---|---|
| SVM | C=10, gamma='scale' | 0.6690 | 0.67 | 0.66 | 38.6s |
| **MLP** | units=128, dropout=0.2, lr=0.0001, layers=3 | 0.6594 | 0.66 | 0.65 | 30.4s |
| CNN | filters=64, dropout=0.2, lr=0.001, blocks=2 | 0.8913 | 0.89 | 0.89 | 393.4s |

CNN substantially outperformed both SVM and MLP, confirming that preserving spatial image structure through convolution is critical for this task — both SVM and MLP rely on flattened pixel vectors, which discard the local texture and morphological information that distinguishes histologically similar tissue types (e.g. Cancer-associated Stroma, Normal Colon Mucosa, Debris all scored lowest across every model).

The MLP component I built reached a validation accuracy of 67.5% during tuning and a final test accuracy of 65.94%, performing close to the SVM baseline but well below CNN — illustrating that added nonlinear capacity from hidden layers alone cannot compensate for the loss of spatial structure inherent to flattening images into 1D vectors.

## Tech Stack

Python · scikit-learn · TensorFlow/Keras · pandas · NumPy · matplotlib

## How to Run

```bash
pip install scikit-learn tensorflow pandas numpy matplotlib
```

The notebook expects `X_train.npy`, `y_train.npy`, `X_test.npy`, `y_test.npy` (PathMNIST subset, provided via the course) in the working directory. Open `notebooks/image_classification_svm_mlp_cnn.ipynb` and run all cells.

## Repository Structure

```
.
├── README.md
├── notebooks/
│   └── image_classification_svm_mlp_cnn.ipynb
└── report/
    └── report.pdf
```
