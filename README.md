# Pneumonia Detection Using CNN

A learning project by **Mahbod Farajian** that explores binary classification of 64×64 chest X-ray images using two convolutional neural network architectures:

1. A simple CNN.
2. A deeper CNN inspired by the VGG design.

> **Disclaimer:** This is an educational machine-learning project, not a medical device or diagnostic system. It must not be used to diagnose, screen, or make treatment decisions for people.

## Project contents

```text
Pneumonia-Detection-CNN/
├── data/
│   └── pneumoniamnist_64.npz
├── notebooks/
│   └── Pneumonia_CNN_Project.ipynb
├── results/
│   └── (generated plots and trained models can be saved here)
├── .gitignore
├── CITATION.md
├── README.md
└── requirements.txt
```

## Dataset

The notebook uses the PneumoniaMNIST 64×64 dataset stored in `data/pneumoniamnist_64.npz`.

The notebook expects the following arrays inside the NPZ file:

- `train_images`, `train_labels`
- `val_images`, `val_labels`
- `test_images`, `test_labels`

The notebook reports 4,708 training images, 524 validation images, and 624 test images.

The dataset is included in this project archive for convenience. Review the dataset provider's terms and citation requirements before redistributing the dataset separately.

## Models and workflow

The notebook covers:

- Loading and inspecting the dataset.
- Normalizing grayscale images and preparing labels.
- Calculating class weights for the imbalanced training split.
- Building and training a simple CNN.
- Building and training a VGG-inspired CNN (not the original VGG-16).
- Using early stopping.
- Evaluating both models with accuracy, precision, recall, F1-score, and a confusion matrix.
- Comparing model parameter counts and test accuracy.
- Saving trained models in the Keras format.

No performance scores are claimed in this README. Run the notebook to generate the actual results in your environment.

## Requirements

- Python 3.10 or newer
- Jupyter Notebook
- NumPy
- Matplotlib
- TensorFlow

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open `notebooks/Pneumonia_CNN_Project.ipynb` and run the cells in order.

## Reproducibility notes

The notebook sets NumPy and TensorFlow random seeds to `42`. Results can still vary across hardware, TensorFlow versions, and execution environments.

The notebook saves trained models under `results/`:

- `simple_cnn.keras`
- `vgg_inspired_cnn.keras`

## Author

**Mahbod Farajian**

GitHub: https://github.com/mahbodfarajian

## Scope and limitations

This project is intended for learning and experimentation with CNN-based image classification. Dataset limitations, class imbalance, model generalization, and evaluation methodology should be considered when interpreting results. It is not validated for clinical use.
