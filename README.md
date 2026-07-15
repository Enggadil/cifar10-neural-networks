# CIFAR-10 Image Classification: Dense Networks vs. CNNs

**Course:** CSC Data Mining & Machine Learning  
**Author:** Adil Hussain  

---

## Overview

This project compares the performance of fully-connected (dense) neural networks against convolutional neural networks (CNNs) on the CIFAR-10 image classification benchmark. Four model variations are implemented, trained, and evaluated, demonstrating how architectural inductive bias dramatically improves performance on image tasks.

**Best result:** Regularized CNN + BatchNorm achieves **80.59% test accuracy** vs **56.57%** for the dense baseline — a 25 percentage point improvement.

![Model Comparison](fig7_project_comparison.png)

---

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 color images (32×32 RGB) across 10 classes:

> airplane · automobile · bird · cat · deer · dog · frog · horse · ship · truck

| Split | Size |
|---|---|
| Training | 40,000 |
| Validation | 10,000 |
| Test | 10,000 |

---

## Models
This table compares the performance of four different deep learning models on the same image classification task. The main goal is to see how changes in the network architecture affect the validation accuracy, which measures how well the model performs on unseen data.

Model	Architecture	Validation Accuracy	Explanation
Dense Baseline	Fully Connected (FC) layers: 512 → 256, Dropout 0.25	56.57%	This model contains only fully connected layers and does not use convolutional layers. Since it cannot effectively capture spatial features from images, it achieves the lowest accuracy.
Small CNN	Convolutional layers: 32 → 64 filters, FC 512	72.68%	Introducing convolutional layers allows the model to learn image features such as edges, textures, and shapes. This results in a significant improvement of over 16 percentage points compared to the baseline.
Medium CNN	Convolutional layers: 32 → 64 → 128 filters, FC 512 → 256	75.23%	Adding an extra convolutional layer increases the model's capacity to learn more complex and abstract features. This provides a moderate improvement of about 2.5 percentage points over the Small CNN.
Regularized CNN + Batch Normalization	Convolutional layers: 64 → 128 → 256 filters, Batch Normalization, Dropout 0.5	81.79%	This is the best-performing model. Increasing the number of filters improves feature extraction, while Batch Normalization stabilizes and speeds up training. Dropout (0.5) reduces overfitting, allowing the model to generalize better to new data.
Key observations
Dense Baseline (56.57%) performs the worst because fully connected networks are not well suited for image data.
Small CNN (72.68%) demonstrates the effectiveness of convolutional layers for extracting visual features.
Medium CNN (75.23%) shows that deeper networks can learn richer representations, leading to better performance.
Regularized CNN + Batch Normalization (81.79%) achieves the highest accuracy because it combines:
More convolutional filters for richer feature extraction.
Batch Normalization, which stabilizes learning and allows faster convergence.
Dropout (0.5), which helps prevent overfitting by randomly disabling neurons during training.
Overall conclusion

The results show a clear trend: as the CNN architecture becomes deeper and incorporates regularization techniques, the validation accuracy consistently improves. The best model (Regularized CNN + Batch Normalization) achieves 81.79% validation accuracy, which is approximately 25 percentage points higher than the Dense Baseline, demonstrating the importance of convolutional layers, batch normalization, and dropout in building accurate image classification models.



| # | Model | Architecture | Val Accuracy |
|---|---|---|---|
| 1 | Dense Baseline | FC 512-256, Dropout 0.25 | 56.57% |
| 2 | Small CNN | Conv 32-64, FC 512 | 72.68% |
| 3 | Medium CNN | Conv 32-64-128, FC 512-256 | 75.23% |
| 4 | **Reg. CNN + BN** | **Conv 64-128-256, BatchNorm, Dropout 0.5** | **81.79%** |

---

## Final Test Results (Best Model)

| Metric | Value |
|---|---|
| Accuracy | 80.59% |
| Macro Precision | 80.99% |
| Macro Recall | 80.59% |
| Macro F1 | 80.69% |

---

## Training Curves

### All Models — Validation & Training Accuracy
![All models comparison](fig7_project_comparison.png)

### Dense Baseline — Loss & Accuracy
![Two-layer training](fig1_twolayer_training.png)

### Optimizer Comparison (SGD vs Momentum vs Adam)
![Optimizer comparison](fig5_optimizer_comparison.png)

### Dropout Regularization Experiment
![Dropout experiment](fig6_dropout_experiment.png)

### SGD vs SGD+Momentum
![SGD vs Momentum](fig4_sgd_vs_momentum.png)

### Overfitting Tests (Implementation Verification)
![Five-layer overfit](fig2_fivelayer_overfit_loss.png)
![Three-layer overfit](fig3_threelayer_overfit_loss.png)

---

## Project Structure

```
├── fully_connected_networks.py   # Core implementation
│   ├── Linear, ReLU, Dropout     # Modular layer classes
│   ├── TwoLayerNet               # 2-layer dense network
│   ├── FullyConnectedNet         # N-layer dense network
│   ├── SGD, SGD+Momentum, Adam   # Optimizer implementations
│   ├── ConvNet                   # Configurable CNN (nn.Module)
│   ├── train_convnet()           # CNN training loop
│   └── compute_classification_metrics()  # Accuracy, F1, P, R
│
├── a5_utils.py                   # Utilities
│   ├── preprocess_cifar10()      # Data loading & preprocessing
│   ├── Solver                    # Training loop for dense nets
│   └── Visualization helpers
│
├── Project - Fully-connected Networks.ipynb  # Main notebook
│   ├── Parts 1-4: Component implementation & verification
│   └── Part 5: Dense vs CNN comparison (project results)
│
├── project_writeup.md/.html      # Full written report
├── fig1_twolayer_training.png    # Two-layer sanity check curves
├── fig2_fivelayer_overfit_loss.png
├── fig3_threelayer_overfit_loss.png
├── fig4_sgd_vs_momentum.png
├── fig5_optimizer_comparison.png # SGD vs Momentum vs Adam
├── fig6_dropout_experiment.png   # Dropout regularization study
└── fig7_project_comparison.png   # Main Dense vs CNN results
```

---

## Setup & Running

### Run in Google Colab (recommended)
1. Upload `fully_connected_networks.py`, `a5_utils.py`, and the `.ipynb` to a folder in Google Drive (e.g. `MyDrive/Final_Project`)
2. Open the notebook in Colab
3. Set runtime to **T4 GPU**: Runtime → Change runtime type → T4 GPU
4. Update the path in Cell 13:
   ```python
   GOOGLE_DRIVE_PATH_AFTER_MYDRIVE = 'Final_Project'
   ```
5. Run all cells — CIFAR-10 downloads automatically on first run

### Run locally
```bash
pip install torch torchvision matplotlib
jupyter notebook "Project - Fully-connected Networks.ipynb"
```

---

## Key Findings

- **Dense vs CNN:** The best CNN outperformed the dense baseline by **25.22 percentage points**. Dense networks flatten images and lose all spatial structure; CNNs exploit local patterns via weight sharing and translational equivariance.
- **Depth helps:** Adding a third conv block (Medium CNN) improved accuracy by +2.55 points over the Small CNN.
- **Regularization is critical:** BatchNorm + Dropout gave the largest single gain (+6.56 points), showing that controlling overfitting matters more than simply adding capacity.
- **Adam optimizer:** Consistently outperformed SGD and SGD+Momentum in convergence speed across all experiments.

---

## Preprocessing

- Pixel values scaled from [0, 255] to [0, 1]
- Per-channel mean subtracted (computed from training set only)
- No data augmentation applied

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | Adam (β₁=0.9, β₂=0.999) |
| Initial learning rate | 1e-3 |
| LR decay | ×0.95 per epoch |
| Batch size | 200 |
| Epochs | 20 |
| Dense dropout | 0.25 |
| CNN dropout (Reg. model) | 0.5 |

---

## References

1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto.
2. Ioffe, S. & Szegedy, C. (2015). Batch Normalization. *ICML*.
3. Srivastava et al. (2014). Dropout. *JMLR*, 15, 1929–1958.
4. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly.
