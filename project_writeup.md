# Final Project: Neural Networks — Image Classification on CIFAR-10

**Course:** CSC 74020 — Machine Learning  
**Due:** May 25, 2026

---

## 1. Dataset Summary

The CIFAR-10 dataset consists of 60,000 color images divided into 10 mutually exclusive classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. Each image is 32×32 pixels with three RGB color channels, yielding a raw input dimensionality of 3,072 values per sample (3 × 32 × 32).

The dataset is balanced: each of the 10 classes contains exactly 6,000 images. The standard split provides 50,000 training images and 10,000 test images. Because the classes are equally represented, accuracy is a reliable primary metric and class-level imbalance is not a concern.

CIFAR-10 is a widely used benchmark for image classification. Its relatively small spatial resolution (32×32) makes it tractable for experimentation, while the diversity of object categories and the presence of intra-class variation (different breeds of dog, different orientations of vehicles) make it a non-trivial task. A random baseline achieves 10% accuracy; human-level performance is approximately 94%.

---

## 2. Preprocessing

The following preprocessing steps were applied before any model training:

**Mean subtraction (zero-centering).** The per-channel mean was computed across all 50,000 training images and subtracted from both the training and test sets. This centers the input distribution around zero, which improves gradient flow in early training and is standard practice for image networks. The mean was computed only from training data to prevent test-set information leakage.

**Validation split.** 20% of the training set (10,000 images) was reserved as a validation set, leaving 40,000 images for training. The split was performed by taking the last 10,000 examples from the shuffled training set rather than random sampling, ensuring reproducibility. The test set (10,000 images) was held out and used only for the final evaluation of the best-performing model.

**Pixel scaling.** Raw pixel values in [0, 255] were scaled to [0, 1] by dividing by 255 prior to mean subtraction.

**Data format.** For dense networks, each image was flattened to a 1D vector of length 3,072. For convolutional networks, images were kept in their native (3, 32, 32) tensor format, which preserves the spatial structure that convolutions exploit. Because the dense-network forward pass also accepts unflattened input and reshapes internally, both model families were trained from the same data dictionary.

No data augmentation (random crops, flips, color jitter) was applied, keeping the comparison between model families clean and ensuring that any performance difference reflects architecture rather than training-time augmentation choices.

---

## 3. Model Descriptions

Four models were trained and compared: one dense (fully-connected) network and three convolutional networks of increasing capacity.

### Model 1 — Dense Baseline (FullyConnectedNet, 512-256)

**Architecture:** Input (3,072) → Linear → ReLU → Dropout(0.25) → Linear → ReLU → Dropout(0.25) → Linear (10 classes).  
Hidden layer sizes: 512 and 256 units.

**Layer choice rationale.** Fully-connected layers treat each pixel as an independent feature, ignoring spatial relationships. This serves as the baseline showing what is achievable without any inductive bias for images. Two hidden layers provide enough capacity to learn non-linear decision boundaries while remaining fast to train. Dropout (p = 0.25) was added after each ReLU to regularize the larger weight matrices and reduce overfitting.

**Hyperparameters:**
- Optimizer: Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8)
- Initial learning rate: 1e-3, decayed by factor 0.95 per epoch
- Batch size: 200
- Epochs: 20
- Weight initialization scale: 1e-2
- L2 regularization: λ = 1e-4
- Dropout probability: 0.25

---

### Model 2 — Small CNN (ConvNet, 32-64 filters)

**Architecture:**  
Conv(3→32, 3×3, pad=1) → ReLU → MaxPool(2×2)  
→ Conv(32→64, 3×3, pad=1) → ReLU → MaxPool(2×2)  
→ Flatten → Linear(4096→512) → ReLU → Linear(512→10)

**Layer choice rationale.** Convolutional layers apply learned filters to local patches, sharing weights across spatial positions. This parameter efficiency and the exploitation of local spatial structure is the key advantage of CNNs over dense networks for images. The 3×3 kernel is the standard choice: it captures local context with few parameters and can be stacked to achieve larger effective receptive fields. MaxPooling halves the spatial dimension at each stage, progressively compressing the feature maps from 32×32 → 16×16 → 8×8 while increasing the number of channels, so that high-level semantic features occupy fewer spatial locations. 32 and 64 filters give a small, fast model appropriate for a first comparison.

**Hyperparameters:**
- Optimizer: Adam (default betas)
- Initial learning rate: 1e-3, decayed by 0.95 per epoch
- Batch size: 200
- Epochs: 20
- No batch normalization, no dropout

---

### Model 3 — Medium CNN (ConvNet, 32-64-128 filters)

**Architecture:**  
Conv(3→32) → ReLU → MaxPool  
→ Conv(32→64) → ReLU → MaxPool  
→ Conv(64→128) → ReLU → MaxPool  
→ Flatten → Linear(2048→512) → ReLU → Linear(512→256) → ReLU → Linear(256→10)

**Layer choice rationale.** Adding a third convolutional block gives the network a deeper feature hierarchy. Early layers learn low-level features (edges, textures); intermediate layers learn part-level features; later layers learn object-level combinations. Doubling the filter count at each stage (32→64→128) follows the common practice of increasing channel depth as spatial resolution decreases, keeping the total number of activations roughly constant across layers. The two-layer FC head gives more representational capacity for the classification decision. After three pooling operations, the spatial map is 4×4, and 128 × 4 × 4 = 2,048 features are fed to the head.

**Hyperparameters:**
- Same optimizer, learning rate schedule, batch size, and epoch count as Model 2
- No batch normalization, no dropout

---

### Model 4 — Regularized CNN with BatchNorm (ConvNet, 64-128-256 + BN + Dropout)

**Architecture:**  
Conv(3→64) → BatchNorm → ReLU → MaxPool  
→ Conv(64→128) → BatchNorm → ReLU → MaxPool  
→ Conv(128→256) → BatchNorm → ReLU → MaxPool  
→ Flatten → Linear(4096→512) → ReLU → Dropout(0.5) → Linear(512→256) → ReLU → Dropout(0.5) → Linear(256→10)

**Layer choice rationale.** This model extends Model 3 in two ways. First, the filter counts are doubled (64, 128, 256) to increase representational capacity. Second, Batch Normalization is inserted after each convolutional layer. BatchNorm normalizes the activations of each mini-batch to zero mean and unit variance, then applies learned scale and shift parameters. This stabilizes training (reduces internal covariate shift), allows higher learning rates, and acts as a mild regularizer by introducing noise through mini-batch statistics. Third, Dropout (p = 0.5) is applied after each FC-ReLU in the head to prevent co-adaptation of neurons and reduce overfitting, which is particularly important in larger models.

**Hyperparameters:**
- Same optimizer and learning rate schedule as Models 2 and 3
- Dropout probability: 0.5 (FC layers only)
- BatchNorm in every convolutional block
- Epochs: 20

---

## 4. Results

### 4.1 Implementation Verification

Before training the project models, several correctness checks were run to verify the modular implementation.

**Two-layer network sanity check.** A two-layer fully-connected network (hidden size 100) was trained for 10 epochs using Adam. It reached **50.62% validation accuracy**, confirming that the dense network implementation, optimizer, and data pipeline are all working correctly. The training loss decreased smoothly from 2.36 to ~1.30 and the validation accuracy crossed the 50% threshold at epoch 8 (Figure 1). The modest train/val gap (~55% vs ~51%) indicates that regularization is functioning as expected. This also establishes a lower bound: even a minimal dense network achieves ~50%, and the project models should comfortably exceed this.

**Figure 1 — Two-layer dense network: training loss and accuracy curves**

![Two-layer network training curves](fig1_twolayer_training.png)

---

**Multi-layer overfitting tests.** As a further sanity check, three-layer and five-layer networks were trained on a tiny subset of 50 examples to verify that the networks can overfit small data. Figures 2 and 3 show the training loss histories. The gradual but consistent decrease in loss confirms that forward and backward passes are implemented correctly and that gradients are flowing through all layers.

**Figure 2 — Five-layer network: training loss on 50 examples**

![Five-layer overfitting loss](fig2_fivelayer_overfit_loss.png)

**Figure 3 — Three-layer network: training loss on 50 examples**

![Three-layer overfitting loss](fig3_threelayer_overfit_loss.png)

---

**Optimizer comparison.** Figure 4 shows SGD versus SGD+Momentum on a six-layer network trained on 50 examples. SGD+Momentum converges significantly faster, reaching ~98% training accuracy versus ~88% for plain SGD within 10 epochs, while also achieving higher validation accuracy (~17% vs ~14%). This demonstrates the benefit of momentum for deeper networks and motivates the use of Adam — a more sophisticated adaptive optimizer — for the main project models.

**Figure 4 — SGD vs SGD+Momentum: training loss, training accuracy, and validation accuracy**

![SGD vs SGD+Momentum comparison](fig4_sgd_vs_momentum.png)

---

**Three-optimizer comparison.** Figure 5 extends the optimizer comparison to include Adam alongside SGD and SGD+Momentum, trained on the same 50-example subset. Adam converges the fastest on training data (reaching ~88% train accuracy by epoch 3), confirming it is the best choice for the project models. SGD+Momentum achieves the highest validation accuracy (~15%) despite slightly lower training accuracy, which reflects its stronger regularization effect at this scale.

**Figure 5 — SGD vs SGD+Momentum vs Adam: training loss, training accuracy, and validation accuracy**

![Three-optimizer comparison](fig5_optimizer_comparison.png)

---

**Dropout regularization experiment.** Figure 6 shows the effect of dropout on a 100-epoch run with 20,000 training examples. The validation accuracy plot clearly shows that Width=512 with Dropout=0.5 (green) consistently outperforms both no-dropout variants, while the no-dropout models overfit heavily (train accuracy near 100% but val accuracy plateauing at ~47–48%). This experiment directly motivates the use of dropout in the project's dense baseline and regularized CNN.

**Figure 6 — Dropout experiment: training accuracy (top) and validation accuracy (bottom) for three network configurations over 100 epochs**

![Dropout regularization experiment](fig6_dropout_experiment.png)

---

### 4.2 Validation Accuracy During Training — Project Models

All four project models were trained for 20 epochs. Figure 7 shows the validation and training accuracy curves for all models side by side.

**Figure 7 — All four project models: validation accuracy (left) and training accuracy (right) over 20 epochs**

![Project model comparison](fig7_project_comparison.png)

Key observations from Figure 7:
- The dense baseline learned quickly in early epochs but plateaued at ~57% validation accuracy and showed a large train/val gap (~78% train vs ~57% val), indicating overfitting.
- All three CNN models improved steadily throughout training and reached substantially higher validation accuracy, confirming the benefit of convolutional inductive bias for image data.
- The Regularized CNN + BN separated clearly from the other models after epoch 5 and continued improving until epoch 20, showing that BatchNorm and Dropout successfully controlled overfitting in the larger network.

### 4.3 Best Validation Accuracy per Model

| Model | Architecture | Val Accuracy |
|---|---|---|
| Dense Baseline | FC 512-256, Dropout 0.25 | 56.57% |
| Small CNN | Conv 32-64, FC 512 | 72.68% |
| Medium CNN | Conv 32-64-128, FC 512-256 | 75.23% |
| **Reg. CNN + BN** | **Conv 64-128-256 + BN, FC 512-256, Dropout 0.5** | **81.79%** |

### 4.4 Final Test Evaluation (Best Model)

The Regularized CNN + BN achieved the highest validation accuracy (81.79%) and was selected for a single final evaluation on the held-out test set.

**Best model:** Regularized CNN + BN  
**Best validation accuracy:** 81.79%

| Metric | Value |
|---|---|
| Test Accuracy | 80.59% |
| Macro Precision | 80.99% |
| Macro Recall | 80.59% |
| Macro F1 | 80.69% |

The test accuracy (80.59%) is within 1.2 percentage points of the validation accuracy (81.79%), confirming that the model generalizes well and that validation-based model selection did not overfit the held-out set.

---

## 5. Discussion

### Dense vs. CNN

The fundamental difference between the dense baseline and the convolutional models is how they process the input. A dense network flattens the 32×32×3 image into a vector of 3,072 values and learns a weight matrix of size 3,072 × 512, treating every pixel-channel combination as an independent input feature. This means the network has no built-in way of knowing that pixel (10, 15) is spatially adjacent to pixel (10, 16). It must learn spatial relationships entirely from data, which requires many more parameters and more training examples.

A convolutional network applies a small filter (3×3 = 9 weights per channel) across every position in the image. Because the same filter is applied at all spatial locations (weight sharing), it can detect a particular edge or texture anywhere in the image, not just at one fixed position. This translational equivariance is a strong inductive bias that matches the structure of natural images and reduces the number of free parameters dramatically. As a result, CNNs typically achieve substantially higher accuracy on image tasks even with fewer total parameters.

The results confirm this decisively: the best CNN outperformed the dense baseline by 25.22 percentage points (81.79% vs 56.57%), demonstrating that architectural inductive bias — not raw parameter count — is the dominant factor for image recognition.

### Comparison Among CNN Variants

Moving from the Small CNN (72.68%) to the Medium CNN (75.23%) added a third convolutional block and a deeper FC head, yielding a +2.55 percentage point improvement. This gain reflects the deeper feature hierarchy: the third convolutional block compresses the spatial map to 4×4 and learns more abstract, object-level representations that the classifier head can exploit.

The Regularized CNN (81.79%) achieved the best result by combining wider filters (64-128-256) with BatchNorm and Dropout. The +6.56 point gain over the Medium CNN is substantial and shows that regularization was the critical factor, not just added capacity. The training curves (Figure 7) confirm this: the Regularized CNN shows a smaller train/val gap than the unregularized CNNs, meaning BatchNorm and Dropout successfully suppressed overfitting in the larger network. The final test metrics (Accuracy 80.59%, F1 80.69%) are tightly clustered, indicating balanced per-class performance across all 10 CIFAR-10 categories.

### Hyperparameter Choices

Adam was chosen over SGD for all models because it adapts the learning rate per parameter using first- and second-moment estimates, making it less sensitive to the initial learning rate choice and generally converging faster on deep networks. The learning rate decay schedule (×0.95 per epoch) ensures that the optimizer takes smaller steps as training progresses, allowing the model to fine-tune into a better local minimum rather than oscillating around it.

Batch size 200 balances gradient noise (which can help generalization) against training speed. Mini-batch sizes in the range 64–256 are standard and typically perform well for CIFAR-scale experiments.

### Limitations and Potential Improvements

The models were trained for only 20 epochs without data augmentation. Common augmentations for CIFAR-10 (random horizontal flips, random crops with padding) typically improve accuracy by 2–5 percentage points at no additional model cost. Adding a learning rate warmup, cosine annealing, or using a pre-trained backbone (transfer learning) would further improve performance but were outside the scope of this project.

---

## 6. References

1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical Report, University of Toronto. (CIFAR-10 dataset)
2. LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521, 436–444.
3. Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *ICML*.
4. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*, 15, 1929–1958.
5. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly.
