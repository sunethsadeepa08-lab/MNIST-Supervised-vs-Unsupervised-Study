# MNIST-Supervised-vs-Unsupervised-Study
Comparative Study of Supervised Classification &amp; Unsupervised Clustering on MNIST with an Interactive Gradio Web App (EE5130)
# Comparative Study of Supervised Classification & Unsupervised Clustering on MNIST

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E.svg)](https://scikit-learn.org/)
[![Gradio](https://img.shields.io/badge/Demo-Gradio%20App-brightgreen.svg)](https://gradio.app/)

An end-to-end machine learning research project investigating the capabilities, trade-offs, and structural representations of **Supervised Classification** and **Unsupervised Clustering** on the MNIST handwritten digit dataset ($28 \times 28$ grayscale images, 70,000 samples), complete with an interactive live web demo.

---

## Key Research Objectives
1. **Supervised Benchmarking:** Compare classical ML models (Logistic Regression, k-NN, Random Forest, RBF-SVM) against deep architectures (MLP, 2D-CNN) across accuracy, macro-F1, and training/inference latency.
2. **Dimensionality Reduction & Leakage-Free Pipeline:** Evaluate the impact of PCA (154 components retaining 95% variance, fitted strictly on training data) vs. raw 784-D pixel vectors.
3. **Unsupervised Representation & Algorithm Analysis:** Compare k-Means, Gaussian Mixture Models (GMM), Agglomerative Hierarchical Clustering (Ward), and DBSCAN across raw pixels (784-D), PCA (50-D), and Deep Autoencoder latent representations (32-D).
4. **Interactive Deployment:** Build a real-time sketchpad web application using **Gradio** for simultaneous CNN digit classification and unsupervised cluster assignment.

---

## Summary of Experimental Results

### Part A: Supervised Classification (Test Set: 10,000 Images)
*Validation Tuning Results:* $k=3$ achieved highest validation accuracy ($97.30\%$) for k-NN; RBF kernel ($C=5.0$) outperformed linear kernel ($97.38\%$ vs. $91.88\%$) for SVM.

| Model | Feature Representation | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Train Time (s) | Infer Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw Pixels (784-D) | 92.44% | 0.9234 | 0.9233 | 0.9232 | 89.22 | 0.074 |
| Logistic Regression | PCA (154-D, 95% Var) | 92.25% | 0.9215 | 0.9214 | 0.9214 | 10.51 | 0.009 |
| k-Nearest Neighbors ($k=3$) | Raw Pixels (784-D) | 96.99% | 0.9703 | 0.9695 | 0.9698 | 0.04 | 24.337 |
| k-Nearest Neighbors ($k=3$) | PCA (154-D, 95% Var) | 97.21% | 0.9724 | 0.9717 | 0.9720 | 0.01 | 5.507 |
| Random Forest (150 trees) | Raw Pixels (784-D) | 96.98% | 0.9697 | 0.9695 | 0.9696 | 46.33 | 0.285 |
| Random Forest (150 trees) | PCA (154-D, 95% Var) | 95.09% | 0.9505 | 0.9504 | 0.9504 | 149.44 | 0.264 |
| SVM (RBF Kernel, $C=5$) | PCA (154-D, 95% Var) | 98.49% | 0.9849 | 0.9848 | 0.9848 | 38.40 | 29.191 |
| Multilayer Perceptron (MLP) | Raw Pixels (784-D) | 98.11% | 0.9809 | 0.9809 | 0.9809 | 26.31 | 1.481 |
| **2D-CNN (2-Conv + BN)** | **2D Image ($28 \times 28 \times 1$)** | **99.14%** | **0.9913** | **0.9913** | **0.9913** | **45.67** | **5.191** |

#### CNN Confusion Matrix & Error Analysis
Only **86 out of 10,000** test images were misclassified by the 2D-CNN, primarily between visually ambiguous handwritten pairs such as `4` $\leftrightarrow$ `9` (16 total errors) and `5` $\rightarrow$ `3` (6 errors).

![CNN Confusion Matrix](cnn_confusion_matrix.png)
![CNN Misclassified Digits](cnn_misclassified_digits.png)

---

### Part B: Unsupervised Clustering ($k=10$, Trained Without Labels)
| Algorithm | Feature Space | Clusters | Noise (%) | Silhouette (↑) | Davies-Bouldin (↓) | ARI (↑) | NMI (↑) | V-Measure (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| k-Means ($k=10$) | Raw Pixels (784-D) | 10 | 0.0% | 0.0585 | 2.8356 | 0.3791 | 0.5017 | 0.5017 |
| k-Means ($k=10$) | PCA (50-D) | 10 | 0.0% | 0.0848 | 2.4796 | 0.3803 | 0.5010 | 0.5010 |
| k-Means ($k=10$) | Autoencoder (32-D) | 10 | 0.0% | **0.1203** | **2.0740** | 0.1962 | 0.3331 | 0.3331 |
| Gaussian Mixture (GMM) | PCA (50-D) | 10 | 0.0% | 0.0574 | 2.7783 | 0.5189 | 0.6672 | 0.6672 |
| **Hierarchical (Ward)** | **PCA (50-D)** | **10** | **0.0%** | **0.0630** | **2.7441** | **0.5752** | **0.6994** | **0.6994** |
| DBSCAN ($\epsilon=5.0$) | PCA (50-D) | 1 | 8.8% | N/A | N/A | 0.0034 | 0.0262 | 0.0262 |

#### Cluster Visualizations & t-SNE Projections
![Cluster Centroids](cluster_centroids.png)
![t-SNE Clusters Comparison](tsne_clusters_comparison.png)

---

## Key Insights & Conclusions
1. **Spatial Inductive Bias Wins in Supervised Learning:** Retaining 2D spatial structure via 2D-CNN achieved **99.14%** accuracy, outperforming flattened pixel models.
2. **PCA Speed vs. Tree Splits:** PCA reduced Logistic Regression training time by **8.5×** and k-NN inference time by **4.4×** (while improving k-NN accuracy to **97.21%**), whereas Random Forest accuracy dropped ($96.98\% \rightarrow 95.09\%$) because axis-aligned splits are less effective on rotated principal components.
3. **Internal vs. External Clustering Metrics:** While unregularized Autoencoder latent space achieved the best geometric compactness (Silhouette = `0.1203`), **Hierarchical Ward Clustering on PCA-50** achieved the strongest alignment with ground-truth digit classes (**NMI = `0.6994`**, **ARI = `0.5752`**), cleanly isolating `0`, `2`, and `6`, splitting upright vs. slanted `1`s, and merging overlapping `4`/`9` shapes.

---

## How to Run Locally
```bash
git clone https://github.com/sunethsadeepa08-lab/MNIST-Supervised-vs-Unsupervised-Study.git
(https://github.com/sunethsadeepa08-lab/MNIST-Supervised-vs-Unsupervised-Study.git)
cd MNIST-Supervised-vs-Unsupervised-Study
pip install -r requirements.txt
python app.py
