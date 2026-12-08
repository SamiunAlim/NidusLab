# Extraction report

Elements: 380 ({'text': 347, 'table': 15, 'figure': 18})
Text block kinds: {'paragraph': 79, 'term': 195, 'definition': 49, 'key_idea': 5, 'summary': 9, 'worked_example': 10}
Pages with content: 48 of 48

## Tables

### Table 1.2.1 (PDF page 6, section 1.2 Data, Features and Targets)
Caption: A toy housing dataset. Each row is one example; the last column is the target.

| House | Area (m2) | Bedrooms | Age (years) | Distance to centre (km) | Price ($1000) |
|---|---|---|---|---|---|
| 1 | 82 | 2 | 15 | 6.5 | 210 |
| 2 | 120 | 3 | 4 | 9.0 | 345 |
| 3 | 65 | 1 | 32 | 2.1 | 190 |
| 4 | 150 | 4 | 10 | 14.2 | 360 |
| 5 | 98 | 3 | 22 | 4.8 | 268 |

### Table 1.3.1 (PDF page 7, section 1.3 Types of Learning)
Caption: The main learning paradigms at a glance.

| Paradigm | Training signal | Typical goal | Example algorithms |
|---|---|---|---|
| Supervised | Inputs with correct labels | Predict labels for new cases | Linear and logistic regression, trees, SVM, neural networks |
| Unsupervised | Inputs only | Discover hidden structure | k-means, Gaussian mixtures, PCA |
| Reinforcement | Rewards from actions | Maximise long-term reward | Q-learning, policy-gradient methods |
| Self-supervised | Labels derived from the data itself | Learn reusable representations | Masked-word prediction, contrastive learning |

### Table 2.3.1 (PDF page 13, section 2.3 Optimisation)
Caption: Optimisation methods compared.

| Method | Cost per step | Stability | Typical use |
|---|---|---|---|
| Batch gradient descent | whole dataset | very smooth | small, convex problems |
| Stochastic (SGD) | one example | noisy | streaming or very large data |
| Mini-batch SGD | small batch | balanced | standard for neural networks |
| SGD with momentum | small batch | smoother | deep networks, long valleys |
| Adam | small batch | robust default | most deep-learning applications |

### Table 3.5.1 (PDF page 18, section 3.5 Regularisation)
Caption: Ordinary, ridge and lasso regression compared.

|  | Ordinary least squares | Ridge | Lasso |
|---|---|---|---|
| Penalty on weights | none | sum of squares | sum of absolute values |
| Direct formula available | yes | yes | no |
| Sets weights exactly to zero | no | no | yes |
| Handles correlated features | poorly | well | keeps one, drops others |
| Main benefit | simplicity | stability | feature selection |

### Table 4.4.1 (PDF page 22, section 4.4 Generative and Discriminative Approaches)
Caption: Generative versus discriminative classification.

|  | Generative | Discriminative |
|---|---|---|
| What it learns | how each class produces data | where the class boundary lies |
| Examples | Naïve Bayes, discriminant analysis | logistic regression, SVM, neural nets |
| With little data | often better | may overfit |
| With lots of data | limited by its assumptions | usually more accurate |
| Can create new examples | yes | no |
| Missing feature values | handled naturally | need filling in first |

### Table 5.3.1 (PDF page 25, section 5.3 Measuring Classification Performance)
Caption: The binary confusion matrix.

|  | Predicted Positive Negative |
|---|---|
| Positive | True positive (TP) False negative (FN) |
| Negative | False positive (FP) True negative (TN) |

### Table 5.3.2 (PDF page 26, section 5.3 Measuring Classification Performance)
Caption: Classification measures derived from the confusion matrix.

| Measure | Calculation | Question answered |
|---|---|---|
| Accuracy | (TP + TN) / all | What fraction is correct? |
| Precision | TP / (TP + FP) | How reliable are the alarms? |
| Recall | TP / (TP + FN) | How many positives were found? |
| Specificity | TN / (TN + FP) | How many negatives were cleared? |
| F1 score | harmonic mean of precision and recall | Balance of the two |

### Table 5.5.1 (PDF page 28, section 5.5 Diagnosing Problems)
Caption: Reading training and validation errors.

| Training error | Validation error | Diagnosis | Remedies |
|---|---|---|---|
| High | High | Underfitting (high bias) | richer features, more flexible model, less regularisation, longer training |
| Low | High | Overfitting (high variance) | more data, regularisation, simpler model, early stopping, augmentation |
| Low | Low and close | Good fit | confirm once on the test set |

### Table 6.1.1 (PDF page 30, section 6.1 k-Nearest Neighbours)
Caption: Common distance measures and where they are used.

| Distance | Idea | Typical use |
|---|---|---|
| Euclidean | straight-line distance | continuous measurements |
| Manhattan | sum of differences along each axis | grid-like data, robustness to outliers |
| Cosine | difference in direction only | documents, word and image embeddings |
| Hamming | number of positions that differ | binary codes, categorical data |

### Table 6.2.1 (PDF page 31, section 6.2 Naïve Bayes)
Caption: k-nearest neighbours versus Naïve Bayes.

|  | k-NN | Naïve Bayes |
|---|---|---|
| Training effort | none (stores data) | one pass of counting |
| Prediction effort | high (compares with all data) | very low |
| Main assumption | similar inputs, similar outputs | features independent within class |
| Needs feature scaling | yes | no |
| Many features | struggles | handles well |
| Typical strength | flexible boundaries | text classification |

### Table 7.2.1 (PDF page 35, section 7.2 Ensemble Methods)
Caption: Bagging versus boosting.

|  | Bagging / random forest | Gradient boosting |
|---|---|---|
| How learners are trained | independently, in parallel | one after another |
| Typical base learner | deep trees | shallow trees |
| Mainly reduces | variance | bias |
| Risk of overfitting | low | higher; needs early stopping |
| Key settings | number of trees, features per split | number of trees, depth, learning rate |

### Table 7.3.1 (PDF page 36, section 7.3 Support Vector Machines)
Caption: Common kernels.

| Kernel | Effect | Settings to tune |
|---|---|---|
| Linear | straight boundaries in the original space | C only |
| Polynomial | boundaries built from feature interactions | degree, C |
| Radial basis function | smooth, flexible, local boundaries | width (gamma), C |

### Table 8.2.1 (PDF page 40, section 8.2 Activation Functions)
Caption: Activation functions at a glance.

| Name | Output range | Typical role and notes |
|---|---|---|
| Sigmoid | 0 to 1 | output for binary classification; saturates |
| tanh | −1 to 1 | centred on zero; saturates; common in recurrent nets |
| ReLU | 0 upwards | default for hidden layers; fast and simple |
| Leaky ReLU | all values | small slope for negatives avoids “dead” units |
| Softmax | 0 to 1, sums to 1 | output layer for multiclass classification |

### Table 9.3.1 (PDF page 46, section 9.3 Dimensionality Reduction)
Caption: Summary of the unsupervised methods in this chapter.

| Method | Output | How it is fitted | Main choice |
|---|---|---|---|
| k-means | one cluster per example | assign–update rounds | number of clusters |
| Gaussian mixture | membership probabilities | expectation– maximisation | number and shape of components |
| DBSCAN | clusters of any shape, plus noise | density search | neighbourhood size |
| PCA | compact coordinates | eigendecomposition | number of components |
| Autoencoder | learned compact code | back-propagation | size of the bottleneck |

### Table A.1.1 (PDF page 47, section A.1 Algorithm Selection Guide)
Caption: A practical guide to the algorithms in this book.

| Algorithm | Interpretability | Needs scaling | Scales to big data | Best suited for |
|---|---|---|---|---|
| Linear / logistic regression | high | yes | yes | baselines, explanation, many sparse features |
| k-nearest neighbours | medium | yes | slow | small, low-dimensional data |
| Naïve Bayes | medium | no | yes | text classification |
| Decision tree | high | no | yes | readable rules, mixed feature types |
| Random forest | medium | no | yes | robust default for tables |
| Gradient boosting | low | no | yes | highest accuracy on tables |
| Kernel SVM | low | yes | slow | medium-sized, high-dimensional data |
| Neural network | low | yes | yes | images, audio, text, very large data |

## Figures

### Figure 1.5.1 (PDF page 8, section 1.5 The Machine Learning Workflow)
Caption: The iterative machine learning workflow. The test set is used only once, after all tuning is complete.
Text drawn inside the figure: Define Collect & Engineer Train / problem clean data features model / new data / Deploy & Final test Tune hyper- Evaluate on / monitor set check parameters validation set

### Figure 2.2.1 (PDF page 12, section 2.2 Probability and Uncertainty)
Caption: Left: Gaussian curves with different means and spreads. Right: contours of a two-dimensional Gaussian with strongly correlated features.
Text drawn inside the figure: Univariate Gaussian densities Bivariate Gaussian, ρ = 0.7 / 3 / μ=0,σ=1 / 0.5 μ=0,σ=2 2 / μ=2,σ=0.7 / 0.4 1 / 0.3 0 / 0.2 / −1 / 0.1 / −2 / 0.0 / −3 / −6 −4 −2 0 2 4 6 −2 0 2 / x x / 1

### Figure 2.3.1 (PDF page 13, section 2.3 Optimisation)
Caption: Gradient descent on a long, narrow valley. A modest learning rate (left) converges smoothly to the minimum (star); a large one (right) zig-zags across the valley.
Text drawn inside the figure: Learning rate η = 0.1 Learning rate η = 0.6 / 3 3 / 2 2 / 1 1 / 0 0 / −1 −1 / −2 −2 / −3 −3 / −3 −2 −1 0 1 2 3 −3 −2 −1 0 1 2 3 / w1 w1

### Figure 3.2.1 (PDF page 16, section 3.2 Fitting by Least Squares)
Caption: A least-squares line fitted to 30 noisy observations. The dotted segments are residuals; the fitted line makes the sum of their squares as small as possible.
Text drawn inside the figure: Observations / 25 / Fit: ŷ= 1.91x + 3.43 / 20 / 15 / 10 / 5 / 0 2 4 6 8 10 / Feature x

### Figure 3.3.1 (PDF page 17, section 3.3 Flexibility, Underfitting and Overfitting)
Caption: Polynomial regression of increasing degree. The dashed curve is the true underlying pattern.
Text drawn inside the figure: Degree 1 (underfit) Degree 3 (good fit) Degree 12 (overfit) / 1 / 0 / −1 / 0.0 0.5 1.0 0.0 0.5 1.0 0.0 0.5 1.0 / x x x

### Figure 3.4.1 (PDF page 18, section 3.4 The Bias–Variance Trade-off)
Caption: As complexity grows, bias falls and variance rises. Error on new data is lowest in between.
Text drawn inside the figure: 1.4 / Bias2 / 1.2 Variance / Expected stwesete te srprootr / 1.0 / Irreducible noise / 0.8 / 0.6 / 0.4 / 0.2 / 0.0 / Model complexity →

### Figure 4.1.1 (PDF page 21, section 4.1 Logistic Regression)
Caption: Left: the sigmoid function. Right: probability of class 1 predicted by logistic regression on two groups of points; the black line is the decision boundary at probability one half.
Text drawn inside the figure: Sigmoid σ(z) = 1/(1 + e−z) Logistic regression: P(y = 1 ∣ x) / 1.0 4 / 0.90 / 0.8 0.75 / 2 / 0.6 0.60 / 0 / 0.45 / 0.4 / −2 0.30 / 0.2 / 0.15 / 0.0 −4 / 0.00 / −5 0 5 −4 −2 0 2 4 / z x1

### Figure 5.2.1 (PDF page 25, section 5.2 Cross-Validation)
Caption: Five-fold cross-validation. Every example is used for validation exactly once.
Text drawn inside the figure: training fold validation fold / Round 1 score 1 / Round 2 score 2 / Round 3 score 3 / Round 4 score 4 / Round 5 score 5 / Cross-validation score = average of the five scores

### Figure 5.3.1 (PDF page 27, section 5.3 Measuring Classification Performance)
Caption: ROC curves for two classifiers on the same test data.
Text drawn inside the figure: 1.0 / 0.8 / 0.6 / 0.4 / 0.2 / Logistic regression (AUC=0.86) / k-NN (k=15) (AUC=0.95) / 0.0 Random guess / 0.0 0.2 0.4 0.6 0.8 1.0 / False positive rate

### Figure 5.5.1 (PDF page 27, section 5.5 Diagnosing Problems)
Caption: Training and validation loss during training. The widening gap after the dashed line signals overfitting.
Text drawn inside the figure: 1.2 Training loss / Validation loss / 1.0 / early stop / 0.8 / 0.6 / 0.4 / 0.2 / 0.0 / 0 20 40 60 80 100 / Epoch

### Figure 6.1.1 (PDF page 29, section 6.1 k-Nearest Neighbours)
Caption: Decision regions of k-NN on two interleaved crescents. One neighbour overfits; seventyfive oversmooth.
Text drawn inside the figure: k = 1 k = 15 k = 75

### Figure 7.1.1 (PDF page 33, section 7.1 Decision Trees)
Caption: A two-level decision tree for loan approval. Every path from the root to a leaf is a readable rule.
Text drawn inside the figure: Income above 40k? / no yes / Has guarantor? Debt ratio above 0.45? / yes no yes no / Approve Reject Reject Approve

### Figure 7.1.2 (PDF page 34, section 7.1 Decision Trees)
Caption: Three impurity measures for a two-class group, as the proportion of one class varies.
Text drawn inside the figure: 1.0 / 0.8 / 0.6 / 0.4 / 0.2 Entropy (bits) / Gini ×2 / 0.0 Misclassification / 0.0 0.2 0.4 0.6 0.8 1.0 / Proportion of class 1, p

### Figure 7.3.1 (PDF page 36, section 7.3 Support Vector Machines)
Caption: Left: a linear SVM with its margin (dashed) and support vectors (circled). Right: a kernel SVM drawing a curved boundary between two interleaved crescents.
Text drawn inside the figure: Maximum-margin hyperplane RBF kernel boundary / 4 1.5 / 3 / 1.0 / 2 / 1 / 0.5 / 0 / 0.0 / −1 / −2 / −0.5 / −3 / −4 −1.0 / −4 −2 0 2 4 −1 0 1 2 / x1 x1

### Figure 8.1.1 (PDF page 39, section 8.1 From Neurons to Networks)
Caption: A fully connected network with three inputs, two hidden layers of four units, and two outputs. Every arrow carries its own learned weight—46 parameters in all, including biases.
Text drawn inside the figure: Input Hidden 1 Hidden 2 Output

### Figure 8.2.1 (PDF page 39, section 8.2 Activation Functions)
Caption: Common activation functions.
Text drawn inside the figure: 3 / Sigmoid / tanh / 2 ReLU / Leaky ReLU / 1 / 0 / −1 / −4 −3 −2 −1 0 1 2 3 4 / z

### Figure 9.1.1 (PDF page 43, section 9.1 Clustering)
Caption: k-means with three clusters. Crosses mark the centroids after 1, 2 and 10 rounds; starting from a poor position, they quickly migrate to the true groups.
Text drawn inside the figure: After 1 iteration After 2 iterations After 10 iterations

### Figure 9.3.1 (PDF page 45, section 9.3 Dimensionality Reduction)
Caption: Left: the two principal directions of correlated two-dimensional data. Right: explained variance for small images of handwritten digits; about 20 of the 64 components retain 90% of the variation.
Text drawn inside the figure: Scree plot (8×8 digit images) / Principal directions / 1.0 / 4 / 0.8 / 2 / 0.6 / 0 / PC2 0.4 / −2 / PC1 0.2 / Cumulative / Individual / −4 −2 0 2 4 6 0.0 / x1 0 10 20 30 40 50 60 / Component

## Formulas

- p.11 2.2 Probability and Uncertainty eq. 2.2.1: P(hypothesis | evidence) = P(evidence | hypothesis) × P(hypothesis) / P(evidence)   (2.2.1)

- p.13 2.3 Optimisation eq. 2.3.1: new weights = old weights − learning rate × gradient. (2.3.1)

- p.15 3.1 The Linear Model eq. 3.1.1: predicted value = intercept + weight × feature. (3.1.1) With several features the line becomes a flat plane or hyperplane, but the interpretation of each weight is the same.

- p.20 4.1 Logistic Regression eq. 4.1.1: sigmoid(z) = 1 / (1 + e^(−z))   (4.1.1)