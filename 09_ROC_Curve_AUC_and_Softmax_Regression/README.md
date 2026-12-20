

# 📘 Chapter 09: ROC Curve, AUC and Softmax Regression

## 🎯 Learning Objectives

After completing this chapter, you will understand:

- What ROC Curve means.
- What TPR and FPR represent.
- How classification thresholds affect ROC.
- What AUC means and how to interpret it.
- How to calculate ROC-AUC manually.
- The difference between ROC-AUC and Accuracy.
- What Softmax Regression is.
- How the Softmax function converts scores into probabilities.
- How to implement ROC-AUC and Softmax using Python and Scikit-learn.

---

# PART A: ROC CURVE

## 1. What is ROC Curve?

**ROC stands for Receiver Operating Characteristic.**

**Definition:** ROC Curve is a graphical evaluation tool used to measure the ability of a binary classification model to distinguish between positive and negative classes at different classification thresholds.

It plots:

- **X-axis:** False Positive Rate (FPR)
- **Y-axis:** True Positive Rate (TPR)

### Real-world example: Fraud Detection

Imagine a model that predicts whether a bank transaction is fraudulent.

- Positive (1) = Fraud
- Negative (0) = Normal transaction

The model gives a probability for every transaction.

Example:

| Transaction | Actual | Fraud probability |
|---|---:|---:|
| A | 1 | 0.95 |
| B | 1 | 0.85 |
| C | 0 | 0.70 |
| D | 1 | 0.45 |
| E | 0 | 0.30 |
| F | 0 | 0.10 |

If the threshold is 0.50, probability values greater than or equal to 0.50 are classified as fraud.

If the threshold changes, the predictions change. ROC Curve shows how TPR and FPR change across thresholds.

---

## 2. Important Terminology

| Term | Full form | Meaning |
|---|---|---|
| ROC | Receiver Operating Characteristic | Curve showing TPR against FPR |
| AUC | Area Under the Curve | Area under the ROC Curve |
| TPR | True Positive Rate | Correctly identified positives |
| FPR | False Positive Rate | Negatives incorrectly identified as positives |
| TNR | True Negative Rate | Correctly identified negatives |
| FNR | False Negative Rate | Positives incorrectly identified as negatives |
| Threshold | Decision cutoff | Probability cutoff used for classification |
| Classifier | Classification model | Model that predicts class labels |

---

## 3. Mathematical Formulas

### 3.1 True Positive Rate (TPR)

TPR is also called **Recall** or **Sensitivity**.

It measures how many actual positive cases are correctly identified.

$$
TPR = \frac{TP}{TP+FN}
$$

### 3.2 False Positive Rate (FPR)

FPR measures how many actual negative cases are incorrectly classified as positive.

$$
FPR = \frac{FP}{FP+TN}
$$

### 3.3 True Negative Rate (TNR)

TNR is also called Specificity.

$$
TNR = \frac{TN}{TN+FP}
$$

### 3.4 Relationship between TPR and FPR

$$
FPR = 1 - Specificity
$$

$$
TPR = Recall
$$

**Remember:** ROC Curve compares the model's ability to detect positives against its tendency to produce false alarms.

---

## 4. Understanding the ROC Curve

<image-placeholder />

A typical ROC graph has:

- X-axis: False Positive Rate.
- Y-axis: True Positive Rate.
- Diagonal line: Random classifier reference.
- Curve closer to the top-left corner: Generally better discrimination.

### How to interpret it

| ROC Curve position | Interpretation |
|---|---|
| Near top-left | Strong classification separation |
| Near diagonal | Similar to random ranking |
| Below diagonal | Worse-than-random ranking in that orientation |

**Important:** ROC Curve does not directly tell us the best classification threshold. The threshold should be selected according to the application's error costs and validation results.

---

## 5. Threshold and ROC Curve

A classification model may generate probabilities such as:

```python
probabilities = [0.95, 0.85, 0.70, 0.45, 0.30, 0.10]
```

Consider these thresholds:

| Threshold | Positive prediction rule |
|---:|---|
| 0.90 | Probability >= 0.90 |
| 0.70 | Probability >= 0.70 |
| 0.50 | Probability >= 0.50 |
| 0.30 | Probability >= 0.30 |
| 0.10 | Probability >= 0.10 |

**When the threshold decreases, more records may be classified as positive.** This can increase TPR, but it can also increase FPR.

ROC Curve collects these operating points to show the trade-off.

---

# PART B: AUC – AREA UNDER THE CURVE

## 6. What is AUC?

**Definition:** AUC is the area under the ROC Curve. It summarizes how well a model ranks positive examples above negative examples.

AUC ranges from 0 to 1.

| AUC value | General interpretation |
|---:|---|
| 1.00 | Perfect ranking |
| 0.90–0.99 | Excellent discrimination |
| 0.80–0.89 | Good discrimination |
| 0.70–0.79 | Fair discrimination |
| 0.50–0.69 | Weak discrimination |
| 0.50 | Random-ranking reference |

These ranges are informal guidelines, not universal rules.

### Important intuition

**AUC can be interpreted as the probability that a randomly selected positive example receives a higher model score than a randomly selected negative example.**

For example, AUC = 0.90 means that this ranking probability is 90%, subject to the usual treatment of tied scores.

---

## 7. Manual AUC Calculation

Consider this dataset:

| Record | Actual class | Model score |
|---|---:|---:|
| A | 1 | 0.90 |
| B | 1 | 0.80 |
| C | 0 | 0.70 |
| D | 1 | 0.40 |
| E | 0 | 0.30 |
| F | 0 | 0.20 |

There are:

- 3 positive records.
- 3 negative records.
- Total positive-negative pairs = 3 × 3 = 9.

### Step 1: Compare every positive score with every negative score

| Positive score | Negative scores | Wins |
|---:|---|---:|
| 0.90 | 0.70, 0.30, 0.20 | 3 |
| 0.80 | 0.70, 0.30, 0.20 | 3 |
| 0.40 | 0.70, 0.30, 0.20 | 2 |

A win means the positive record has a higher score than the negative record.

Total wins = 3 + 3 + 2 = 8.

### Step 2: Calculate AUC

$$
AUC = \frac{\text{Correctly ranked positive-negative pairs}}{\text{Total positive-negative pairs}}
$$

$$
AUC = \frac{8}{9}
$$

$$
AUC \approx 0.8889
$$

**Final AUC = 0.8889 or 88.89%.**

This pairwise calculation assumes there are no tied positive-negative scores. Tied pairs receive half credit in the usual ranking interpretation.

---

## 8. ROC-AUC vs Accuracy vs F1 Score

| Metric | What it measures | Main use |
|---|---|---|
| Accuracy | Overall proportion of correct class predictions | General classification correctness |
| Precision | Correctness of positive predictions | Controlling false positives |
| Recall / TPR | Coverage of actual positive cases | Controlling false negatives |
| F1 Score | Harmonic balance of Precision and Recall | Balancing both error types |
| ROC-AUC | Ranking separation across thresholds | Comparing discrimination ability |

### Important difference

- Accuracy uses final class predictions.
- F1 Score uses TP, FP, and FN at a selected threshold.
- ROC-AUC uses model scores across different thresholds.

**A high ROC-AUC does not guarantee high Accuracy or F1 Score at every threshold.**

---

## 9. Advantages and Limitations of ROC-AUC

### Advantages

1. Evaluates ranking performance across many thresholds.
2. Does not require choosing one classification threshold first.
3. Useful for comparing binary classification models.
4. Measures the ability to separate positive and negative examples.
5. Can be calculated from probabilities or suitable decision scores.

### Limitations

1. Does not identify the best business threshold automatically.
2. Can appear strong on highly imbalanced datasets even when positive-class precision is poor.
3. Does not directly measure probability calibration.
4. A single AUC value does not show the detailed threshold trade-offs.
5. Does not replace confusion matrix, Precision, Recall, or business-cost analysis.

**For highly imbalanced problems, also examine the Precision-Recall Curve and Average Precision.**

---

# PART C: PYTHON IMPLEMENTATION OF ROC AND AUC

## 10. ROC-AUC Using Python and Scikit-learn

### Step 1: Import libraries

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    RocCurveDisplay
)
```

### Step 2: Define actual labels and prediction scores

```python
y_true = [1, 1, 0, 1, 0, 0]

y_scores = [0.90, 0.80, 0.70, 0.40, 0.30, 0.20]
```

**Important:** `roc_curve()` and `roc_auc_score()` need prediction scores, not only final predicted class labels.

### Step 3: Calculate ROC values

```python
fpr, tpr, thresholds = roc_curve(
    y_true,
    y_scores
)

print("FPR:", fpr)
print("TPR:", tpr)
print("Thresholds:", thresholds)
```

### Step 4: Calculate AUC

```python
auc_score = roc_auc_score(
    y_true,
    y_scores
)

print("AUC Score:", auc_score)
```

### Expected output

```text
AUC Score: 0.8888888888888888
```

### Step 5: Plot ROC Curve

```python
plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {auc_score:.2f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()
plt.grid()

plt.show()
```

### What does this graph show?

- X-axis represents FPR.
- Y-axis represents TPR.
- Dashed diagonal represents random ranking.
- ROC Curve shows model performance across thresholds.

---

## 11. ROC-AUC with a Machine Learning Model

Let's use Logistic Regression for a binary classification problem.

```python
from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    RocCurveDisplay,
    classification_report
)

import matplotlib.pyplot as plt
```

### Step 1: Load dataset

```python
data = load_breast_cancer()

X = data.data
y = data.target
```

### Step 2: Split the dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 3: Create model

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)
```

### Step 4: Train model

```python
model.fit(X_train, y_train)
```

### Step 5: Predict probabilities

```python
y_prob = model.predict_proba(X_test)[:, 1]
```

### Step 6: Calculate AUC

```python
auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC:", auc)
```

### Step 7: Plot ROC Curve

```python
RocCurveDisplay.from_estimator(
    model,
    X_test,
    y_test
)

plt.title("Logistic Regression ROC Curve")
plt.show()
```

### Step 8: Classification report

```python
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
```

**Important:** This example uses a Pipeline so that scaling is fitted only on the training data. The test data remains unseen during training.

---

# PART D: SOFTMAX REGRESSION

## 12. What is Softmax Regression?

**Definition:** Softmax Regression is a multiclass classification method that converts class scores into probabilities using the Softmax function.

It is also called **Multinomial Logistic Regression**.

### Logistic Regression vs Softmax Regression

| Logistic Regression | Softmax Regression |
|---|---|
| Commonly used for binary classification | Used for multiclass classification |
| Uses Sigmoid for binary probability | Uses Softmax for class probabilities |
| Usually predicts between two classes | Can predict among three or more classes |
| Output is one positive-class probability | Output is one probability per class |

### Real-world example: Flower Classification

Imagine a model that predicts the type of flower.

Classes:

- Setosa
- Versicolor
- Virginica

The model produces three scores and converts them into probabilities.

| Class | Probability |
|---|---:|
| Setosa | 0.70 |
| Versicolor | 0.20 |
| Virginica | 0.10 |
| **Total** | **1.00** |

The model predicts Setosa because it has the highest probability.

**All Softmax probabilities are between 0 and 1, and their sum is 1.**

---

## 13. Mathematical Formula of Softmax

For class \(i\):

$$
P(y=i|x)=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

Where:

| Symbol | Meaning |
|---|---|
| \(P(y=i|x)\) | Probability of class i |
| \(z_i\) | Score or logit for class i |
| \(e\) | Euler's number, approximately 2.71828 |
| \(K\) | Total number of classes |
| \(j\) | Index used to sum all class scores |

### Important properties

1. Each probability is between 0 and 1.
2. All probabilities add up to 1.
3. A higher score generally produces a higher probability.
4. The class with the highest probability is selected.

---

## 14. Manual Softmax Calculation

Suppose a model generates these scores:

```python
scores = [2, 1, 0]
```

There are three classes:

- Class A: 2
- Class B: 1
- Class C: 0

### Step 1: Apply exponential

$$
e^2=7.389
$$

$$
e^1=2.718
$$

$$
e^0=1
$$

### Step 2: Calculate the denominator

$$
Sum = 7.389+2.718+1
$$

$$
Sum = 11.107
$$

### Step 3: Calculate probabilities

Class A:

$$
P(A)=\frac{7.389}{11.107}\approx0.665
$$

Class B:

$$
P(B)=\frac{2.718}{11.107}\approx0.245
$$

Class C:

$$
P(C)=\frac{1}{11.107}\approx0.090
$$

### Final Result

| Class | Score | Probability |
|---|---:|---:|
| A | 2 | 0.665 |
| B | 1 | 0.245 |
| C | 0 | 0.090 |

Check:

$$
0.665+0.245+0.090=1.000
$$

**Predicted class = Class A**, because it has the highest probability.

---

## 15. Python Softmax From Scratch

```python
import numpy as np

def softmax(scores):

    # Convert scores into a NumPy array
    scores = np.array(scores, dtype=float)

    # Subtract maximum score for numerical stability
    exp_values = np.exp(scores - np.max(scores))

    # Calculate probabilities
    probabilities = exp_values / np.sum(exp_values)

    return probabilities


scores = [2, 1, 0]

result = softmax(scores)

print("Softmax Probabilities:", result)
print("Total Probability:", np.sum(result))
print("Predicted Class:", np.argmax(result))
```

### Expected output

```text
Softmax Probabilities: [0.66524096 0.24472847 0.09003057]
Total Probability: 1.0
Predicted Class: 0
```

### Why subtract the maximum score?

Exponentiation can produce extremely large values for large inputs.

Subtracting the maximum score does not change the resulting Softmax probabilities, but it improves numerical stability.

---

## 16. Softmax Regression Using Scikit-learn

We can use Logistic Regression for multiclass classification.

### Step 1: Import libraries

```python
from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
```

### Step 2: Load dataset

```python
iris = load_iris()

X = iris.data
y = iris.target
```

### Step 3: Split dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Create model

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)
```

### Step 5: Train model

```python
model.fit(X_train, y_train)
```

### Step 6: Predict classes

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
```

### Step 7: Predict probabilities

```python
y_prob = model.predict_proba(X_test)

print("Probabilities:")
print(y_prob)
```

Each row contains the probability of each Iris class. The class order is available through the fitted Logistic Regression model's `classes_` attribute.

### Step 8: Evaluate model

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

**Important:** For three or more classes, Scikit-learn's supported multinomial Logistic Regression solvers use the multinomial objective. The `liblinear` solver does not directly optimize that multinomial objective. Check solver compatibility in the official documentation.

---

## 17. ROC-AUC for Multiclass Classification

Multiclass ROC-AUC requires additional configuration.

Two common approaches are:

| Method | Full form | Meaning |
|---|---|---|
| OvR | One-vs-Rest | Compare one class against all remaining classes |
| OvO | One-vs-One | Compare every pair of classes |

### Example

```python
from sklearn.metrics import roc_auc_score

y_prob = model.predict_proba(X_test)

auc_ovr = roc_auc_score(
    y_test,
    y_prob,
    multi_class="ovr",
    average="macro"
)

auc_ovo = roc_auc_score(
    y_test,
    y_prob,
    multi_class="ovo",
    average="macro"
)

print("Macro OVR AUC:", auc_ovr)
print("Macro OVO AUC:", auc_ovo)
```

**Remember:** Multiclass ROC-AUC needs class probabilities or suitable class scores in the correct class order. The averaging and multiclass strategy must be selected explicitly.

---

## 18. Formula-to-Code Mapping

| Concept | Python / Scikit-learn |
|---|---|
| TPR | `recall_score()` |
| FPR | `roc_curve()` output |
| ROC Curve | `roc_curve()` |
| AUC | `roc_auc_score()` |
| ROC Plot | `RocCurveDisplay.from_estimator()` |
| Softmax | `np.exp()` and normalization |
| Multiclass probabilities | `predict_proba()` |
| Predicted class | `predict()` |
| Highest probability index | `np.argmax()` |

---

## 19. Common Mistakes

| Mistake | Correct understanding |
|---|---|
| Using class labels for ROC-AUC | Use probabilities or suitable decision scores |
| Thinking AUC is Accuracy | AUC measures ranking performance |
| Thinking ROC shows one fixed threshold | ROC evaluates many thresholds |
| Assuming AUC = 1 is ordinary model accuracy of 100% | It means perfect ranking on the evaluated data |
| Thinking Softmax is the same as Sigmoid | They have different output structures and uses |
| Forgetting Softmax probabilities must sum to 1 | Normalize all class exponentials |
| Using test data to select thresholds | Use validation data for threshold selection |
| Assuming multiclass ROC-AUC works without configuration | Choose OvR or OvO and a supported averaging method |

---

## 20. Advantages and Disadvantages

### ROC-AUC

**Advantages**
- Compares model ranking across thresholds.
- Useful for binary classification model comparison.
- Does not require one fixed classification threshold.

**Disadvantages**
- Does not choose a business threshold.
- Can be misleading when positive cases are very rare.
- Does not measure probability calibration.

### Softmax Regression

**Advantages**
- Handles multiple classes.
- Produces normalized class probabilities.
- Uses a clear mathematical formulation.
- Works well as a baseline for multiclass classification.

**Disadvantages**
- Assumes a linear relationship between features and class scores.
- May struggle with complex nonlinear boundaries.
- Can be affected by correlated features and outliers.
- Requires suitable regularization and feature preparation.

---

## 21. Interview Questions

### Beginner

1. What is ROC Curve?
2. What is AUC?
3. What is TPR?
4. What is FPR?
5. What does AUC = 1 indicate?
6. What is Softmax Regression?

### Intermediate

7. What is the difference between ROC-AUC and Accuracy?
8. How does threshold affect TPR and FPR?
9. Why is ROC-AUC useful for comparing models?
10. What is the difference between Sigmoid and Softmax?
11. Why do Softmax probabilities add up to 1?
12. What is the difference between OvR and OvO?

### Scenario-based

13. Two models have AUC values of 0.91 and 0.78. What does this tell you?
14. A fraud-detection model has high ROC-AUC but low Precision. What could be happening?
15. You need to classify images into five categories. Why might Softmax Regression be suitable?

---

## 22. Practice Questions

### Conceptual

1. Explain ROC Curve in your own words.
2. What is the difference between TPR and FPR?
3. Why is AUC useful?
4. Explain Softmax Regression.

### Manual Calculations

5. TP = 80, FN = 20. Calculate TPR.
6. FP = 10, TN = 90. Calculate FPR.
7. Three classes have scores [3, 2, 1]. Calculate Softmax probabilities.

### Python Coding

8. Calculate ROC-AUC using Scikit-learn.
9. Plot the ROC Curve.
10. Implement Softmax from scratch using NumPy.
11. Train a multiclass Logistic Regression model using the Iris dataset.

### Mini Project

**Project: Multiclass Flower Classification**

Tasks:

1. Load the Iris dataset.
2. Split the data into training and testing sets.
3. Scale the features using a Pipeline.
4. Train Logistic Regression.
5. Predict class labels.
6. Predict class probabilities.
7. Evaluate Accuracy and Confusion Matrix.
8. Calculate multiclass ROC-AUC using OvR.
9. Explain which flower class has the highest probability for a sample.

---

## 23. Quick Revision Cheat Sheet

| Concept | Formula / Meaning |
|---|---|
| ROC | TPR vs FPR |
| TPR | TP / (TP + FN) |
| FPR | FP / (FP + TN) |
| Specificity | TN / (TN + FP) |
| FPR relationship | 1 − Specificity |
| AUC | Area under ROC Curve |
| AUC = 1 | Perfect ranking |
| AUC = 0.5 | Random-ranking reference |
| Softmax | Exponential score divided by sum of exponentials |
| OvR | One class vs remaining classes |
| OvO | Pairwise class comparisons |

### 🧠 Memory Tricks

- **ROC = TPR vs FPR.**
- **TPR = Recall.**
- **FPR = False alarms among actual negatives.**
- **AUC = Area under ROC.**
- **AUC measures ranking ability.**
- **Softmax = Multiclass probabilities.**
- **OvR = One vs all others.**
- **OvO = One vs one.**

### Five Important Takeaways

1. **ROC Curve evaluates a classifier across different thresholds.**
2. **TPR measures positive detection; FPR measures false alarms.**
3. **AUC summarizes the model's ranking ability.**
4. **Softmax converts multiclass scores into probabilities that sum to 1.**
5. **Scikit-learn Logistic Regression supports multinomial classification with compatible solvers.**

---

## 24. Learning Resources

### Official Documentation

- [Scikit-learn – ROC Curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
- [Scikit-learn – ROC-AUC Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [Scikit-learn – Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Scikit-learn – Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

## 25. Self-Assessment

Before moving to Chapter 10:

- [ ] Explain ROC Curve.
- [ ] Calculate TPR and FPR.
- [ ] Explain AUC.
- [ ] Calculate AUC using a small example.
- [ ] Differentiate ROC-AUC, Accuracy, and F1 Score.
- [ ] Explain the effect of threshold.
- [ ] Explain Softmax Regression.
- [ ] Calculate Softmax probabilities manually.
- [ ] Implement ROC-AUC using Scikit-learn.
- [ ] Implement Softmax using NumPy.
- [ ] Train a multiclass Logistic Regression model.

### 🎯 Three Questions to Test Your Understanding

1. If TP = 90 and FN = 10, what is TPR?
2. What does AUC = 0.50 generally represent?
3. Why does Softmax convert multiple class scores into probabilities?

**Next Chapter: Chapter 10 – Polynomial Regression and Naive Bayes Theorem.**

