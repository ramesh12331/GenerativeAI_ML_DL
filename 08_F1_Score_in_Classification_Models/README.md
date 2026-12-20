

# 📘 Chapter 08: F1 Score in Classification Models

## 🎯 Learning Objectives

After completing this chapter, you will understand:

- What F1 Score is and why we use it.
- The relationship between Precision, Recall, and F1 Score.
- How to calculate F1 Score manually.
- Why F1 Score uses the harmonic mean.
- F-beta Score and its importance.
- Binary and multiclass F1 Score.
- Macro, Micro, and Weighted averaging.
- How to implement F1 Score using Python and Scikit-learn.
- When F1 Score is useful and when it is not sufficient.

---

## 1. What is F1 Score?

**Definition:** F1 Score is a classification evaluation metric that combines Precision and Recall into a single value using their harmonic mean.

It helps us understand whether a classification model is balancing:

- **Precision:** How many predicted positive cases were actually positive?
- **Recall:** How many actual positive cases did the model correctly identify?

**F1 Score ranges from 0 to 1.**

| F1 Score | Interpretation |
|---:|---|
| 1.0 | Perfect Precision and Recall |
| 0.9 | Very strong balance |
| 0.8 | Good balance |
| 0.5 | Moderate performance |
| 0.0 | Worst possible F1 Score |

**Important:** A high F1 Score indicates a good balance between Precision and Recall. It does not automatically mean the model is suitable for every real-world problem.

### Real-world example: Disease detection

Imagine a model that identifies patients who may have a disease.

- Precision: Of all patients predicted as having the disease, how many actually have it?
- Recall: Of all patients who actually have the disease, how many did the model identify?
- F1 Score: How well does the model balance both measurements?

In medical screening, missing a real patient can be more serious than a false alarm. Therefore, Recall may be more important than F1 Score alone.

---

## 2. Important Terminology

| Term | Definition |
|---|---|
| TP | True Positive: Correctly predicted positive |
| TN | True Negative: Correctly predicted negative |
| FP | False Positive: Incorrectly predicted positive |
| FN | False Negative: Incorrectly predicted negative |
| Precision | Correct positive predictions / All positive predictions |
| Recall | Correct positive predictions / All actual positives |
| F1 Score | Harmonic mean of Precision and Recall |
| Support | Number of actual samples belonging to a class |
| Threshold | Probability cutoff used to assign a class |
| Class imbalance | One class has significantly more samples than another |

### Confusion Matrix

| Actual / Predicted | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | TN | FP |
| Actual 1 | FN | TP |

Remember:

- **FP:** False alarm.
- **FN:** Missed positive case.
- **TP:** Correctly detected positive case.
- **TN:** Correctly rejected negative case.

---

## 3. Mathematical Formulas

### 3.1 Precision

Precision measures the correctness of positive predictions.

$$
Precision = \frac{TP}{TP+FP}
$$

### 3.2 Recall

Recall measures how many actual positive cases were identified.

$$
Recall = \frac{TP}{TP+FN}
$$

### 3.3 F1 Score – Main Formula

**F1 Score is the harmonic mean of Precision and Recall.**

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
$$

An equivalent formula directly using confusion matrix values is:

$$
F1 = \frac{2TP}{2TP+FP+FN}
$$

### 3.4 Why Harmonic Mean?

The arithmetic mean can hide an imbalance between Precision and Recall.

Example:

- Precision = 0.90
- Recall = 0.10

Arithmetic mean:

$$
\frac{0.90+0.10}{2}=0.50
$$

F1 Score:

$$
F1 = \frac{2(0.90)(0.10)}{0.90+0.10}=0.18
$$

**The harmonic mean penalizes a large difference between Precision and Recall.** A low value in either metric pulls the F1 Score down.

---

## 4. Manual Calculation – Step by Step

Consider a classification model that predicts whether an email is spam.

### Given data

```python
y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
```

Here:

- `1` = Spam
- `0` = Not Spam

### Step 1: Count confusion matrix values

| Actual | Predicted | Result |
|---:|---:|---|
| 1 | 1 | TP |
| 1 | 1 | TP |
| 1 | 1 | TP |
| 1 | 1 | TP |
| 1 | 0 | FN |
| 0 | 1 | FP |
| 0 | 1 | FP |
| 0 | 0 | TN |
| 0 | 0 | TN |
| 0 | 0 | TN |

Therefore:

- TP = 4
- TN = 3
- FP = 2
- FN = 1

### Step 2: Calculate Precision

$$
Precision = \frac{TP}{TP+FP}
$$

$$
=\frac{4}{4+2}=\frac{4}{6}=0.6667
$$

**Precision = 66.67%**

### Step 3: Calculate Recall

$$
Recall = \frac{TP}{TP+FN}
$$

$$
=\frac{4}{4+1}=\frac{4}{5}=0.80
$$

**Recall = 80%**

### Step 4: Calculate F1 Score

$$
F1 = 2 \times \frac{0.6667 \times 0.80}{0.6667+0.80}
$$

$$
F1 \approx 0.7273
$$

**Final F1 Score = 72.73%**

### Final Summary

| Metric | Result |
|---|---:|
| Precision | 66.67% |
| Recall | 80.00% |
| F1 Score | 72.73% |
| Accuracy | 70.00% |

**Conclusion:** The model identifies 80% of actual spam emails, but some emails predicted as spam are not actually spam. F1 Score summarizes the balance between Precision and Recall.

---

## 5. F1 Score vs Precision vs Recall

| Metric | Main question | Useful when |
|---|---|---|
| Precision | Are positive predictions correct? | False positives are costly |
| Recall | Did we find most actual positives? | False negatives are costly |
| F1 Score | Are Precision and Recall balanced? | Both errors matter |

### Real-world examples

| Application | Important metric | Reason |
|---|---|---|
| Spam detection | Precision and F1 | Avoid incorrectly blocking genuine emails |
| Disease screening | Recall | Avoid missing actual patients |
| Fraud detection | Recall and F1 | Detect fraudulent transactions |
| Search results | Precision and Recall | Return relevant results without missing important ones |

**Do not automatically choose F1 Score. Choose the metric based on the cost of different mistakes.**

---

## 6. F-beta Score

F-beta Score is a generalization of F1 Score. It allows us to give more importance to either Precision or Recall.

$$
F_\beta=(1+\beta^2)\frac{Precision \times Recall}{\beta^2 Precision+Recall}
$$

| Score | Meaning |
|---|---|
| F1 | Equal importance to Precision and Recall |
| F2 | More importance to Recall |
| F0.5 | More importance to Precision |

### Memory trick

- **Beta > 1:** Recall gets more importance.
- **Beta < 1:** Precision gets more importance.
- **Beta = 1:** Equal importance.

Example:

For medical screening, F2 may be useful when missing a disease case is especially costly.

For spam filtering, F0.5 may be useful when incorrectly blocking genuine emails is especially costly.

---

## 7. F1 Score in Multiclass Classification

In binary classification, we usually calculate F1 for the positive class.

In multiclass classification, we calculate an F1 Score for each class and then combine them using an averaging method.

### Types of averaging

| Method | Explanation | Memory trick |
|---|---|---|
| Binary | Calculates F1 for the selected positive class | One positive class |
| Micro | Combines TP, FP, and FN across classes before calculating the score | Global calculation |
| Macro | Calculates F1 for every class and takes the simple average | Equal class importance |
| Weighted | Calculates F1 for every class and averages using class support | More weight to larger classes |
| Samples | Calculates per-sample scores and averages them | Mainly multilabel tasks |

### Example: Macro average

Suppose there are three classes:

| Class | F1 Score |
|---|---:|
| Cat | 0.90 |
| Dog | 0.80 |
| Bird | 0.40 |

$$
Macro\ F1=\frac{0.90+0.80+0.40}{3}
$$

$$
Macro\ F1=0.70
$$

**Macro F1 gives equal importance to each class**, regardless of how many samples belong to that class.

### Example: Weighted average

Suppose class support is:

| Class | F1 | Support |
|---|---:|---:|
| Cat | 0.90 | 50 |
| Dog | 0.80 | 30 |
| Bird | 0.40 | 20 |

$$
Weighted\ F1 =
\frac{(0.90 \times 50)+(0.80 \times 30)+(0.40 \times 20)}{100}
$$

$$
Weighted\ F1 = 0.77
$$

**Weighted F1 accounts for the number of actual samples in each class.**

---

## 8. F1 Score and Class Imbalance

Class imbalance happens when one class has many more records than another.

Example:

- 950 normal transactions
- 50 fraudulent transactions

A model may perform well on the majority class but poorly on fraud detection.

Accuracy alone may hide this problem.

**F1 Score can help evaluate the positive or minority class, but it is not a complete solution to class imbalance.**

For imbalanced datasets, also examine:

- Confusion matrix
- Precision
- Recall
- F1 Score for each class
- Macro F1
- Precision-Recall curve

**Important limitation:** F1 Score does not use True Negatives directly. It also does not measure whether predicted probabilities are well calibrated.

---

## 9. Threshold and F1 Score

A classification model may produce probabilities rather than final class labels.

Example:

```python
probabilities = [0.90, 0.75, 0.60, 0.40, 0.20]
```

Using a threshold of `0.50`:

- Probability >= 0.50 → Class 1
- Probability < 0.50 → Class 0

Changing the threshold can change Precision, Recall, and F1 Score.

**A lower threshold often increases Recall but may reduce Precision.** The actual result depends on the model and dataset.

Choose a threshold using validation data, based on the application's error costs. Evaluate the final model on a separate test set.

---

## 10. Python Implementation from Scratch

```python
# Actual and predicted labels
y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]

# Calculate confusion matrix values
TP = 0
TN = 0
FP = 0
FN = 0

for actual, predicted in zip(y_true, y_pred):

    if actual == 1 and predicted == 1:
        TP += 1

    elif actual == 0 and predicted == 0:
        TN += 1

    elif actual == 0 and predicted == 1:
        FP += 1

    elif actual == 1 and predicted == 0:
        FN += 1

# Calculate precision
precision = TP / (TP + FP) if TP + FP else 0

# Calculate recall
recall = TP / (TP + FN) if TP + FN else 0

# Calculate F1 Score
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
```

### Expected output

```text
TP: 4
TN: 3
FP: 2
FN: 1
Precision: 0.6667
Recall: 0.8
F1 Score: 0.7273
```

---

## 11. Scikit-learn Implementation

### Step 1: Import libraries

```python
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
```

### Step 2: Define actual and predicted values

```python
y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
```

### Step 3: Calculate metrics

```python
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))
```

### Expected output

```text
Confusion Matrix:
[[3 2]
 [1 4]]

Precision: 0.6666666666666666
Recall: 0.8
F1 Score: 0.7272727272727272
```

### Step 4: Classification report

```python
print(classification_report(y_true, y_pred))
```

The report includes:

- Precision
- Recall
- F1 Score
- Support

### Step 5: Multiclass F1 Score

```python
y_true = [0, 1, 2, 0, 1, 2]
y_pred = [0, 2, 1, 0, 0, 1]

print("Macro F1:",
      f1_score(y_true, y_pred, average="macro"))

print("Micro F1:",
      f1_score(y_true, y_pred, average="micro"))

print("Weighted F1:",
      f1_score(y_true, y_pred, average="weighted"))
```

### Expected output

```text
Macro F1: 0.2667
Micro F1: 0.3333
Weighted F1: 0.2667
```

Use `average="binary"` for ordinary binary classification. For multiclass classification, choose an appropriate averaging method.

**Note:** `zero_division=0` can be passed to `f1_score()` or `classification_report()` to return zero instead of raising a warning for undefined metrics.

---

## 12. Formula-to-Code Mapping

| Mathematical concept | Python / Scikit-learn |
|---|---|
| Precision | `precision_score()` |
| Recall | `recall_score()` |
| F1 Score | `f1_score()` |
| Confusion Matrix | `confusion_matrix()` |
| Classification Report | `classification_report()` |
| F-beta Score | `fbeta_score()` |
| Precision-Recall curve | `precision_recall_curve()` |

---

## 13. Advantages and Disadvantages

### Advantages

1. Combines Precision and Recall into one score.
2. Useful when both false positives and false negatives matter.
3. Helpful for evaluating minority-class performance when calculated for that class.
4. Supports binary, multiclass, and multilabel classification.
5. Easy to compare models when the same evaluation method is used.

### Disadvantages

1. Does not directly include True Negatives.
2. Does not show the individual Precision and Recall values.
3. Does not measure probability calibration.
4. May hide poor performance in a particular class if only one average is reported.
5. Does not always represent the real-world cost of classification errors.

---

## 14. Common Mistakes

| Mistake | Correct understanding |
|---|---|
| F1 Score and Accuracy are the same | They measure different things |
| Higher F1 is always better | The correct metric depends on the problem |
| F1 includes TN | Its formula uses TP, FP, and FN |
| Macro and Weighted F1 are identical | They use different averaging methods |
| F1 is only for binary classification | It also supports multiclass and multilabel tasks |
| Threshold does not matter | Threshold can change Precision, Recall, and F1 |
| F1 measures probability quality | It evaluates predicted class labels, not calibration |

---

## 15. Interview Questions

### Beginner

1. What is F1 Score?
2. What is the relationship between Precision and Recall?
3. Why do we use harmonic mean?
4. What is the range of F1 Score?
5. What is the difference between Accuracy and F1 Score?

### Intermediate

6. What happens when Precision is high but Recall is low?
7. What is the difference between Macro F1 and Weighted F1?
8. What is F-beta Score?
9. Why is F1 Score useful for imbalanced datasets?
10. Does F1 Score consider True Negatives?

### Scenario-based

11. In disease detection, why might Recall be more important than F1 Score?
12. If two models have different Precision and Recall values, how would you decide which model to use?

### Important comparison

| Comparison | Difference |
|---|---|
| Accuracy vs F1 | Overall correct predictions vs balance of Precision and Recall |
| Precision vs Recall | Correctness of positive predictions vs coverage of actual positives |
| F1 vs F2 | Equal importance vs more importance to Recall |
| Macro vs Weighted F1 | Equal class weights vs support-based weights |

---

## 16. Practice Questions

### Conceptual

1. Define F1 Score in your own words.
2. Why is harmonic mean used instead of arithmetic mean?

### Manual calculations

3. TP = 20, FP = 5, FN = 5. Calculate Precision, Recall, and F1 Score.
4. Precision = 0.80 and Recall = 0.40. Calculate F1 Score.

### Python coding

5. Write a Python program to calculate F1 Score without Scikit-learn.
6. Use Scikit-learn to calculate Binary, Macro, Micro, and Weighted F1 Score.

### Mini Project

**Project: Spam Email Classification Evaluation**

Tasks:

1. Create actual and predicted spam labels.
2. Calculate the confusion matrix.
3. Calculate Precision.
4. Calculate Recall.
5. Calculate F1 Score.
6. Generate a classification report.
7. Explain whether the model needs higher Precision or higher Recall.

---

## 17. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| F1 Score | Harmonic mean of Precision and Recall |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 × (Precision × Recall) / (Precision + Recall) |
| F2 | Gives more importance to Recall |
| F0.5 | Gives more importance to Precision |
| Macro | Equal importance to each class |
| Micro | Global TP, FP, FN calculation |
| Weighted | Average based on class support |

### Memory Tricks 🧠

- **Precision = Correct positive predictions.**
- **Recall = Find actual positives.**
- **F1 = Balance Precision and Recall.**
- **Macro = Equal importance.**
- **Weighted = Importance based on class size.**
- **Micro = Combine all classes.**
- **F2 = Focus on Recall.**
- **F0.5 = Focus on Precision.**

### Five Important Takeaways

1. **F1 Score combines Precision and Recall.**
2. **It uses the harmonic mean, not the arithmetic mean.**
3. **A low Precision or Recall can reduce F1 Score.**
4. **Macro, Micro, and Weighted F1 are useful for multiclass evaluation.**
5. **Always consider the real-world cost of false positives and false negatives.**

---

## 18. Learning Resources

- [Scikit-learn – F1 Score Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [Scikit-learn – Classification Metrics Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn – F-beta and Classification Metrics](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)

---

## 19. Self-Assessment

Before moving to Chapter 09, make sure you can:

- [ ] Explain F1 Score.
- [ ] Calculate Precision and Recall.
- [ ] Calculate F1 Score manually.
- [ ] Explain harmonic mean.
- [ ] Differentiate F1, F2, and F0.5.
- [ ] Explain Macro, Micro, and Weighted F1.
- [ ] Implement F1 Score using Python.
- [ ] Implement F1 Score using Scikit-learn.

### 🎯 Three Questions to Test Your Understanding

1. If Precision = 0.80 and Recall = 0.50, what is the F1 Score?
2. Which averaging method gives equal importance to every class?
3. Why might Recall be more important than Precision in disease screening?

**Next Chapter: Chapter 09 – ROC Curve, AUC and Softmax Regression.**

