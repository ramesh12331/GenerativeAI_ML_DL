

# 📌 Chapter 09: ROC Curve, AUC and Softmax – Final Revision Notes

## 1. Main Concepts

| Concept | Simple Meaning | Remember |
|---|---|---|
| ROC | Graph of TPR against FPR | TPR vs FPR |
| AUC | Area under ROC Curve | Ranking ability |
| TPR | Correctly identified positives | Recall |
| FPR | Actual negatives incorrectly predicted positive | False alarms |
| TNR | Correctly identified negatives | Specificity |
| FNR | Actual positives incorrectly predicted negative | Missed positives |
| Threshold | Probability cutoff | Decision point |
| Softmax | Converts class scores into probabilities | Multiclass |
| OvR | One class vs all other classes | One vs Rest |
| OvO | Compare two classes at a time | One vs One |

## 2. Confusion Matrix

| Actual / Predicted | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 | TN | FP |
| Actual 1 | FN | TP |

| Term | Meaning | Memory Trick |
|---|---|---|
| TP | Correct positive | Found correctly |
| TN | Correct negative | Rejected correctly |
| FP | Incorrect positive | False alarm |
| FN | Incorrect negative | Missed case |

## 3. Important Formulas

| Metric | Formula | Memory Trick |
|---|---|---|
| TPR | TP / (TP + FN) | Find actual positives |
| FPR | FP / (FP + TN) | False alarms |
| TNR | TN / (TN + FP) | Correct negatives |
| FNR | FN / (FN + TP) | Missed positives |
| FPR | 1 − Specificity | Opposite of TNR |
| TPR | Recall | Same formula |

### Formula Memory Sheet

```text
TPR = TP / (TP + FN)

FPR = FP / (FP + TN)

TNR = TN / (TN + FP)

FNR = FN / (FN + TP)

FPR = 1 - Specificity

TPR = Recall
```

## 4. ROC Curve

| Graph Element | Meaning |
|---|---|
| X-axis | FPR |
| Y-axis | TPR |
| Diagonal line | Random-ranking reference |
| Top-left region | Generally better discrimination |

**Remember:** ROC shows the trade-off between detecting positive cases and creating false alarms at different thresholds.

## 5. AUC Interpretation

| AUC | General Meaning |
|---:|---|
| 1.00 | Perfect ranking |
| 0.90–0.99 | Excellent |
| 0.80–0.89 | Good |
| 0.70–0.79 | Fair |
| 0.50–0.69 | Weak |
| 0.50 | Random-ranking reference |

**Important:** These are general guidelines, not fixed rules.

### AUC Manual Formula

```text
AUC = Correctly ranked positive-negative pairs
      ----------------------------------------
      Total positive-negative pairs
```

Remember:

- Positive score higher than negative score = Win.
- Equal scores = Half credit.
- Positive score lower than negative score = Loss.

## 6. ROC-AUC vs Accuracy vs F1

| Metric | Main Focus | Uses |
|---|---|---|
| Accuracy | Overall correctness | Predicted class labels |
| Precision | Correct positive predictions | TP and FP |
| Recall | Finding actual positives | TP and FN |
| F1 | Precision-Recall balance | TP, FP, FN |
| ROC-AUC | Ranking separation | Scores across thresholds |

**Memory Trick:**

- Accuracy = How many predictions are correct?
- F1 = How balanced are Precision and Recall?
- ROC-AUC = How well does the model rank positives above negatives?

## 7. Threshold

| Threshold Change | Common Effect |
|---|---|
| Decrease threshold | TPR often increases |
| Decrease threshold | FPR may also increase |
| Increase threshold | Fewer positive predictions |
| Different thresholds | Different ROC points |

**Remember:** Choose thresholds using validation data, not the final test set.

## 8. Softmax Regression

**Definition:** Softmax Regression converts multiple class scores into probabilities for multiclass classification.

### Softmax Formula

```text
P(class i) = exp(score i)
             -----------
             Sum of exp(all class scores)
```

### Important Properties

| Property | Meaning |
|---|---|
| Minimum probability | 0 |
| Maximum probability | 1 |
| Total probability | 1 |
| Predicted class | Highest probability |
| Main application | Multiclass classification |

### Manual Softmax Example

Given:

```text
Scores = [2, 1, 0]
```

| Class | Score | Probability |
|---|---:|---:|
| A | 2 | 0.665 |
| B | 1 | 0.245 |
| C | 0 | 0.090 |

```text
Total = 0.665 + 0.245 + 0.090

      = 1.000
```

**Predicted Class = A**

## 9. Logistic Regression vs Softmax Regression

| Logistic Regression | Softmax Regression |
|---|---|
| Commonly used for binary classification | Used for multiclass classification |
| Sigmoid probability | Softmax probabilities |
| Positive-class probability | One probability per class |
| Two-class problem | Three or more classes |

## 10. OvR vs OvO

| OvR | OvO |
|---|---|
| One-vs-Rest | One-vs-One |
| One class against all others | One class against another |
| K class comparisons | K × (K − 1) / 2 pairwise comparisons |

Example with Cat, Dog and Bird:

```text
OvR:

Cat vs (Dog + Bird)

Dog vs (Cat + Bird)

Bird vs (Cat + Dog)
```

```text
OvO:

Cat vs Dog

Cat vs Bird

Dog vs Bird
```

## 11. Python Function Revision

| Task | Function |
|---|---|
| ROC Curve values | `roc_curve()` |
| AUC Score | `roc_auc_score()` |
| ROC Graph | `RocCurveDisplay.from_estimator()` |
| Class Probabilities | `predict_proba()` |
| Class Prediction | `predict()` |
| Softmax Exponential | `np.exp()` |
| Highest Probability Index | `np.argmax()` |
| Model Training | `model.fit()` |

### Important Code

```python
# ROC values
fpr, tpr, thresholds = roc_curve(y_true, y_scores)

# AUC
auc = roc_auc_score(y_true, y_scores)

# Class probabilities
y_prob = model.predict_proba(X_test)

# Predicted classes
y_pred = model.predict(X_test)
```

## 12. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| AUC = Accuracy | They measure different things |
| TPR = FPR | TPR measures detection; FPR measures false alarms |
| ROC uses only one threshold | ROC uses multiple thresholds |
| Softmax probabilities need not sum to 1 | They must sum to 1 |
| Softmax and Sigmoid are identical | They have different uses |
| Test set should select threshold | Use validation data |
| Multiclass AUC requires no configuration | Choose OvR or OvO |

## 13. Interview Revision

| Question | Short Answer |
|---|---|
| What is ROC? | Graph of TPR vs FPR |
| What is AUC? | Area under ROC Curve |
| What is TPR? | Recall |
| What is FPR? | FP / (FP + TN) |
| What does AUC = 1 mean? | Perfect ranking |
| What does AUC = 0.5 mean? | Random-ranking reference |
| Does AUC measure Accuracy? | No |
| What is Softmax? | Converts class scores into probabilities |
| Why do Softmax probabilities sum to 1? | They are normalized |
| What is OvR? | One class vs remaining classes |
| What is OvO? | Pairwise class comparisons |

## 14. Final Memory Tricks 🧠

| Word | Remember Like This |
|---|---|
| ROC | TPR vs FPR |
| TPR | Find positives |
| FPR | False alarms |
| TNR | Correct negatives |
| AUC | Ranking ability |
| Threshold | Decision cutoff |
| Softmax | Multiclass probabilities |
| OvR | One vs Rest |
| OvO | One vs One |
| `predict_proba()` | Get probabilities |
| `argmax()` | Highest probability index |

## ⭐ One-Minute Chapter Summary

1. **ROC Curve** evaluates classification performance across different thresholds.
2. **TPR** measures correctly detected positive cases.
3. **FPR** measures false alarms among actual negative cases.
4. **AUC** measures ranking ability.
5. **AUC = 1** means perfect ranking; **AUC = 0.5** is the random-ranking reference.
6. **Softmax** converts class scores into normalized probabilities.
7. **OvR** compares one class against the remaining classes.
8. **OvO** compares classes in pairs.
9. ROC-AUC does not automatically choose the best threshold.
10. For imbalanced data, also examine Precision-Recall performance.

**Chapter 09 Completed: ROC Curve, AUC and Softmax Regression.**

**Next: Chapter 10 – Polynomial Regression and Naive Bayes Theorem.**
