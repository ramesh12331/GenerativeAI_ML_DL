

# 📌 Chapter 08: F1 Score – Final Revision Notes

## 1. Main Concepts

| Concept | Simple Meaning | Remember |
|---|---|---|
| F1 Score | Combines Precision and Recall | Balance |
| Precision | Correctness of positive predictions | Avoid false alarms |
| Recall | Finds actual positive cases | Avoid missing positives |
| Harmonic Mean | Gives lower score when values are unbalanced | Low value pulls down F1 |
| Support | Actual number of samples in a class | Class size |
| Threshold | Probability cutoff for class prediction | Decision point |
| Class Imbalance | One class has more samples | Unequal classes |

## 2. Confusion Matrix

| Actual / Predicted | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 | TN | FP |
| Actual 1 | FN | TP |

| Term | Meaning | Memory Trick |
|---|---|---|
| TP | Correct positive | Correctly found |
| TN | Correct negative | Correctly rejected |
| FP | Incorrect positive | False alarm |
| FN | Incorrect negative | Missed case |

## 3. Important Formulas

| Metric | Formula | Memory Trick |
|---|---|---|
| Precision | TP / (TP + FP) | Predicted positives: how many correct? |
| Recall | TP / (TP + FN) | Actual positives: how many found? |
| F1 Score | 2 × (P × R) / (P + R) | Balance P and R |
| F1 Alternative | 2TP / (2TP + FP + FN) | Direct confusion matrix formula |

### Formula Memory Sheet

```text
Precision = TP / (TP + FP)

Recall    = TP / (TP + FN)

F1        = 2 * (P * R) / (P + R)
```

## 4. Precision vs Recall vs F1

| Metric | Focus | Choose When |
|---|---|---|
| Precision | Correct positive predictions | False Positives are costly |
| Recall | Finding actual positives | False Negatives are costly |
| F1 | Balance of both | Both errors matter |

**Examples:**

- Spam filtering → Precision can be important.
- Disease screening → Recall can be important.
- Fraud detection → Recall and F1 can be useful.

## 5. F-beta Score

| Score | Meaning | Remember |
|---|---|---|
| F1 | Equal importance to Precision and Recall | Balanced |
| F2 | More importance to Recall | Find more positives |
| F0.5 | More importance to Precision | Reduce false alarms |

```text
F-beta = (1 + beta^2) * (P * R)
         ------------------------
         (beta^2 * P) + R
```

**Easy trick:**

- Beta > 1 → Recall priority.
- Beta < 1 → Precision priority.
- Beta = 1 → Equal priority.

## 6. Binary vs Multiclass F1

| Type | Meaning |
|---|---|
| Binary | F1 for the selected positive class |
| Multiclass | F1 calculated for multiple classes and combined |

### Averaging Methods

| Method | Calculation | Memory Trick |
|---|---|---|
| Binary | Selected positive class | One positive class |
| Macro | Simple average of class F1 scores | Equal importance |
| Micro | Combine TP, FP, FN across classes | Global |
| Weighted | Average using class support | Class size |
| Samples | Average per-sample scores | Multilabel |

### Most Important Comparison

| Macro | Micro | Weighted |
|---|---|---|
| Equal class importance | Global calculation | Support-based importance |
| Small classes matter equally | Combines all class decisions | Large classes get more weight |

## 7. Class Imbalance

| Problem | Explanation |
|---|---|
| Imbalanced data | One class has many more samples |
| Accuracy limitation | May hide poor minority-class detection |
| F1 usefulness | Helps evaluate Precision and Recall balance |
| Important checks | Confusion Matrix, per-class scores, Macro F1, PR Curve |

**Remember:** F1 does not directly use TN and does not measure probability calibration.

## 8. Threshold

| Rule | Prediction |
|---|---|
| Probability >= Threshold | Class 1 |
| Probability < Threshold | Class 0 |

**Lower threshold:** Often increases Recall and may reduce Precision.

**Important:** Select the threshold using validation data. Keep the test set separate for final evaluation.

## 9. Python Function Revision

| Task | Scikit-learn Function |
|---|---|
| Precision | `precision_score()` |
| Recall | `recall_score()` |
| F1 | `f1_score()` |
| F-beta | `fbeta_score()` |
| Confusion Matrix | `confusion_matrix()` |
| Classification Report | `classification_report()` |
| Precision-Recall Curve | `precision_recall_curve()` |

### Averaging Syntax

```python
f1_score(y_true, y_pred, average="binary")

f1_score(y_true, y_pred, average="macro")

f1_score(y_true, y_pred, average="micro")

f1_score(y_true, y_pred, average="weighted")
```

## 10. Manual Calculation – Remember This Example

Given:

```text
TP = 4
TN = 3
FP = 2
FN = 1
```

| Metric | Calculation | Result |
|---|---|---:|
| Precision | 4 / (4 + 2) | 0.6667 |
| Recall | 4 / (4 + 1) | 0.8000 |
| F1 | 2 × (0.6667 × 0.80) / (0.6667 + 0.80) | 0.7273 |

## 11. Common Interview Questions – Quick Answers

| Question | Short Answer |
|---|---|
| What is F1 Score? | Harmonic Mean of Precision and Recall |
| Why Harmonic Mean? | It penalizes imbalance between Precision and Recall |
| F1 range? | 0 to 1 |
| Does F1 use TN? | No |
| What is F2? | More importance to Recall |
| What is F0.5? | More importance to Precision |
| What is Macro F1? | Equal importance to each class |
| What is Micro F1? | Global TP, FP, FN calculation |
| What is Weighted F1? | Average based on class support |
| Is F1 the same as Accuracy? | No |
| Why use Recall in disease detection? | To avoid missing actual patients |

## 12. Final Memory Tricks 🧠

| Word | Remember Like This |
|---|---|
| Precision | Correct predictions |
| Recall | Find actual positives |
| F1 | Balance |
| F2 | Recall priority |
| F0.5 | Precision priority |
| Macro | Equal |
| Micro | Combine |
| Weighted | Class size |
| Support | Actual samples |
| Threshold | Decision cutoff |
| FP | False alarm |
| FN | Missed case |

## ⭐ One-Minute Chapter Summary

1. **Precision** tells us how many predicted positives are correct.
2. **Recall** tells us how many actual positives are found.
3. **F1 Score** balances Precision and Recall.
4. **F2** gives more importance to Recall.
5. **F0.5** gives more importance to Precision.
6. **Macro** treats all classes equally.
7. **Micro** combines class-level counts globally.
8. **Weighted** considers class support.
9. F1 does not directly use True Negatives.
10. Choose metrics according to real-world error costs.

**Chapter 08 Completed: F1 Score in Classification Models.**

**Next: Chapter 09 – ROC Curve, AUC and Softmax Regression.**
