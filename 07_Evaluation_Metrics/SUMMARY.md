

# 🧠 Chapter 07 – Evaluation Metrics: Final Revision Table

## 1. Main Concepts

| Concept | Simple Definition | Example | Remember |
|---|---|---|---|
| Evaluation Metrics | Measures model performance | Checking prediction correctness | How good is my model? |
| Classification | Predicts categories | Spam / Not Spam | Which class? |
| Regression | Predicts numerical values | House price | How much? |
| Confusion Matrix | Compares actual and predicted classes | TP, TN, FP, FN | Correct or wrong? |

## 2. Confusion Matrix – Must Remember

| Term | Full Form | Actual | Predicted | Easy Memory |
|---|---|---|---|---|
| TP | True Positive | Positive | Positive | Correct positive |
| TN | True Negative | Negative | Negative | Correct negative |
| FP | False Positive | Negative | Positive | False alarm |
| FN | False Negative | Positive | Negative | Missed positive |

**Memory Trick:**

- TP = Correctly detected positive.
- TN = Correctly detected negative.
- FP = Incorrect positive prediction.
- FN = Missed actual positive.

## 3. Classification Metrics – Final Revision

| Metric | Formula | What Does It Measure? | When to Use? | Memory Trick |
|---|---|---|---|---|
| Accuracy | (TP + TN) / Total | Overall correct predictions | Overall correctness | Total correct |
| Precision | TP / (TP + FP) | Correctness of predicted positives | Reduce false positives | Predicted positive → How many correct? |
| Recall | TP / (TP + FN) | Actual positives correctly detected | Reduce false negatives | Actual positive → How many found? |
| Specificity | TN / (TN + FP) | Actual negatives correctly detected | Identify negative cases | Actual negative → How many found? |
| F1 Score | 2 × (P × R) / (P + R) | Balance between Precision and Recall | When both Precision and Recall matter | P + R balance |

### Example Results to Remember

Using TP = 3, TN = 4, FP = 1, FN = 2:

| Metric | Calculation | Answer |
|---|---|---:|
| Accuracy | 7 / 10 | 70% |
| Precision | 3 / 4 | 75% |
| Recall | 3 / 5 | 60% |
| Specificity | 4 / 5 | 80% |
| F1 Score | 2 × (0.75 × 0.60) / 1.35 | 66.7% |

## 4. Regression Metrics – Final Revision

| Metric | Full Form | Formula | What Does It Measure? | Memory Trick |
|---|---|---|---|---|
| MAE | Mean Absolute Error | Average of \|Actual − Predicted\| | Average absolute error | Remove negative sign |
| MSE | Mean Squared Error | Average of (Actual − Predicted)² | Average squared error | Square the errors |
| RMSE | Root Mean Squared Error | √MSE | Square root of average squared error | Square root of MSE |
| R² | R-Squared | 1 − (SSE / SST) | Variation explained relative to mean baseline | How well does the model explain variation? |
| MAPE | Mean Absolute Percentage Error | (100/n) × Sum of \|(Actual − Predicted) / Actual\| | Average percentage error | Error in percentage |

### Regression Metric Interpretation

| Metric | Important Point |
|---|---|
| MAE | Lower is better; same units as target |
| MSE | Lower is better; larger errors receive more penalty |
| RMSE | Lower is better; same units as target |
| R² = 1 | Perfect prediction on evaluated data |
| R² = 0 | No improvement over predicting the mean |
| R² Negative | Worse than predicting the mean |
| MAPE | Undefined when actual value is zero |

## 5. Classification vs Regression – Quick Comparison

| Feature | Classification | Regression |
|---|---|---|
| Output | Categories | Continuous numbers |
| Example | Fraud / Not Fraud | Salary Prediction |
| Evaluation | Correct / Incorrect class | Prediction error |
| Main Metrics | Accuracy, Precision, Recall, F1 | MAE, MSE, RMSE, R² |
| Confusion Matrix | Yes | No |

## 6. Which Metric Should I Choose?

| Real-World Situation | Choose This Metric | Reason |
|---|---|---|
| Overall prediction correctness | Accuracy | Measures total correct predictions |
| Avoid marking genuine emails as spam | Precision | Reduces false positives |
| Avoid missing disease cases | Recall | Reduces false negatives |
| Need balance between Precision and Recall | F1 Score | Combines both |
| Identify actual negative cases | Specificity | Measures negative detection |
| Measure average prediction error | MAE | Average absolute difference |
| Penalize large prediction errors more | MSE | Squares errors |
| Understand error in original units | RMSE | Square root of MSE |
| Measure explained variation | R² | Compares with mean baseline |
| Measure percentage prediction error | MAPE | Expresses error as a percentage |

## 7. Python Functions – Quick Reference

| Function | Used For |
|---|---|
| `accuracy_score()` | Accuracy |
| `precision_score()` | Precision |
| `recall_score()` | Recall |
| `f1_score()` | F1 Score |
| `confusion_matrix()` | Confusion Matrix |
| `classification_report()` | Classification summary |
| `mean_absolute_error()` | MAE |
| `mean_squared_error()` | MSE |
| `r2_score()` | R² |

**RMSE in Python:**

```python
rmse = mean_squared_error(y_true, y_pred) ** 0.5
```

## 8. Formula Memory Sheet

```text
CLASSIFICATION

Accuracy    = (TP + TN) / Total

Precision   = TP / (TP + FP)

Recall      = TP / (TP + FN)

Specificity = TN / (TN + FP)

F1 Score    = 2 * (P * R) / (P + R)


REGRESSION

MAE  = Average of |Actual - Predicted|

MSE  = Average of (Actual - Predicted)²

RMSE = √MSE

R²   = 1 - (SSE / SST)

MAPE = (100 / n) * Sum of
       |(Actual - Predicted) / Actual|
```

## 9. ⭐ Top 15 Interview Revision Points

| No. | Question | One-Line Answer |
|---:|---|---|
| 1 | What are Evaluation Metrics? | Measures used to evaluate model performance. |
| 2 | What is Classification? | Predicting categories or classes. |
| 3 | What is Regression? | Predicting continuous numerical values. |
| 4 | What is TP? | Actual positive predicted positive. |
| 5 | What is TN? | Actual negative predicted negative. |
| 6 | What is FP? | Actual negative predicted positive. |
| 7 | What is FN? | Actual positive predicted negative. |
| 8 | What is Accuracy? | Overall prediction correctness. |
| 9 | What is Precision? | Correctness among predicted positives. |
| 10 | What is Recall? | Detection of actual positives. |
| 11 | What is Specificity? | Detection of actual negatives. |
| 12 | What is F1 Score? | Harmonic mean of Precision and Recall. |
| 13 | What is MAE? | Average absolute error. |
| 14 | What is MSE and RMSE? | Average squared error and its square root. |
| 15 | What is R²? | Explained variation relative to the mean baseline. |

## 10. 🧠 Final 30-Second Memory Trick

| Remember This | Meaning |
|---|---|
| Classification | Categories |
| Regression | Numbers |
| TP + TN | Correct predictions |
| FP | False alarm |
| FN | Missed positive |
| Accuracy | Overall correctness |
| Precision | Predicted positives |
| Recall | Actual positives |
| Specificity | Actual negatives |
| F1 | Precision + Recall balance |
| MAE | Absolute |
| MSE | Squared |
| RMSE | Square root |
| R² | Explained variation |
| MAPE | Percentage |

### 🎯 Final Golden Rule

**Classification → Accuracy, Precision, Recall, Specificity, F1**

**Regression → MAE, MSE, RMSE, R², MAPE**

**Always select evaluation metrics based on the type of problem and the cost of incorrect predictions.**

