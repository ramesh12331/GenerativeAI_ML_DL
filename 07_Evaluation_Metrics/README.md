# 📘 CHAPTER 07: EVALUATION METRICS

> 🎯 **Main Goal:** Learn how to measure and evaluate the performance of Machine Learning models using different Evaluation Metrics.

---

## 📌 1. What are Evaluation Metrics?

### Definition

**Evaluation Metrics are mathematical measures used to assess how well a Machine Learning model performs on data.**

They help us understand:
- How many predictions are correct?
- How many predictions are wrong?
- How close are predicted values to actual values?
- Is the model suitable for the real-world problem?

**Important:** A model should be evaluated on unseen test data, not only on training data.

### తెలుగు వివరణ

Evaluation Metrics అనేవి Machine Learning Model ఎంత బాగా పనిచేస్తుందో కొలిచే Mathematical Measures.

వీటి ద్వారా:
- ఎన్ని Predictions సరైనవో తెలుసుకోవచ్చు.
- ఎన్ని Predictions తప్పో తెలుసుకోవచ్చు.
- Model Performance ను అంచనా వేయవచ్చు.
- సరైన Model ను ఎంచుకోవచ్చు.

---

## 📌 2. Types of Evaluation Metrics

Evaluation Metrics are mainly divided into two categories.

| Classification Metrics | Regression Metrics |
|---|---|
| Accuracy | MAE |
| Precision | MSE |
| Recall | RMSE |
| F1 Score | R² Score |
| Confusion Matrix | MAPE |

### Classification

**Classification Metrics evaluate models that predict categories or class labels.**

Examples:
- Spam / Not Spam
- Pass / Fail
- Fraud / Not Fraud

### Regression

**Regression Metrics evaluate models that predict continuous numerical values.**

Examples:
- House Price Prediction
- Salary Prediction
- Sales Prediction

**Remember:**
- Classification → Categories.
- Regression → Numerical Values.

---

## 📌 3. Confusion Matrix

<badge color="success">Most Important Concept</badge>

### Definition

**A Confusion Matrix is a table used to compare actual class labels with predicted class labels.**

It helps us understand correct and incorrect classification predictions.

### Four Important Terms

| Term | Full Form | Meaning |
|---|---|---|
| TP | True Positive | Actual Positive, Predicted Positive |
| TN | True Negative | Actual Negative, Predicted Negative |
| FP | False Positive | Actual Negative, Predicted Positive |
| FN | False Negative | Actual Positive, Predicted Negative |

### Confusion Matrix Structure

| Actual / Predicted | Predicted Positive | Predicted Negative |
|---|---:|---:|
| Actual Positive | TP | FN |
| Actual Negative | FP | TN |

**Remember:**
- TP = Correct Positive.
- TN = Correct Negative.
- FP = False Alarm.
- FN = Missed Positive.

### తెలుగు వివరణ

- **TP:** నిజంగా Positive ఉన్నదాన్ని Positive గా గుర్తించడం.
- **TN:** నిజంగా Negative ఉన్నదాన్ని Negative గా గుర్తించడం.
- **FP:** నిజంగా Negative అయినా Positive అని చెప్పడం.
- **FN:** నిజంగా Positive అయినా Negative అని చెప్పడం.

---

## 📌 4. Manual Confusion Matrix Calculation

Given:

```python
y_true = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0]

y_pred = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0]
```

### Step 1: Compare Actual and Predicted

| Record | Actual | Predicted | Result |
|---:|---:|---:|---|
| 1 | 1 | 1 | TP |
| 2 | 1 | 0 | FN |
| 3 | 1 | 1 | TP |
| 4 | 0 | 0 | TN |
| 5 | 0 | 1 | FP |
| 6 | 0 | 0 | TN |
| 7 | 1 | 1 | TP |
| 8 | 0 | 0 | TN |
| 9 | 1 | 0 | FN |
| 10 | 0 | 0 | TN |

### Step 2: Count Values

- TP = 3
- TN = 4
- FP = 1
- FN = 2

### Step 3: Final Confusion Matrix

| Actual / Predicted | Positive (1) | Negative (0) |
|---|---:|---:|
| Positive (1) | **3 (TP)** | **2 (FN)** |
| Negative (0) | **1 (FP)** | **4 (TN)** |

**Total Records = 10**

---

## 📌 5. Accuracy

### Definition

**Accuracy measures the proportion of total predictions that are correct.**

### ⭐ Formula

$$
\boxed{
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
}
$$

### Manual Calculation

Given:

- TP = 3
- TN = 4
- FP = 1
- FN = 2

$$
Accuracy=\frac{3+4}{3+4+1+2}
$$

$$
=\frac{7}{10}
$$

$$
\boxed{Accuracy=0.70=70\%}
$$

**Interpretation:** The model correctly predicted 70% of the records.

### తెలుగు వివరణ

మొత్తం Predictions లో ఎన్ని Predictions సరైనవో Accuracy తెలియజేస్తుంది.

**గుర్తుంచుకోండి:** Accuracy ఎక్కువగా ఉన్నా Model అన్ని Classes ను సరిగ్గా గుర్తిస్తుందని హామీ లేదు.

---

## 📌 6. Precision

### Definition

**Precision measures how many predicted positive cases are actually positive.**

### ⭐ Formula

$$
\boxed{Precision=\frac{TP}{TP+FP}}
$$

### Manual Calculation

$$
Precision=\frac{3}{3+1}
$$

$$
=\frac{3}{4}
$$

$$
\boxed{Precision=0.75=75\%}
$$

**Interpretation:** Out of all records predicted as Positive, 75% were actually Positive.

### తెలుగు వివరణ

Model Positive అని Predict చేసిన వాటిలో నిజంగా Positive అయినవి ఎన్ని ఉన్నాయో Precision తెలియజేస్తుంది.

**Memory Trick:** Precision = Predicted Positive లో Correct Positive ఎంత?

---

## 📌 7. Recall (Sensitivity)

### Definition

**Recall measures how many actual positive cases are correctly identified by the model.**

### ⭐ Formula

$$
\boxed{Recall=\frac{TP}{TP+FN}}
$$

### Manual Calculation

$$
Recall=\frac{3}{3+2}
$$

$$
=\frac{3}{5}
$$

$$
\boxed{Recall=0.60=60\%}
$$

**Interpretation:** The model identified 60% of all actual positive cases.

### తెలుగు వివరణ

నిజంగా Positive ఉన్న వాటిలో Model ఎన్ని సరైనవిగా గుర్తించిందో Recall తెలియజేస్తుంది.

**Memory Trick:** Recall = Actual Positive లో Correct Positive ఎంత?

---

## 📌 8. Specificity

### Definition

**Specificity measures how many actual negative cases are correctly identified by the model.**

### ⭐ Formula

$$
\boxed{Specificity=\frac{TN}{TN+FP}}
$$

### Manual Calculation

$$
Specificity=\frac{4}{4+1}
$$

$$
\boxed{Specificity=0.80=80\%}
$$

**Interpretation:** The model correctly identified 80% of actual negative cases.

### తెలుగు వివరణ

నిజంగా Negative ఉన్న వాటిలో Model ఎన్ని సరైనవిగా గుర్తించిందో Specificity తెలియజేస్తుంది.

---

## 📌 9. F1 Score

### Definition

**F1 Score is the harmonic mean of Precision and Recall.**

It is useful when we want to balance Precision and Recall.

### ⭐ Formula

$$
\boxed{
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
}
$$

### Manual Calculation

Precision = 0.75

Recall = 0.60

$$
F1=2\times\frac{0.75\times0.60}{0.75+0.60}
$$

$$
=\frac{0.90}{1.35}
$$

$$
\boxed{F1\approx0.667=66.7\%}
$$

**Important:** F1 is high only when both Precision and Recall are reasonably high.

### తెలుగు వివరణ

Precision మరియు Recall రెండింటినీ కలిపి అంచనా వేసే Metric ను F1 Score అంటారు.

**గుర్తుంచుకోండి:** Precision మరియు Recall మధ్య సమతుల్యతను F1 Score తెలియజేస్తుంది.

---

## 📌 10. Classification Metrics – Final Comparison

Using our example:

| Metric | Formula | Result |
|---|---|---:|
| Accuracy | (TP + TN) / Total | 70% |
| Precision | TP / (TP + FP) | 75% |
| Recall | TP / (TP + FN) | 60% |
| Specificity | TN / (TN + FP) | 80% |
| F1 Score | 2PR / (P + R) | 66.7% |

**Important:** The best metric depends on the problem and the cost of different mistakes.

### Which Metric Should We Use?

| Situation | Important Metric |
|---|---|
| Overall correct predictions | Accuracy |
| Avoid false positive predictions | Precision |
| Avoid missing actual positive cases | Recall |
| Balance Precision and Recall | F1 Score |
| Correctly identify negative cases | Specificity |

---

## 📌 11. Regression Evaluation Metrics

Regression models predict continuous numerical values.

Common metrics:

1. MAE
2. MSE
3. RMSE
4. R² Score
5. MAPE

### Given Example

| Record | Actual (Y) | Predicted (Ŷ) |
|---:|---:|---:|
| 1 | 3 | 2.5 |
| 2 | -0.5 | 0 |
| 3 | 2 | 2 |
| 4 | 7 | 8 |

---

## 📌 12. MAE – Mean Absolute Error

### Definition

**MAE measures the average absolute difference between actual and predicted values.**

### ⭐ Formula

$$
\boxed{
MAE=\frac{1}{n}\sum_{i=1}^{n}|Y_i-\hat Y_i|
}
$$

### Manual Calculation

| Actual | Predicted | Absolute Error |
|---:|---:|---:|
| 3 | 2.5 | 0.5 |
| -0.5 | 0 | 0.5 |
| 2 | 2 | 0 |
| 7 | 8 | 1 |

$$
MAE=\frac{0.5+0.5+0+1}{4}
$$

$$
\boxed{MAE=0.5}
$$

**Interpretation:** The average absolute prediction error is 0.5 units.

### తెలుగు వివరణ

MAE అనేది Actual మరియు Predicted Values మధ్య Absolute Errors యొక్క Average.

**ముఖ్యమైన విషయం:** MAE లో Errors ను Square చేయరు. అందువల్ల ఫలితం Target యొక్క అదే Units లో ఉంటుంది.

---

## 📌 13. MSE – Mean Squared Error

### Definition

**MSE measures the average of squared differences between actual and predicted values.**

### ⭐ Formula

$$
\boxed{
MSE=\frac{1}{n}\sum_{i=1}^{n}(Y_i-\hat Y_i)^2
}
$$

### Manual Calculation

| Actual | Predicted | Error | Squared Error |
|---:|---:|---:|---:|
| 3 | 2.5 | 0.5 | 0.25 |
| -0.5 | 0 | -0.5 | 0.25 |
| 2 | 2 | 0 | 0 |
| 7 | 8 | -1 | 1 |

$$
MSE=\frac{0.25+0.25+0+1}{4}
$$

$$
\boxed{MSE=0.375}
$$

**Important:** MSE gives more weight to larger errors because errors are squared.

### తెలుగు వివరణ

MSE అనేది Errors ను Square చేసి వాటి Average ను లెక్కిస్తుంది.

**గుర్తుంచుకోండి:** పెద్ద Errors కు MSE ఎక్కువ Penalty ఇస్తుంది.

---

## 📌 14. RMSE – Root Mean Squared Error

### Definition

**RMSE is the square root of MSE.**

### ⭐ Formula

$$
\boxed{RMSE=\sqrt{MSE}}
$$

### Manual Calculation

$$
RMSE=\sqrt{0.375}
$$

$$
\boxed{RMSE\approx0.6124}
$$

**Important:** RMSE is expressed in the same units as the target variable.

### తెలుగు వివరణ

MSE యొక్క Square Root ను RMSE అంటారు.

**ముఖ్యమైన విషయం:** RMSE Target Variable యొక్క అదే Units లో ఉంటుంది.

---

## 📌 15. R² Score – Coefficient of Determination

### Definition

**R² measures how much of the variation in the target variable is explained by the regression model relative to predicting the target mean.**

### ⭐ Formula

$$
\boxed{R^2=1-\frac{SSE}{SST}}
$$

Where:

- SSE = Sum of Squared Errors.
- SST = Total Sum of Squares.

$$
SSE=\sum(Y_i-\hat Y_i)^2
$$

$$
SST=\sum(Y_i-\bar Y)^2
$$

### Interpretation

| R² Value | Meaning |
|---:|---|
| 1 | Perfect prediction on evaluated data |
| 0 | No improvement over predicting the mean |
| Negative | Worse than predicting the mean |

**Important:** R² is not necessarily a percentage of predictions that are correct. It measures explained variation relative to the mean baseline.

### తెలుగు వివరణ

R² Score అనేది Target Variable లోని Variation లో Model ఎంత భాగాన్ని వివరించగలిగిందో తెలియజేస్తుంది.

- R² = 1 అంటే Perfect Fit.
- R² = 0 అంటే Mean Prediction తో పోలిస్తే మెరుగుదల లేదు.
- R² Negative అయితే Mean Prediction కంటే Model పనితీరు తక్కువ.

---

## 📌 16. MAPE – Mean Absolute Percentage Error

### Definition

**MAPE measures the average absolute prediction error as a percentage of actual values.**

### ⭐ Formula

$$
\boxed{
MAPE=\frac{100}{n}\sum_{i=1}^{n}
\left|\frac{Y_i-\hat Y_i}{Y_i}\right|
}
$$

**Important limitation:** MAPE is undefined when an actual value is zero and can become very large when actual values are close to zero.

### తెలుగు వివరణ

MAPE అనేది Prediction Error ను Percentage రూపంలో తెలియజేస్తుంది.

**జాగ్రత్త:** Actual Value సున్నా అయినప్పుడు MAPE ను లెక్కించడం సాధ్యం కాదు.

---

## 📌 17. Classification vs Regression Metrics

| Classification | Regression |
|---|---|
| Accuracy | MAE |
| Precision | MSE |
| Recall | RMSE |
| F1 Score | R² |
| Specificity | MAPE |
| Confusion Matrix | Residual Analysis |

**Remember:**
- Classification → Correct class prediction.
- Regression → Numerical prediction error.

---

## 📌 18. Python Implementation – Classification Metrics

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Actual values
y_true = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0]

# Predicted values
y_pred = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0]

# Calculate metrics
print("Accuracy:", accuracy_score(y_true, y_pred))

print("Precision:", precision_score(y_true, y_pred))

print("Recall:", recall_score(y_true, y_pred))

print("F1 Score:", f1_score(y_true, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("Classification Report:")
print(classification_report(y_true, y_pred))
```

### Expected Results

```text
Accuracy: 0.7
Precision: 0.75
Recall: 0.6
F1 Score: 0.6667

Confusion Matrix:
[[4 1]
 [2 3]]
```

**Note:** Scikit-learn's confusion matrix uses rows for actual classes and columns for predicted classes, ordered as labels `[0, 1]` by default.

---

## 📌 19. Python Implementation – Regression Metrics

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Actual values
y_true = [3, -0.5, 2, 7]

# Predicted values
y_pred = [2.5, 0, 2, 8]

# MAE
mae = mean_absolute_error(y_true, y_pred)

# MSE
mse = mean_squared_error(y_true, y_pred)

# RMSE
rmse = mse ** 0.5

# R2
r2 = r2_score(y_true, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
```

### Expected Output

```text
MAE: 0.5
MSE: 0.375
RMSE: 0.6124
R2 Score: 0.9486
```

---

## 📌 20. Important Scikit-learn Functions

| Function | Purpose |
|---|---|
| `accuracy_score()` | Calculates Accuracy |
| `precision_score()` | Calculates Precision |
| `recall_score()` | Calculates Recall |
| `f1_score()` | Calculates F1 Score |
| `confusion_matrix()` | Creates Confusion Matrix |
| `classification_report()` | Displays classification metrics |
| `mean_absolute_error()` | Calculates MAE |
| `mean_squared_error()` | Calculates MSE |
| `r2_score()` | Calculates R² |

---

## 📌 21. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Using Accuracy alone on imbalanced data | Check Precision, Recall and F1 |
| Confusing Precision and Recall | Precision uses predicted positives; Recall uses actual positives |
| Thinking lower MSE is always better across different target scales | Compare on the same target scale and dataset |
| Thinking R² is accuracy | R² measures explained variation |
| Ignoring false negatives | Check Recall |
| Ignoring false positives | Check Precision |
| Using test data to tune models repeatedly | Use validation or cross-validation |
| Using MAPE when actual values are zero | Choose another suitable metric |

---

## 📌 22. Interview Questions

### Beginner Level

**Q1. What are Evaluation Metrics?**

Answer: Mathematical measures used to evaluate Machine Learning model performance.

**Q2. What is Accuracy?**

Answer: The proportion of correct predictions among all predictions.

**Q3. What is Precision?**

Answer: The proportion of predicted positive cases that are actually positive.

**Q4. What is Recall?**

Answer: The proportion of actual positive cases correctly identified.

**Q5. What is F1 Score?**

Answer: The harmonic mean of Precision and Recall.

### Intermediate Level

**Q6. What is a Confusion Matrix?**

Answer: A table comparing actual and predicted class labels.

**Q7. What is the difference between MAE and MSE?**

Answer: MAE averages absolute errors, whereas MSE averages squared errors.

**Q8. What is RMSE?**

Answer: The square root of MSE.

### Scenario-Based

**Q9. In a disease screening model, missing a positive case is costly. Which metric is important?**

Answer: Recall is especially important because it measures how many actual positive cases are identified.

**Q10. In spam detection, incorrectly marking important emails as spam is costly. Which metric matters?**

Answer: Precision is important because it measures how many predicted spam emails are actually spam.

---

## 📌 23. Practice Questions

### Conceptual Questions

1. What are Evaluation Metrics?
2. What is the difference between Classification and Regression Metrics?
3. Explain TP, TN, FP and FN.
4. What is Accuracy?
5. Explain Precision and Recall.
6. What is F1 Score?
7. What is the difference between MAE and MSE?
8. What is R² Score?

### Manual Calculation

Use:

- TP = 40
- TN = 50
- FP = 10
- FN = 20

Calculate:

1. Accuracy.
2. Precision.
3. Recall.
4. Specificity.
5. F1 Score.

### Regression Calculation

Given:

| Actual | Predicted |
|---:|---:|
| 10 | 12 |
| 20 | 18 |
| 30 | 27 |
| 40 | 43 |

Calculate:

1. Absolute Errors.
2. MAE.
3. Squared Errors.
4. MSE.
5. RMSE.

### Python Practice

1. Calculate Classification Metrics.
2. Generate a Confusion Matrix.
3. Calculate MAE.
4. Calculate MSE.
5. Calculate RMSE.
6. Calculate R².
7. Compare Classification and Regression Metrics.

### Mini Project

**Machine Learning Model Evaluation Dashboard**

Tasks:

1. Train a Classification model.
2. Calculate Accuracy, Precision, Recall and F1.
3. Generate a Confusion Matrix.
4. Train a Regression model.
5. Calculate MAE, MSE and RMSE.
6. Calculate R².
7. Compare model performance.
8. Explain which metrics are most important for each problem.

---

## 📌 24. Quick Revision Cheat Sheet

| Metric | What It Measures |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Correctness of predicted positives |
| Recall | Detection of actual positives |
| Specificity | Detection of actual negatives |
| F1 Score | Balance between Precision and Recall |
| MAE | Average absolute error |
| MSE | Average squared error |
| RMSE | Square root of MSE |
| R² | Explained variation |
| MAPE | Average absolute percentage error |

### ⭐ Top 10 Important Points

1. **Evaluation Metrics measure model performance.**
2. **Classification predicts categories.**
3. **Regression predicts numerical values.**
4. **Confusion Matrix contains TP, TN, FP and FN.**
5. **Accuracy measures overall correctness.**
6. **Precision measures predicted positive correctness.**
7. **Recall measures actual positive detection.**
8. **F1 balances Precision and Recall.**
9. **MAE, MSE and RMSE measure regression errors.**
10. **R² measures explained variation relative to the mean baseline.**

---

## 📌 25. Important Formulas – Final Revision

### Classification Metrics

**Accuracy**

$$
\boxed{Accuracy=\frac{TP+TN}{TP+TN+FP+FN}}
$$

**Precision**

$$
\boxed{Precision=\frac{TP}{TP+FP}}
$$

**Recall**

$$
\boxed{Recall=\frac{TP}{TP+FN}}
$$

**Specificity**

$$
\boxed{Specificity=\frac{TN}{TN+FP}}
$$

**F1 Score**

$$
\boxed{
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
}
$$

### Regression Metrics

**MAE**

$$
\boxed{
MAE=\frac{1}{n}\sum|Y_i-\hat Y_i|
}
$$

**MSE**

$$
\boxed{
MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2
}
$$

**RMSE**

$$
\boxed{RMSE=\sqrt{MSE}}
$$

**R²**

$$
\boxed{R^2=1-\frac{SSE}{SST}}
$$

**MAPE**

$$
\boxed{
MAPE=\frac{100}{n}\sum
\left|\frac{Y_i-\hat Y_i}{Y_i}\right|
}
$$

---

## 📌 26. Learning Resources

- [Scikit-learn Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn Accuracy Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html)
- [Scikit-learn F1 Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [StatQuest YouTube Channel](https://www.youtube.com/@statquest)

---

## 📌 27. Self-Assessment Checklist

- [ ] I understand Evaluation Metrics.
- [ ] I know Classification and Regression Metrics.
- [ ] I understand Confusion Matrix.
- [ ] I can identify TP, TN, FP and FN.
- [ ] I can calculate Accuracy.
- [ ] I can calculate Precision.
- [ ] I can calculate Recall.
- [ ] I can calculate Specificity.
- [ ] I can calculate F1 Score.
- [ ] I can calculate MAE.
- [ ] I can calculate MSE.
- [ ] I can calculate RMSE.
- [ ] I understand R².
- [ ] I can implement metrics using Scikit-learn.

---

## 🎯 FINAL MEMORY TRICK

**CLASSIFICATION = ACCURACY + PRECISION + RECALL + F1**

**REGRESSION = MAE + MSE + RMSE + R²**

- **TP:** Correct Positive.
- **TN:** Correct Negative.
- **FP:** False Alarm.
- **FN:** Missed Positive.
- **Precision:** Predicted Positive లో Correct Positive ఎంత?
- **Recall:** Actual Positive లో Correct Positive ఎంత?
- **F1:** Precision మరియు Recall మధ్య సమతుల్యత.
- **MAE:** Average Absolute Error.
- **MSE:** Average Squared Error.
- **RMSE:** Square Root of MSE.
- **R²:** Explained Variation.

### 🧠 One-Sentence Summary

**Evaluation Metrics help us measure Machine Learning model performance by comparing actual values with predicted values and selecting suitable metrics for classification or regression problems.**

### NEXT CHAPTER

**CHAPTER 08 – F1 SCORE IN CLASSIFICATION MODELS**