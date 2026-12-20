# 📘 అధ్యాయం 07: EVALUATION METRICS

> 🎯 **ప్రధాన లక్ష్యం:** Machine Learning Model పనితీరును వివిధ Evaluation Metrics ద్వారా ఎలా కొలవాలో నేర్చుకోవడం.

---

## 📌 1. Evaluation Metrics అంటే ఏమిటి?

### నిర్వచనం

**Evaluation Metrics అనేవి Machine Learning Model ఎంత బాగా పనిచేస్తుందో అంచనా వేయడానికి ఉపయోగించే Mathematical Measures.**

వీటి ద్వారా:
- ఎన్ని Predictions సరైనవో తెలుసుకోవచ్చు.
- ఎన్ని Predictions తప్పో తెలుసుకోవచ్చు.
- Actual మరియు Predicted Values మధ్య తేడా తెలుసుకోవచ్చు.
- Model Performance ను అంచనా వేయవచ్చు.

**ముఖ్యమైన విషయం:** Training Data తో పాటు Model ను చూడని Test Data పై కూడా Evaluation చేయాలి.

## 📌 2. Evaluation Metrics రకాలు

Evaluation Metrics ప్రధానంగా రెండు రకాలు.

| Classification Metrics | Regression Metrics |
|---|---|
| Accuracy | MAE |
| Precision | MSE |
| Recall | RMSE |
| F1 Score | R² Score |
| Confusion Matrix | MAPE |

### Classification

**Categories లేదా Class Labels ను Predict చేసే Models ను అంచనా వేయడానికి Classification Metrics ఉపయోగిస్తాము.**

ఉదాహరణలు:
- Spam / Not Spam
- Pass / Fail
- Fraud / Not Fraud

### Regression

**Continuous Numerical Values ను Predict చేసే Models ను అంచనా వేయడానికి Regression Metrics ఉపయోగిస్తాము.**

ఉదాహరణలు:
- House Price Prediction
- Salary Prediction
- Sales Prediction

**గుర్తుంచుకోండి:**
- Classification = Categories.
- Regression = Numerical Values.

## 📌 3. Confusion Matrix

### నిర్వచనం

**Actual Class Labels మరియు Predicted Class Labels ను పోల్చి చూపించే Table ను Confusion Matrix అంటారు.**

### నాలుగు ముఖ్యమైన పదాలు

| Term | Full Form | అర్థం |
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

**గుర్తుంచుకోండి:**
- TP = సరైన Positive.
- TN = సరైన Negative.
- FP = తప్పుడు హెచ్చరిక.
- FN = గుర్తించకుండా మిస్ అయిన Positive.

## 📌 4. Manual Confusion Matrix Calculation

ఇచ్చినవి:

```python
y_true = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0]

y_pred = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0]
```

### Step 1: Actual మరియు Predicted పోల్చండి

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

### Step 2: Count చేయండి

- TP = 3
- TN = 4
- FP = 1
- FN = 2

### Step 3: Final Confusion Matrix

| Actual / Predicted | Positive (1) | Negative (0) |
|---|---:|---:|
| Positive (1) | **3 (TP)** | **2 (FN)** |
| Negative (0) | **1 (FP)** | **4 (TN)** |

**మొత్తం Records = 10**

## 📌 5. Accuracy

### నిర్వచనం

**మొత్తం Predictions లో సరైన Predictions శాతాన్ని Accuracy అంటారు.**

### ⭐ Formula

$$
\boxed{
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
}
$$

### Manual Calculation

TP = 3, TN = 4, FP = 1, FN = 2.

$$
Accuracy=\frac{3+4}{3+4+1+2}
$$

$$
=\frac{7}{10}
$$

$$
\boxed{Accuracy=70\%}
$$

**వివరణ:** Model మొత్తం Records లో 70% Predictions సరిగ్గా చేసింది.

## 📌 6. Precision

### నిర్వచనం

**Model Positive అని Predict చేసిన వాటిలో నిజంగా Positive అయిన వాటి శాతాన్ని Precision అంటారు.**

### ⭐ Formula

$$
\boxed{Precision=\frac{TP}{TP+FP}}
$$

### Calculation

$$
Precision=\frac{3}{3+1}
$$

$$
=\frac{3}{4}
$$

$$
\boxed{Precision=75\%}
$$

**వివరణ:** Model Positive అని Predict చేసిన వాటిలో 75% నిజంగా Positive.

**Memory Trick:** Predicted Positive లో Correct Positive ఎంత?

## 📌 7. Recall (Sensitivity)

### నిర్వచనం

**నిజంగా Positive ఉన్న వాటిలో Model సరిగ్గా గుర్తించిన వాటి శాతాన్ని Recall అంటారు.**

### ⭐ Formula

$$
\boxed{Recall=\frac{TP}{TP+FN}}
$$

### Calculation

$$
Recall=\frac{3}{3+2}
$$

$$
=\frac{3}{5}
$$

$$
\boxed{Recall=60\%}
$$

**వివరణ:** నిజంగా Positive ఉన్న వాటిలో Model 60% ను సరిగ్గా గుర్తించింది.

**Memory Trick:** Actual Positive లో Correct Positive ఎంత?

## 📌 8. Specificity

### నిర్వచనం

**నిజంగా Negative ఉన్న వాటిలో Model సరిగ్గా గుర్తించిన వాటి శాతాన్ని Specificity అంటారు.**

### ⭐ Formula

$$
\boxed{Specificity=\frac{TN}{TN+FP}}
$$

### Calculation

$$
Specificity=\frac{4}{4+1}
$$

$$
\boxed{Specificity=80\%}
$$

**వివరణ:** నిజంగా Negative ఉన్న వాటిలో Model 80% ను సరిగ్గా గుర్తించింది.

## 📌 9. F1 Score

### నిర్వచనం

**Precision మరియు Recall యొక్క Harmonic Mean ను F1 Score అంటారు.**

### ⭐ Formula

$$
\boxed{
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
}
$$

### Calculation

Precision = 0.75

Recall = 0.60

$$
F1=2\times\frac{0.75\times0.60}{0.75+0.60}
$$

$$
=\frac{0.90}{1.35}
$$

$$
\boxed{F1\approx66.7\%}
$$

**ముఖ్యమైన విషయం:** Precision మరియు Recall రెండూ మెరుగ్గా ఉన్నప్పుడు F1 Score కూడా మెరుగ్గా ఉంటుంది.

## 📌 10. Classification Metrics – Comparison

| Metric | Formula | Result |
|---|---|---:|
| Accuracy | (TP + TN) / Total | 70% |
| Precision | TP / (TP + FP) | 75% |
| Recall | TP / (TP + FN) | 60% |
| Specificity | TN / (TN + FP) | 80% |
| F1 Score | 2PR / (P + R) | 66.7% |

### ఏ సందర్భంలో ఏ Metric ఉపయోగించాలి?

| Situation | ముఖ్యమైన Metric |
|---|---|
| మొత్తం సరైన Predictions | Accuracy |
| False Positives తగ్గించాలి | Precision |
| Positive Cases మిస్ కాకూడదు | Recall |
| Precision మరియు Recall సమతుల్యత | F1 Score |
| Negative Cases సరిగ్గా గుర్తించాలి | Specificity |

## 📌 11. Regression Evaluation Metrics

Regression Models Numerical Values ను Predict చేస్తాయి.

ముఖ్యమైన Metrics:

1. MAE
2. MSE
3. RMSE
4. R² Score
5. MAPE

### Dataset

| Record | Actual | Predicted |
|---:|---:|---:|
| 1 | 3 | 2.5 |
| 2 | -0.5 | 0 |
| 3 | 2 | 2 |
| 4 | 7 | 8 |

## 📌 12. MAE – Mean Absolute Error

### నిర్వచనం

**Actual మరియు Predicted Values మధ్య Absolute Errors యొక్క Average ను MAE అంటారు.**

### ⭐ Formula

$$
\boxed{
MAE=\frac{1}{n}\sum|Y_i-\hat Y_i|
}
$$

### Calculation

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

**వివరణ:** సగటు Absolute Prediction Error 0.5 Units.

## 📌 13. MSE – Mean Squared Error

### నిర్వచనం

**Actual మరియు Predicted Values మధ్య Squared Errors యొక్క Average ను MSE అంటారు.**

### ⭐ Formula

$$
\boxed{
MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2
}
$$

### Calculation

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

**ముఖ్యమైన విషయం:** Errors ను Square చేయడం వల్ల పెద్ద Errors కు ఎక్కువ Penalty వస్తుంది.

## 📌 14. RMSE – Root Mean Squared Error

### నిర్వచనం

**MSE యొక్క Square Root ను RMSE అంటారు.**

### ⭐ Formula

$$
\boxed{RMSE=\sqrt{MSE}}
$$

### Calculation

$$
RMSE=\sqrt{0.375}
$$

$$
\boxed{RMSE\approx0.6124}
$$

**ముఖ్యమైన విషయం:** RMSE అనేది Target Variable యొక్క అదే Units లో ఉంటుంది.

## 📌 15. R² Score – Coefficient of Determination

### నిర్వచనం

**Target Variable లోని Variation లో Model ఎంత భాగాన్ని వివరించగలిగిందో R² Score తెలియజేస్తుంది.**

### ⭐ Formula

$$
\boxed{R^2=1-\frac{SSE}{SST}}
$$

ఇక్కడ:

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
| 1 | Perfect Prediction |
| 0 | Mean Prediction కంటే మెరుగుదల లేదు |
| Negative | Mean Prediction కంటే Model పనితీరు తక్కువ |

**ముఖ్యమైన విషయం:** R² అనేది Accuracy Percentage కాదు. ఇది Target Variation లో Model వివరించే భాగాన్ని తెలియజేస్తుంది.

## 📌 16. MAPE – Mean Absolute Percentage Error

### నిర్వచనం

**Actual Values తో పోలిస్తే Prediction Errors యొక్క Average Percentage ను MAPE అంటారు.**

### ⭐ Formula

$$
\boxed{
MAPE=\frac{100}{n}\sum
\left|\frac{Y_i-\hat Y_i}{Y_i}\right|
}
$$

**జాగ్రత్త:** Actual Value Zero అయినప్పుడు MAPE నిర్వచించబడదు. Zero కు దగ్గరగా ఉన్న Values ఉన్నప్పుడు కూడా ఇది చాలా పెద్దదిగా మారవచ్చు.

## 📌 17. Classification vs Regression Metrics

| Classification | Regression |
|---|---|
| Accuracy | MAE |
| Precision | MSE |
| Recall | RMSE |
| F1 Score | R² |
| Specificity | MAPE |
| Confusion Matrix | Residual Analysis |

**గుర్తుంచుకోండి:**
- Classification = Class Prediction.
- Regression = Numerical Prediction.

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

y_true = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0]

y_pred = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0]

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

**గమనిక:** Scikit-learn Confusion Matrix లో Rows Actual Classes ను, Columns Predicted Classes ను సూచిస్తాయి. Default గా Labels `[0, 1]` క్రమంలో ఉంటాయి.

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

## 📌 20. Important Scikit-learn Functions

| Function | ఉపయోగం |
|---|---|
| `accuracy_score()` | Accuracy |
| `precision_score()` | Precision |
| `recall_score()` | Recall |
| `f1_score()` | F1 Score |
| `confusion_matrix()` | Confusion Matrix |
| `classification_report()` | Classification Metrics |
| `mean_absolute_error()` | MAE |
| `mean_squared_error()` | MSE |
| `r2_score()` | R² |

## 📌 21. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Accuracy ఒక్కటే ఉపయోగించడం | Precision, Recall, F1 కూడా చూడాలి |
| Precision మరియు Recall కలపడం | రెండింటి అర్థాలు వేరు |
| వేర్వేరు Target Scales పై MSE పోల్చడం | ఒకే Scale మరియు Dataset పై పోల్చాలి |
| R² ను Accuracy అనుకోవడం | R² Variation ను వివరిస్తుంది |
| False Negatives పట్టించుకోకపోవడం | Recall చూడాలి |
| False Positives పట్టించుకోకపోవడం | Precision చూడాలి |
| Test Data తో Model Tune చేయడం | Validation లేదా Cross-Validation ఉపయోగించాలి |
| Actual Value Zero ఉన్నప్పుడు MAPE ఉపయోగించడం | మరో Metric ఎంచుకోవాలి |

## 📌 22. Interview Questions

### Beginner Level

**Q1. Evaluation Metrics అంటే ఏమిటి?**

Answer: Machine Learning Model Performance ను అంచనా వేయడానికి ఉపయోగించే Mathematical Measures.

**Q2. Accuracy అంటే ఏమిటి?**

Answer: మొత్తం Predictions లో సరైన Predictions యొక్క నిష్పత్తి.

**Q3. Precision అంటే ఏమిటి?**

Answer: Positive అని Predict చేసిన వాటిలో నిజమైన Positive యొక్క నిష్పత్తి.

**Q4. Recall అంటే ఏమిటి?**

Answer: నిజమైన Positive Cases లో సరిగ్గా గుర్తించిన వాటి నిష్పత్తి.

**Q5. F1 Score అంటే ఏమిటి?**

Answer: Precision మరియు Recall యొక్క Harmonic Mean.

### Intermediate Level

**Q6. Confusion Matrix అంటే ఏమిటి?**

Answer: Actual మరియు Predicted Class Labels ను పోల్చే Table.

**Q7. MAE మరియు MSE మధ్య తేడా ఏమిటి?**

Answer: MAE Absolute Errors Average ను లెక్కిస్తుంది. MSE Squared Errors Average ను లెక్కిస్తుంది.

**Q8. RMSE అంటే ఏమిటి?**

Answer: MSE యొక్క Square Root.

### Scenario-Based

**Q9. Disease Screening లో Positive Case మిస్ అయితే ప్రమాదం ఎక్కువ. ఏ Metric ముఖ్యమైనది?**

Answer: Recall ముఖ్యమైనది. ఎందుకంటే నిజమైన Positive Cases లో ఎన్ని గుర్తించామో ఇది తెలియజేస్తుంది.

**Q10. Spam Detection లో ముఖ్యమైన Emails Spam గా గుర్తించబడకూడదు. ఏ Metric ముఖ్యమైనది?**

Answer: Precision ముఖ్యమైనది. ఎందుకంటే Spam అని Predict చేసిన Emails లో నిజంగా Spam అయినవి ఎన్ని ఉన్నాయో ఇది తెలియజేస్తుంది.

## 📌 23. Practice Questions

### Conceptual Questions

1. Evaluation Metrics అంటే ఏమిటి?
2. Classification మరియు Regression Metrics మధ్య తేడా ఏమిటి?
3. TP, TN, FP, FN వివరించండి.
4. Accuracy అంటే ఏమిటి?
5. Precision మరియు Recall వివరించండి.
6. F1 Score అంటే ఏమిటి?
7. MAE మరియు MSE మధ్య తేడా ఏమిటి?
8. R² Score అంటే ఏమిటి?

### Manual Calculation

ఇచ్చినవి:

- TP = 40
- TN = 50
- FP = 10
- FN = 20

లెక్కించండి:

1. Accuracy.
2. Precision.
3. Recall.
4. Specificity.
5. F1 Score.

### Regression Calculation

| Actual | Predicted |
|---:|---:|
| 10 | 12 |
| 20 | 18 |
| 30 | 27 |
| 40 | 43 |

లెక్కించండి:

1. Absolute Errors.
2. MAE.
3. Squared Errors.
4. MSE.
5. RMSE.

### Python Practice

1. Classification Metrics లెక్కించండి.
2. Confusion Matrix తయారు చేయండి.
3. MAE లెక్కించండి.
4. MSE లెక్కించండి.
5. RMSE లెక్కించండి.
6. R² లెక్కించండి.
7. Classification మరియు Regression Metrics పోల్చండి.

### Mini Project

**Machine Learning Model Evaluation Dashboard**

Tasks:

1. Classification Model Train చేయండి.
2. Accuracy, Precision, Recall, F1 లెక్కించండి.
3. Confusion Matrix తయారు చేయండి.
4. Regression Model Train చేయండి.
5. MAE, MSE, RMSE లెక్కించండి.
6. R² లెక్కించండి.
7. Model Performance పోల్చండి.
8. ప్రతి Problem కు ఏ Metric ముఖ్యమో వివరించండి.

## 📌 24. Quick Revision Cheat Sheet

| Metric | ఏమి కొలుస్తుంది? |
|---|---|
| Accuracy | మొత్తం సరైన Predictions |
| Precision | Predicted Positive లో సరైనవి |
| Recall | Actual Positive లో గుర్తించినవి |
| Specificity | Actual Negative లో గుర్తించినవి |
| F1 Score | Precision మరియు Recall సమతుల్యత |
| MAE | Average Absolute Error |
| MSE | Average Squared Error |
| RMSE | MSE యొక్క Square Root |
| R² | Explained Variation |
| MAPE | Average Percentage Error |

### ⭐ ముఖ్యమైన 10 పాయింట్లు

1. **Evaluation Metrics Model Performance ను కొలుస్తాయి.**
2. **Classification Categories ను Predict చేస్తుంది.**
3. **Regression Numerical Values ను Predict చేస్తుంది.**
4. **Confusion Matrix లో TP, TN, FP, FN ఉంటాయి.**
5. **Accuracy మొత్తం సరైన Predictions ను కొలుస్తుంది.**
6. **Precision Predicted Positive యొక్క Correctness ను కొలుస్తుంది.**
7. **Recall Actual Positive ను ఎంతవరకు గుర్తించామో తెలియజేస్తుంది.**
8. **F1 Precision మరియు Recall మధ్య సమతుల్యతను కొలుస్తుంది.**
9. **MAE, MSE, RMSE Regression Errors ను కొలుస్తాయి.**
10. **R² Model వివరించే Variation ను తెలియజేస్తుంది.**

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
\boxed{MAE=\frac{1}{n}\sum|Y_i-\hat Y_i|}
$$

**MSE**

$$
\boxed{MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2}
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

## 🎯 FINAL MEMORY TRICK

**CLASSIFICATION = ACCURACY + PRECISION + RECALL + F1**

**REGRESSION = MAE + MSE + RMSE + R²**

- **TP:** సరైన Positive.
- **TN:** సరైన Negative.
- **FP:** తప్పుడు హెచ్చరిక.
- **FN:** మిస్ అయిన Positive.
- **Precision:** Predicted Positive లో సరైనవి.
- **Recall:** Actual Positive లో గుర్తించినవి.
- **F1:** Precision మరియు Recall సమతుల్యత.
- **MAE:** Average Absolute Error.
- **MSE:** Average Squared Error.
- **RMSE:** MSE యొక్క Square Root.
- **R²:** Explained Variation.

### ఒక వాక్యంలో సారాంశం

**Evaluation Metrics అనేవి Actual మరియు Predicted Values ను పోల్చి Classification లేదా Regression Model పనితీరును అంచనా వేయడానికి ఉపయోగించే Measures.**

### తదుపరి అధ్యాయం

**CHAPTER 08 – F1 SCORE IN CLASSIFICATION MODELS**