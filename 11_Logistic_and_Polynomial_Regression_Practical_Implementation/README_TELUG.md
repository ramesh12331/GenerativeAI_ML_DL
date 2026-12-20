

# 📘 అధ్యాయం 11: Logistic Regression మరియు Polynomial Regression – Practical Implementation

## 🎯 ఈ అధ్యాయంలో నేర్చుకునేవి

### Logistic Regression

- Classification Dataset తయారు చేయడం.
- Train-Test Split చేయడం.
- Pipeline ద్వారా Feature Scaling చేయడం.
- Logistic Regression Model Train చేయడం.
- Class Labels మరియు Probabilities Predict చేయడం.
- Confusion Matrix మరియు Evaluation Metrics ఉపయోగించడం.
- Model Performance ను Graph లో చూపించడం.
- కొత్త Data పై Prediction చేయడం.

### Polynomial Regression

- Nonlinear Regression Dataset తయారు చేయడం.
- Polynomial Features తయారు చేయడం.
- Polynomial Regression Model Train చేయడం.
- Numerical Values Predict చేయడం.
- MAE, MSE, RMSE, R² ఉపయోగించి Evaluate చేయడం.
- Actual మరియు Predicted Values ను Graph లో చూపించడం.
- Linear మరియు Polynomial Regression ను పోల్చడం.

---

# PART A: LOGISTIC REGRESSION – PRACTICAL IMPLEMENTATION

## 1. Logistic Regression అంటే ఏమిటి?

**నిర్వచనం:** Logistic Regression అనేది Supervised Machine Learning Classification Algorithm. ఇది ఒక Observation ఏ Class కు చెందినదో Probability రూపంలో అంచనా వేస్తుంది.

దాని పేరులో Regression ఉన్నప్పటికీ, సాధారణంగా Classification సమస్యలను పరిష్కరించడానికి ఉపయోగిస్తారు.

### నిజ జీవిత ఉదాహరణలు

| సమస్య | Prediction |
|---|---|
| Email Detection | Spam / Not Spam |
| Customer Prediction | కొనుగోలు చేస్తారా / చేయరా |
| Disease Prediction | Positive / Negative |
| Loan Approval | Approved / Rejected |
| Employee Prediction | ఉద్యోగం వదులుతారా / కొనసాగిస్తారా |

### ముఖ్యమైన Concepts

| Concept | అర్థం |
|---|---|
| X | Input Features |
| y | Target Class |
| Sigmoid | Score ను Probability గా మారుస్తుంది |
| Threshold | Probability ను Class గా మారుస్తుంది |
| `fit()` | Model Train చేస్తుంది |
| `predict()` | Class Labels Predict చేస్తుంది |
| `predict_proba()` | Class Probabilities Predict చేస్తుంది |

### Mathematical Formula

మొదట Linear Score లెక్కిస్తాము:

$$
z=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n
$$

తర్వాత Sigmoid Function ఉపయోగిస్తాము:

$$
P(y=1|X)=\frac{1}{1+e^{-z}}
$$

Threshold 0.5 అయితే Classification Rule:

$$
\hat y =
\begin{cases}
1 & P(y=1|X)\geq 0.5\\
0 & P(y=1|X)<0.5
\end{cases}
$$

**ముఖ్యమైన విషయం:** అవసరాన్ని బట్టి Threshold మార్చవచ్చు. 0.5 అనేది సాధారణంగా ఉపయోగించే Default మాత్రమే.

---

## 2. Logistic Regression – Project 1

<badge color="info">Binary Classification</badge>

**Project:** Breast Cancer Classification

**లక్ష్యం:** Numerical Features ఉపయోగించి Tumor Malignant లేదా Benign అని Predict చేయడం.

Dataset: Scikit-learn Breast Cancer Dataset.

### Step 1: Libraries Import చేయండి

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
```

### Step 2: Dataset Load చేయండి

```python
data = load_breast_cancer()

X = data.data
y = data.target

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("Feature Names:")
print(data.feature_names)

print("Target Names:")
print(data.target_names)
```

### Expected Output

```text
Features Shape: (569, 30)
Target Shape: (569,)
Target Names:
['malignant' 'benign']
```

**వివరణ:**

- 569 = మొత్తం Observations.
- 30 = Input Features.
- Target = రెండు Classes.
- Class 0 = Malignant.
- Class 1 = Benign.

### Step 3: DataFrame గా మార్చండి

```python
df = pd.DataFrame(
    X,
    columns=data.feature_names
)

df["target"] = y

print(df.head())
```

### Step 4: Dataset ను పరిశీలించండి

```python
print("Dataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())
```

### Step 5: Features మరియు Target వేరు చేయండి

```python
X = df.drop("target", axis=1)

y = df["target"]
```

గుర్తుంచుకోండి:

- X లో Input Features ఉంటాయి.
- y లో Output Class ఉంటుంది.

### Step 6: Dataset Split చేయండి

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
```

Expected Shapes:

```text
Training Shape: (455, 30)
Testing Shape: (114, 30)
```

**`stratify=y` ఎందుకు ఉపయోగిస్తాము?**

Training మరియు Testing Dataset లలో Class Proportions సుమారుగా ఒకే విధంగా ఉండేందుకు ఇది సహాయపడుతుంది.

### Step 7: Feature Scaling మరియు Model Creation

Logistic Regression లో Features వేర్వేరు Numerical Ranges లో ఉన్నప్పుడు Feature Scaling ఉపయోగపడుతుంది.

Data Leakage నివారించడానికి Pipeline ఉపయోగిద్దాం.

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)
```

**Pipeline ఎందుకు ఉపయోగిస్తాము?**

- StandardScaler Training Data నుంచే Scaling Parameters నేర్చుకుంటుంది.
- Training Features ను Transform చేస్తుంది.
- Logistic Regression Scaled Data తో Train అవుతుంది.
- Test Data ను Training Scaling Parameters తోనే Transform చేస్తాము.
- Test Data సమాచారం Training లోకి వెళ్లకుండా నిరోధిస్తుంది.

### Step 8: Model Train చేయండి

```python
model.fit(X_train, y_train)
```

**`fit()` లోపల ఏమి జరుగుతుంది?**

1. StandardScaler Training Features యొక్క Mean మరియు Standard Deviation నేర్చుకుంటుంది.
2. Training Features Transform అవుతాయి.
3. Logistic Regression Model Coefficients నేర్చుకుంటుంది.
4. Model Predictions కు సిద్ధమవుతుంది.

### Step 9: Class Labels Predict చేయండి

```python
y_pred = model.predict(X_test)

print("Predictions:")
print(y_pred)
```

`predict()` 0, 1 వంటి Class Labels ను ఇస్తుంది.

### Step 10: Probabilities Predict చేయండి

```python
y_prob = model.predict_proba(X_test)

print("Probabilities:")
print(y_prob[:5])
```

ఉదాహరణకు:

```text
[[0.95 0.05]
 [0.10 0.90]
 [0.80 0.20]]
```

ప్రతి Row లో Model Classes క్రమానికి అనుగుణంగా Probabilities ఉంటాయి.

Class Order తెలుసుకోవడానికి:

```python
print(model.named_steps["logisticregression"].classes_)
```

### Step 11: Model Evaluate చేయండి

#### Accuracy

```python
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
```

Formula:

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

#### Precision

```python
precision = precision_score(y_test, y_pred)

print("Precision:", precision)
```

$$
Precision=\frac{TP}{TP+FP}
$$

#### Recall

```python
recall = recall_score(y_test, y_pred)

print("Recall:", recall)
```

$$
Recall=\frac{TP}{TP+FN}
$$

#### F1 Score

```python
f1 = f1_score(y_test, y_pred)

print("F1 Score:", f1)
```

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

#### ROC-AUC

```python
auc = roc_auc_score(y_test, y_prob[:, 1])

print("ROC-AUC:", auc)
```

**ముఖ్యమైన విషయం:** ROC-AUC లెక్కించడానికి Probability Scores లేదా Decision Scores ఉపయోగించాలి. Final Class Labels మాత్రమే సరిపోవు.

### Step 12: Confusion Matrix

```python
cm = confusion_matrix(y_test, y_pred)

print(cm)
```

Graph రూపంలో చూపించండి:

```python
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=data.target_names
)

plt.title("Logistic Regression Confusion Matrix")
plt.show()
```

### Step 13: Classification Report

```python
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))
```

ఈ Report లో:

- Precision
- Recall
- F1 Score
- Support

వంటి వివరాలు వస్తాయి.

### Step 14: ROC Curve Graph

```python
RocCurveDisplay.from_estimator(
    model,
    X_test,
    y_test
)

plt.title("Logistic Regression ROC Curve")
plt.show()
```

### Step 15: కొత్త Observation పై Prediction

```python
new_patient = X_test.iloc[[0]]

prediction = model.predict(new_patient)

probability = model.predict_proba(new_patient)

print("Predicted Class:", prediction)
print("Class Probabilities:", probability)

print("Class Names:", data.target_names)
```

**ముఖ్యమైన విషయం:** ఇది నేర్చుకోవడానికి ఉపయోగించే ఉదాహరణ మాత్రమే. వైద్య నిర్ధారణ కోసం ఉపయోగించకూడదు. నిజమైన వైద్య వినియోగానికి సరైన Validation మరియు వైద్య నిపుణుల పర్యవేక్షణ అవసరం.

---

## 3. Logistic Regression – Complete Workflow

```text
Load Dataset
     |
     v
Explore Dataset
     |
     v
Separate X and y
     |
     v
Train-Test Split
     |
     v
Feature Scaling
     |
     v
Train Logistic Regression
     |
     v
Predict Class Labels
     |
     v
Predict Probabilities
     |
     v
Evaluate Model
     |
     v
Confusion Matrix / ROC-AUC
     |
     v
New Prediction
```

---

# PART B: POLYNOMIAL REGRESSION – PRACTICAL IMPLEMENTATION

## 4. Polynomial Regression అంటే ఏమిటి?

**నిర్వచనం:** Polynomial Regression అనేది Input Features నుంచి Polynomial Features తయారు చేసి, వాటిని Linear Regression తో ఉపయోగించి వక్రరేఖ సంబంధాన్ని అంచనా వేసే Regression పద్ధతి.

### ప్రధాన Formula

Degree 2:

$$
\hat Y=b_0+b_1X+b_2X^2
$$

Degree 3:

$$
\hat Y=b_0+b_1X+b_2X^2+b_3X^3
$$

### ముఖ్యమైన పదాలు

| Term | అర్థం |
|---|---|
| Polynomial Degree | X యొక్క అత్యధిక Power |
| Polynomial Features | తయారు చేసిన Powers మరియు Interactions |
| Intercept | స్థిరమైన విలువ |
| Coefficient | Model నేర్చుకున్న Weight |
| Underfitting | Model చాలా సరళంగా ఉండటం |
| Overfitting | Model Noise ను కూడా నేర్చుకోవడం |
| Residual | Actual Value − Predicted Value |

---

## 5. Polynomial Regression – Project 2

<badge color="info">Regression</badge>

**Project:** వక్రరేఖ Numerical Relationship ను Predict చేయడం.

ఈ Formula ను అనుసరించే Dataset తయారు చేద్దాం:

$$
Y=3X^2+2X+5
$$

### Step 1: Libraries Import చేయండి

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
```

### Step 2: Dataset తయారు చేయండి

```python
np.random.seed(42)

X = np.linspace(-5, 5, 100).reshape(-1, 1)

y = 3 * X[:, 0]**2 + 2 * X[:, 0] + 5

noise = np.random.normal(0, 5, 100)

y = y + noise

print("X Shape:", X.shape)
print("Y Shape:", y.shape)
```

### Step 3: Original Dataset Graph

```python
plt.scatter(X, y)

plt.xlabel("X")
plt.ylabel("Y")

plt.title("Original Nonlinear Dataset")

plt.grid()
plt.show()
```

**Observation:** ఈ Dataset Straight Line లాగా కాకుండా వక్రరేఖ Pattern ను అనుసరిస్తుంది.

### Step 4: Dataset Split చేయండి

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
```

### Step 5: Polynomial Regression Model తయారు చేయండి

Degree 2 ఉపయోగిద్దాం.

```python
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
```

### Step 6: Model Train చేయండి

```python
model.fit(X_train, y_train)
```

### Step 7: Predictions తీసుకోండి

```python
y_pred = model.predict(X_test)

print("Actual Values:")
print(y_test[:5])

print("Predicted Values:")
print(y_pred[:5])
```

### Step 8: Model Evaluate చేయండి

#### Mean Absolute Error (MAE)

```python
mae = mean_absolute_error(y_test, y_pred)

print("MAE:", mae)
```

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
$$

**అర్థం:** Actual మరియు Predicted Values మధ్య Absolute Difference యొక్క సగటు.

#### Mean Squared Error (MSE)

```python
mse = mean_squared_error(y_test, y_pred)

print("MSE:", mse)
```

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

**అర్థం:** Prediction Errors యొక్క Square Values సగటు.

#### Root Mean Squared Error (RMSE)

```python
rmse = np.sqrt(mse)

print("RMSE:", rmse)
```

$$
RMSE=\sqrt{MSE}
$$

**అర్థం:** MSE యొక్క Square Root. ఇది Target యొక్క Unit లోనే ఉంటుంది.

#### R² Score

```python
r2 = r2_score(y_test, y_pred)

print("R2 Score:", r2)
```

$$
R^2=1-\frac{SS_{res}}{SS_{tot}}
$$

**అర్థం:** Mean Baseline Model తో పోలిస్తే, Target లోని Variation ను Model ఎంతవరకు వివరిస్తుందో సూచిస్తుంది.

### Step 9: Polynomial Regression Graph

```python
X_curve = np.linspace(
    X.min(),
    X.max(),
    200
).reshape(-1, 1)

y_curve = model.predict(X_curve)

plt.scatter(
    X_train,
    y_train,
    label="Training Data"
)

plt.scatter(
    X_test,
    y_test,
    label="Testing Data"
)

plt.plot(
    X_curve,
    y_curve,
    label="Polynomial Regression"
)

plt.xlabel("X")
plt.ylabel("Y")

plt.title("Polynomial Regression")

plt.legend()
plt.grid()
plt.show()
```

### Step 10: కొత్త Value కోసం Prediction

```python
new_data = np.array([[6]])

prediction = model.predict(new_data)

print("Prediction for X=6:", prediction)
```

**గుర్తుంచుకోండి:** Training X Values -5 నుండి 5 వరకు ఉన్నాయి. X = 6 అనేది ఆ పరిధికి బయట ఉండటంతో ఇది Extrapolation అవుతుంది. ఇలాంటి Predictions నమ్మదగినవి కాకపోవచ్చు.

---

## 6. Linear Regression మరియు Polynomial Regression పోలిక

రెండు Models ను ఒకే Training మరియు Testing Split పై Train చేద్దాం.

### Linear Regression

```python
linear_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)

linear_r2 = r2_score(y_test, linear_pred)

print("Linear Regression R2:", linear_r2)
```

### Polynomial Regression

```python
poly_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    LinearRegression()
)

poly_model.fit(X_train, y_train)

poly_pred = poly_model.predict(X_test)

poly_r2 = r2_score(y_test, poly_pred)

print("Polynomial Regression R2:", poly_r2)
```

### Comparison Table

| Model | Feature Structure | ఈ Dataset పై ఆశించే ప్రవర్తన |
|---|---|---|
| Linear Regression | X | వక్రరేఖ Pattern ను పూర్తిగా పట్టుకోలేకపోవచ్చు |
| Polynomial Regression | X మరియు X² | Quadratic Relationship ను పట్టుకోగలదు |

**Polynomial Regression ఎప్పుడూ మెరుగైన పనితీరు ఇస్తుందని అనుకోకూడదు.** Validation Performance ఆధారంగా పోల్చి, కొత్త Data పై ఎలా పనిచేస్తుందో చూడాలి.

---

## 7. Formula to Code Mapping

| Mathematical Concept | Python Code |
|---|---|
| Linear Score | `b0 + b1 * X` |
| Sigmoid | `1 / (1 + np.exp(-z))` |
| Logistic Regression | `LogisticRegression()` |
| Class Prediction | `model.predict()` |
| Class Probability | `model.predict_proba()` |
| Polynomial Features | `PolynomialFeatures()` |
| Linear Regression | `LinearRegression()` |
| MAE | `mean_absolute_error()` |
| MSE | `mean_squared_error()` |
| RMSE | `np.sqrt(mse)` |
| R² | `r2_score()` |
| ROC-AUC | `roc_auc_score()` |

---

## 8. Logistic Regression vs Polynomial Regression

| Comparison | Logistic Regression | Polynomial Regression |
|---|---|---|
| ప్రధాన పని | Classification | Regression |
| Output | Class / Probability | నిరంతర Numerical Value |
| సాధారణ Formula | Sigmoid | Polynomial Equation |
| Target | Class Label | Numeric Value |
| ఉదాహరణ | Spam Detection | వక్రరేఖ Price Prediction |
| Evaluation | Accuracy, Precision, Recall, F1, AUC | MAE, MSE, RMSE, R² |

---

## 9. Common Mistakes

| తప్పు | సరైన అవగాహన |
|---|---|
| ROC-AUC కోసం `predict()` ఉపయోగించడం | `predict_proba()` లేదా Decision Scores ఉపయోగించాలి |
| Train-Test Split కు ముందు Scaling చేయడం | Training Data పైనే Scaling Fit చేయాలి |
| Class Order పట్టించుకోకపోవడం | Model యొక్క `classes_` చూడాలి |
| Accuracy ఒక్కటే ఉపయోగించడం | ఇతర Classification Metrics కూడా చూడాలి |
| Probability ను ఖచ్చితమైన ఫలితంగా భావించడం | అది Model అంచనా మాత్రమే |
| Polynomial Degree చాలా ఎక్కువగా ఉపయోగించడం | Overfitting రావచ్చు |
| Training Data పైనే Evaluation చేయడం | Unseen Data పై Evaluate చేయాలి |
| Test Data ఆధారంగా పదేపదే Model ఎంచుకోవడం | Validation లేదా Cross Validation ఉపయోగించాలి |
| Extrapolation పట్టించుకోకపోవడం | Training Range బయట Predictions నమ్మదగినవి కాకపోవచ్చు |

---

## 10. Interview Questions

### Beginner

1. Regression మరియు Classification మధ్య తేడా ఏమిటి?
2. Logistic Regression ను Classification కోసం ఎందుకు ఉపయోగిస్తారు?
3. Sigmoid Function అంటే ఏమిటి?
4. Polynomial Regression అంటే ఏమిటి?
5. Polynomial Degree అంటే ఏమిటి?

### Intermediate

6. Logistic Regression కోసం Feature Scaling ఎందుకు ఉపయోగిస్తారు?
7. `predict_proba()` ఉపయోగం ఏమిటి?
8. Pipeline ఎందుకు ఉపయోగిస్తాము?
9. MAE, MSE, RMSE మధ్య తేడా ఏమిటి?
10. Polynomial Degree ఎక్కువైతే Overfitting ఎందుకు రావచ్చు?

### Scenario-based

11. Logistic Regression Model కు Accuracy ఎక్కువగా ఉన్నా Recall తక్కువగా ఉంది. మీరు ఏమి పరిశీలిస్తారు?
12. Linear Regression Model వక్రరేఖ Dataset ను సరిగ్గా అంచనా వేయలేకపోతే ఏమి ప్రయత్నిస్తారు?
13. Training Score ఎక్కువగా ఉండి Testing Score తక్కువగా ఉంటే ఏమి జరుగుతుండవచ్చు?

---

## 11. Practice Questions

### Conceptual

1. Logistic Regression పూర్తి Workflow వివరించండి.
2. `stratify=y` ఎందుకు ఉపయోగిస్తాము?
3. Training Data పైనే Scaling Fit చేయడం ఎందుకు ముఖ్యం?
4. Polynomial Regression వివరించండి.

### Manual Calculations

5. Probability = 0.75, Threshold = 0.5 అయితే ఏ Class Predict అవుతుంది?
6. Actual = 100, Predicted = 90 అయితే Residual లెక్కించండి.
7. \(Y=3X^2+2X+5\) అయితే X = 2 వద్ద Y ఎంత?

### Python Coding

8. Breast Cancer Dataset ఉపయోగించి Logistic Regression Train చేయండి.
9. `predict_proba()` ఉపయోగించి Class Probabilities లెక్కించండి.
10. Confusion Matrix Graph గీయండి.
11. Degree 2 Polynomial Regression అమలు చేయండి.
12. R² ఉపయోగించి Linear మరియు Polynomial Regression పోల్చండి.

### Mini Project

**Project: Customer Purchase Prediction and Sales Trend Prediction**

Part A – Customer Purchase Classification:

1. Customer Dataset తయారు చేయండి.
2. Logistic Regression Train చేయండి.
3. Purchase Probabilities Predict చేయండి.
4. Precision, Recall, F1, ROC-AUC లెక్కించండి.

Part B – Sales Trend Regression:

1. వక్రరేఖ Pattern ఉన్న Numerical Dataset తయారు చేయండి.
2. Linear Regression Train చేయండి.
3. Polynomial Regression Train చేయండి.
4. MAE, RMSE, R² పోల్చండి.
5. Predictions ను Graph లో చూపించండి.

---

## 12. Quick Revision Cheat Sheet

### Logistic Regression

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Task | Classification |
| Output | Class Probability |
| Formula | Sigmoid |
| `fit()` | Train |
| `predict()` | Class Label |
| `predict_proba()` | Class Probability |
| Scaling | StandardScaler |
| Pipeline | సురక్షితమైన Preprocessing Workflow |
| Accuracy | మొత్తం సరైన Predictions |
| Precision | Positive Predictions లో సరైనవి |
| Recall | Actual Positives లో గుర్తించినవి |
| F1 | Precision-Recall సమతుల్యత |
| ROC-AUC | Ranking సామర్థ్యం |

### Polynomial Regression

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Task | Regression |
| Output | నిరంతర Numerical Value |
| Degree 1 | X |
| Degree 2 | X మరియు X² |
| Degree 3 | X, X², X³ |
| Feature Generation | PolynomialFeatures |
| MAE | Absolute Error సగటు |
| MSE | Squared Error సగటు |
| RMSE | MSE యొక్క Square Root |
| R² | Mean Baseline తో పోల్చిన Explained Variation |

### 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **Logistic Regression = Classification.**
- **Polynomial Regression = వక్రరేఖ Numerical Prediction.**
- **Sigmoid = Binary Probability.**
- **predict() = Class లేదా Numerical Prediction.**
- **predict_proba() = Probability.**
- **StandardScaler = Feature Scaling.**
- **Pipeline = Preprocessing + Model.**
- **MAE = Absolute Error.**
- **MSE = Squared Error.**
- **RMSE = MSE యొక్క Square Root.**
- **R² = Mean Baseline తో పోల్చిన Explained Variation.**

### ఐదు ముఖ్యమైన విషయాలు

1. **Logistic Regression Class Probabilities ను Predict చేస్తుంది.**
2. **ROC-AUC కోసం `predict_proba()` ఉపయోగించాలి.**
3. **Pipeline ద్వారా Preprocessing Data Leakage ను నివారించవచ్చు.**
4. **Polynomial Regression లో X², X³ వంటి కొత్త Features తయారవుతాయి.**
5. **Models ను ఎప్పుడూ Unseen Data పై Evaluate చేయాలి.**

---

## 13. Learning Resources

### Logistic Regression

- [Scikit-learn – Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Scikit-learn – Breast Cancer Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
- [Scikit-learn – Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

### Polynomial Regression

- [Scikit-learn – PolynomialFeatures](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
- [Scikit-learn – LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Scikit-learn – Regression Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)

---

## 14. Self-Assessment

Chapter 12 కి వెళ్లే ముందు ఈ అంశాలు వచ్చాయో లేదో పరీక్షించుకోండి:

- [ ] Classification Dataset Load చేసి పరిశీలించగలను.
- [ ] X మరియు y వేరు చేయగలను.
- [ ] Train-Test Split చేయగలను.
- [ ] Stratification వివరించగలను.
- [ ] Pipeline తయారు చేయగలను.
- [ ] Logistic Regression Train చేయగలను.
- [ ] Class Labels మరియు Probabilities Predict చేయగలను.
- [ ] Accuracy, Precision, Recall, F1, ROC-AUC లెక్కించగలను.
- [ ] Confusion Matrix మరియు ROC Curve గీయగలను.
- [ ] Polynomial Features తయారు చేయగలను.
- [ ] Polynomial Regression Train చేయగలను.
- [ ] MAE, MSE, RMSE, R² లెక్కించగలను.
- [ ] Linear మరియు Polynomial Regression పోల్చగలను.
- [ ] Data Leakage మరియు Overfitting వివరించగలను.

### 🎯 మీ అవగాహనను పరీక్షించుకోండి

1. ROC-AUC కోసం `predict()` బదులుగా `predict_proba()` ఎందుకు ఉపయోగిస్తాము?
2. `StandardScaler()` ను Pipeline లో ఎందుకు ఉంచుతాము?
3. Logistic Regression మరియు Polynomial Regression మధ్య ప్రధాన తేడా ఏమిటి?

**తదుపరి అధ్యాయం: Chapter 12 – K-Nearest Neighbors (KNN).**

