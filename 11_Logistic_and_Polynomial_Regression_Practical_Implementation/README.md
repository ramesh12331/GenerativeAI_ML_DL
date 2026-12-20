

# 📘 Chapter 11: Logistic Regression and Polynomial Regression – Practical Implementation

## 🎯 Learning Objectives

By completing this chapter, you will learn:

### Logistic Regression
- Prepare a classification dataset.
- Perform train-test splitting.
- Apply feature scaling using a Pipeline.
- Train a Logistic Regression model.
- Predict class labels and probabilities.
- Evaluate using a confusion matrix and classification metrics.
- Visualize model performance.
- Predict new observations.

### Polynomial Regression
- Prepare a nonlinear regression dataset.
- Generate polynomial features.
- Train a Polynomial Regression model.
- Predict continuous values.
- Evaluate using MAE, MSE, RMSE, and R².
- Visualize actual and predicted relationships.
- Compare Linear Regression and Polynomial Regression.

---

# PART A: LOGISTIC REGRESSION – PRACTICAL IMPLEMENTATION

## 1. What is Logistic Regression?

**Definition:** Logistic Regression is a supervised Machine Learning classification algorithm that estimates the probability of an observation belonging to a class.

Although its name contains "Regression", it is commonly used for Classification.

### Real-world examples

| Problem | Prediction |
|---|---|
| Email detection | Spam / Not Spam |
| Customer prediction | Will Buy / Will Not Buy |
| Disease prediction | Positive / Negative |
| Loan approval | Approved / Rejected |
| Employee prediction | Leave / Stay |

### Important concepts

| Concept | Meaning |
|---|---|
| X | Input features |
| y | Target class |
| Sigmoid | Converts a score into a probability |
| Threshold | Converts probability into a class |
| `fit()` | Trains the model |
| `predict()` | Predicts class labels |
| `predict_proba()` | Predicts class probabilities |

### Mathematical formula

First, calculate the linear score:

$$
z=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n
$$

Then apply the Sigmoid function:

$$
P(y=1|X)=\frac{1}{1+e^{-z}}
$$

Classification rule using threshold 0.5:

$$
\hat y =
\begin{cases}
1 & P(y=1|X)\geq 0.5\\
0 & P(y=1|X)<0.5
\end{cases}
$$

**Important:** The threshold can be changed according to the application. A threshold of 0.5 is only a common default.

---

## 2. Logistic Regression – Project 1

<badge color="info">Binary Classification</badge>

**Project:** Breast Cancer Classification

**Goal:** Predict whether a tumor is malignant or benign using numerical features.

Dataset: Scikit-learn Breast Cancer dataset.

### Step 1: Import libraries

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

### Step 2: Load the dataset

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

### Expected output

```text
Features Shape: (569, 30)
Target Shape: (569,)
Target Names:
['malignant' 'benign']
```

**Understanding:**

- 569 = Total observations.
- 30 = Input features.
- Target = Two classes.
- Class 0 = Malignant.
- Class 1 = Benign.

### Step 3: Convert into a DataFrame

```python
df = pd.DataFrame(
    X,
    columns=data.feature_names
)

df["target"] = y

print(df.head())
```

### Step 4: Explore the dataset

```python
print("Dataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())
```

### Step 5: Separate features and target

```python
X = df.drop("target", axis=1)

y = df["target"]
```

Remember:

- X contains input features.
- y contains the output class.

### Step 6: Split the dataset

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

Expected shapes:

```text
Training Shape: (455, 30)
Testing Shape: (114, 30)
```

**Why `stratify=y`?**

It helps preserve approximately the same class proportions in training and testing datasets.

### Step 7: Feature scaling and model creation

Logistic Regression can benefit from feature scaling, particularly when features have different numerical ranges.

Use a Pipeline to prevent data leakage.

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)
```

**Why Pipeline?**

- StandardScaler learns scaling parameters from training data.
- Logistic Regression learns from scaled training features.
- Test data is transformed using the training scaling parameters.
- This prevents information leakage from the test set.

### Step 8: Train the model

```python
model.fit(X_train, y_train)
```

**What happens inside `fit()`?**

1. StandardScaler learns the training feature means and standard deviations.
2. Training features are transformed.
3. Logistic Regression learns model coefficients.
4. The trained model becomes ready for predictions.

### Step 9: Predict class labels

```python
y_pred = model.predict(X_test)

print("Predictions:")
print(y_pred)
```

`predict()` returns class labels such as 0 and 1.

### Step 10: Predict probabilities

```python
y_prob = model.predict_proba(X_test)

print("Probabilities:")
print(y_prob[:5])
```

Example structure:

```text
[[0.95 0.05]
 [0.10 0.90]
 [0.80 0.20]]
```

Each row contains probabilities for the classes in the model's class order.

Check class order:

```python
print(model.named_steps["logisticregression"].classes_)
```

### Step 11: Evaluate the model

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

**Important:** ROC-AUC uses probability scores or decision scores, not just predicted class labels.

### Step 12: Confusion Matrix

```python
cm = confusion_matrix(y_test, y_pred)

print(cm)
```

Visualize:

```python
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=data.target_names
)

plt.title("Logistic Regression Confusion Matrix")
plt.show()
```

### Step 13: Classification report

```python
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))
```

It displays:

- Precision
- Recall
- F1 Score
- Support

### Step 14: Plot ROC Curve

```python
RocCurveDisplay.from_estimator(
    model,
    X_test,
    y_test
)

plt.title("Logistic Regression ROC Curve")
plt.show()
```

### Step 15: Predict a new observation

```python
new_patient = X_test.iloc[[0]]

prediction = model.predict(new_patient)

probability = model.predict_proba(new_patient)

print("Predicted Class:", prediction)
print("Class Probabilities:", probability)

print("Class Names:", data.target_names)
```

**Important:** This example is for educational practice, not clinical diagnosis. Real medical use requires appropriate validation and professional oversight.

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

## 4. What is Polynomial Regression?

**Definition:** Polynomial Regression is a regression technique that creates polynomial features from input variables and uses Linear Regression to model a curved relationship.

### Main formula

Degree 2:

$$
\hat Y=b_0+b_1X+b_2X^2
$$

Degree 3:

$$
\hat Y=b_0+b_1X+b_2X^2+b_3X^3
$$

### Important terminology

| Term | Meaning |
|---|---|
| Polynomial degree | Highest power of X |
| Polynomial features | Generated powers and interactions |
| Intercept | Constant term |
| Coefficient | Learned model weight |
| Underfitting | Model is too simple |
| Overfitting | Model learns noise |
| Residual | Actual value minus predicted value |

---

## 5. Polynomial Regression – Project 2

<badge color="info">Regression</badge>

**Project:** Predict a curved numerical relationship.

We will create a small dataset following:

$$
Y=3X^2+2X+5
$$

### Step 1: Import libraries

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

### Step 2: Create dataset

```python
np.random.seed(42)

X = np.linspace(-5, 5, 100).reshape(-1, 1)

y = 3 * X[:, 0]**2 + 2 * X[:, 0] + 5

noise = np.random.normal(0, 5, 100)

y = y + noise

print("X Shape:", X.shape)
print("Y Shape:", y.shape)
```

### Step 3: Visualize original data

```python
plt.scatter(X, y)

plt.xlabel("X")
plt.ylabel("Y")

plt.title("Original Nonlinear Dataset")

plt.grid()
plt.show()
```

**Observation:** The data follows a curved pattern rather than a straight line.

### Step 4: Split the dataset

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

### Step 5: Create Polynomial Regression model

We will use degree 2.

```python
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
```

### Step 6: Train the model

```python
model.fit(X_train, y_train)
```

### Step 7: Predict

```python
y_pred = model.predict(X_test)

print("Actual Values:")
print(y_test[:5])

print("Predicted Values:")
print(y_pred[:5])
```

### Step 8: Evaluate the model

#### Mean Absolute Error (MAE)

```python
mae = mean_absolute_error(y_test, y_pred)

print("MAE:", mae)
```

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
$$

**Meaning:** Average absolute difference between actual and predicted values.

#### Mean Squared Error (MSE)

```python
mse = mean_squared_error(y_test, y_pred)

print("MSE:", mse)
```

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

**Meaning:** Average squared prediction error.

#### Root Mean Squared Error (RMSE)

```python
rmse = np.sqrt(mse)

print("RMSE:", rmse)
```

$$
RMSE=\sqrt{MSE}
$$

**Meaning:** Square root of MSE, expressed in the same unit as the target.

#### R² Score

```python
r2 = r2_score(y_test, y_pred)

print("R2 Score:", r2)
```

$$
R^2=1-\frac{SS_{res}}{SS_{tot}}
$$

**Meaning:** Measures how much variation in the target is explained by the model relative to a mean-baseline model.

### Step 9: Visualize the Polynomial Regression model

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

### Step 10: Predict a new value

```python
new_data = np.array([[6]])

prediction = model.predict(new_data)

print("Prediction for X=6:", prediction)
```

**Remember:** This prediction is an extrapolation because the training X values range from -5 to 5. Predictions outside the observed range can be unreliable.

---

## 6. Compare Linear Regression and Polynomial Regression

We can train both models using the same training and testing split.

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

### Comparison table

| Model | Feature structure | Expected behavior on this dataset |
|---|---|---|
| Linear Regression | X | May underfit the curved pattern |
| Polynomial Regression | X and X² | Can capture the quadratic relationship |

**Do not assume Polynomial Regression always performs better.** Compare validation performance and check whether the model generalizes to unseen data.

---

## 7. Formula-to-Code Mapping

| Mathematical concept | Python code |
|---|---|
| Linear score | `b0 + b1 * X` |
| Sigmoid | `1 / (1 + np.exp(-z))` |
| Logistic Regression | `LogisticRegression()` |
| Class prediction | `model.predict()` |
| Class probability | `model.predict_proba()` |
| Polynomial features | `PolynomialFeatures()` |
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
| Main task | Classification | Regression |
| Output | Class / Probability | Continuous numerical value |
| Common formula | Sigmoid | Polynomial equation |
| Target | Class label | Numeric value |
| Example | Spam detection | Curved price prediction |
| Evaluation | Accuracy, Precision, Recall, F1, AUC | MAE, MSE, RMSE, R² |

---

## 9. Common Mistakes

| Mistake | Correct understanding |
|---|---|
| Using `predict()` for ROC-AUC | Use `predict_proba()` or decision scores |
| Scaling before train-test split | Fit scaling only on training data |
| Ignoring class order | Check the model's `classes_` |
| Using Accuracy alone | Examine other classification metrics |
| Treating probability as a guaranteed outcome | Probability is a model estimate |
| Using a very high polynomial degree | Can cause overfitting |
| Evaluating only training data | Evaluate unseen data |
| Selecting a model based on test data repeatedly | Use validation or cross-validation |
| Ignoring extrapolation | Predictions outside training range may be unreliable |

---

## 10. Interview Questions

### Beginner

1. What is the difference between Regression and Classification?
2. Why is Logistic Regression used for Classification?
3. What is the Sigmoid function?
4. What is Polynomial Regression?
5. What does polynomial degree mean?

### Intermediate

6. Why do we scale features for Logistic Regression?
7. What is the purpose of `predict_proba()`?
8. Why do we use a Pipeline?
9. What is the difference between MAE, MSE, and RMSE?
10. Why can a high polynomial degree cause overfitting?

### Scenario-based

11. Your Logistic Regression model has high Accuracy but poor Recall. What should you investigate?
12. Your Linear Regression model cannot capture a curved dataset. What can you try?
13. Your training score is high but testing score is low. What could be happening?

---

## 11. Practice Questions

### Conceptual

1. Explain the complete Logistic Regression workflow.
2. Why do we use `stratify=y`?
3. Why should scaling be fitted only on training data?
4. Explain Polynomial Regression.

### Manual calculations

5. If probability = 0.75 and threshold = 0.5, what class is predicted?
6. If actual = 100 and predicted = 90, calculate the residual.
7. For \(Y=3X^2+2X+5\), calculate Y when X = 2.

### Python coding

8. Train Logistic Regression using the Breast Cancer dataset.
9. Generate class probabilities using `predict_proba()`.
10. Plot a Confusion Matrix.
11. Implement degree-2 Polynomial Regression.
12. Compare Linear and Polynomial Regression using R².

### Mini Project

**Project: Customer Purchase Prediction and Sales Trend Prediction**

Part A – Customer Purchase Classification:

1. Prepare a customer dataset.
2. Train Logistic Regression.
3. Predict purchase probabilities.
4. Evaluate Precision, Recall, F1, and ROC-AUC.

Part B – Sales Trend Regression:

1. Prepare a numerical dataset with a curved trend.
2. Train Linear Regression.
3. Train Polynomial Regression.
4. Compare MAE, RMSE, and R².
5. Visualize the model predictions.

---

## 12. Quick Revision Cheat Sheet

### Logistic Regression

| Concept | Remember |
|---|---|
| Task | Classification |
| Output | Class probability |
| Formula | Sigmoid |
| `fit()` | Train |
| `predict()` | Class label |
| `predict_proba()` | Class probability |
| Scaling | StandardScaler |
| Pipeline | Safe preprocessing workflow |
| Accuracy | Overall correctness |
| Precision | Positive prediction correctness |
| Recall | Actual positive coverage |
| F1 | Precision-Recall balance |
| ROC-AUC | Ranking ability |

### Polynomial Regression

| Concept | Remember |
|---|---|
| Task | Regression |
| Output | Continuous value |
| Degree 1 | X |
| Degree 2 | X and X² |
| Degree 3 | X, X², X³ |
| Feature generation | PolynomialFeatures |
| MAE | Average absolute error |
| MSE | Average squared error |
| RMSE | Square root of MSE |
| R² | Explained variation relative to a mean baseline |

### 🧠 Memory Tricks

- **Logistic Regression = Classification.**
- **Polynomial Regression = Curved numerical prediction.**
- **Sigmoid = Binary probability.**
- **predict() = Class or numerical prediction.**
- **predict_proba() = Probability.**
- **StandardScaler = Feature scaling.**
- **Pipeline = Preprocessing + Model.**
- **MAE = Absolute error.**
- **MSE = Squared error.**
- **RMSE = Square root of MSE.**
- **R² = Explained variation relative to baseline.**

### Five Important Takeaways

1. **Logistic Regression predicts class probabilities.**
2. **Use `predict_proba()` when calculating ROC-AUC.**
3. **Pipelines help prevent preprocessing data leakage.**
4. **Polynomial Regression creates additional features such as X² and X³.**
5. **Always evaluate models using unseen data.**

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

Before moving to Chapter 12:

- [ ] Load and explore a classification dataset.
- [ ] Separate X and y.
- [ ] Perform train-test splitting.
- [ ] Explain stratification.
- [ ] Build a Pipeline.
- [ ] Train Logistic Regression.
- [ ] Predict class labels and probabilities.
- [ ] Calculate Accuracy, Precision, Recall, F1, and ROC-AUC.
- [ ] Plot a Confusion Matrix and ROC Curve.
- [ ] Generate Polynomial Features.
- [ ] Train Polynomial Regression.
- [ ] Calculate MAE, MSE, RMSE, and R².
- [ ] Compare Linear and Polynomial Regression.
- [ ] Explain data leakage and overfitting.

### 🎯 Three Questions to Test Your Understanding

1. Why do we use `predict_proba()` instead of `predict()` for ROC-AUC?
2. Why is `StandardScaler()` placed inside a Pipeline?
3. What is the difference between Logistic Regression and Polynomial Regression?

**Next Chapter: Chapter 12 – K-Nearest Neighbors (KNN).**

