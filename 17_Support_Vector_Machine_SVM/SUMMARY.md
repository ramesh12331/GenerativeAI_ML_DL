# 📘 Chapter 17: SVM – Complete Final Revision Table

## 1. Important Definitions

| Concept | Simple Meaning | Memory Trick |
|---|---|---|
| SVM | Supervised algorithm that finds a maximum-margin boundary | Best separation |
| Hyperplane | Decision boundary | Separating line/plane |
| Margin | Distance between margin boundaries | Safety gap |
| Support Vectors | Points closest to the decision boundary | Boundary supporters |
| Hard Margin | Does not allow training classification errors | Strict |
| Soft Margin | Allows some classification errors | Flexible |
| Kernel Trick | Helps model non-linear relationships | Non-linear solution |
| Hinge Loss | Measures classification margin violations | Penalty |
| Gamma | Controls influence range in applicable kernels | Influence range |
| C | Controls error-versus-margin trade-off | Error tolerance |
| SVC | Support Vector Classification | Categories |
| SVR | Support Vector Regression | Numbers |

---

## 2. Important SVM Formulas

| No. | Formula Name | Formula | Purpose |
|---:|---|---|---|
| 1 | Hyperplane | `wᵀx + b = 0` | Represents the decision boundary |
| 2 | Decision Function | `f(x) = wᵀx + b` | Calculates the decision score |
| 3 | Positive Margin Boundary | `wᵀx + b = +1` | Represents one margin boundary |
| 4 | Negative Margin Boundary | `wᵀx + b = -1` | Represents the other margin boundary |
| 5 | Margin Width | `2 / ||w||` | Calculates the distance between margin boundaries |
| 6 | Hinge Loss | `max(0, 1 - y × f(x))` | Measures classification margin violations |
| 7 | RBF Kernel | `exp(-γ × ||x - x'||²)` | Measures similarity between two points |
| 8 | Standardization | `(x - μ) / σ` | Scales features |
| 9 | Min-Max Scaling | `(x - Xmin) / (Xmax - Xmin)` | Scales values, usually between 0 and 1 |
| 10 | Soft-Margin Objective | `(1/2)||w||² + C × Σ max(0, 1 - yᵢf(xᵢ))` | Balances margin width and classification violations |

### Formula Symbols

| Symbol | Meaning |
|---|---|
| `w` | Weight vector |
| `x` | Input feature vector |
| `b` | Bias |
| `f(x)` | Decision score |
| `y` | Actual class label (+1 or -1) |
| `||w||` | Magnitude (norm) of weight vector |
| `γ` | Gamma parameter |
| `C` | Regularization parameter |
| `μ` | Mean |
| `σ` | Standard deviation |
| `Σ` | Summation |
| `exp()` | Exponential function |

### Formula Explanations

**1. Hyperplane**

```text
wᵀx + b = 0
```

Represents the decision boundary that separates classes.

**2. Decision Function**

```text
f(x) = wᵀx + b
```

- If `f(x) > 0`, predict class +1.
- If `f(x) < 0`, predict class -1.
- If `f(x) = 0`, the point lies on the decision boundary.

**3. Margin Width**

```text
Margin = 2 / ||w||
```

Represents the total distance between the two margin boundaries in canonical linear SVM.

**4. Hinge Loss**

```text
L = max(0, 1 - y × f(x))
```

- Loss = 0: Correct classification with sufficient margin.
- Loss = 0.5: Correct classification but insufficient margin.
- Loss = 2: Incorrect classification in the example.

**5. RBF Kernel**

```text
K(x, x') = exp(-γ × ||x - x'||²)
```

Measures similarity between two points. Gamma controls how quickly similarity decreases as distance increases.

**6. Standardization**

```text
z = (x - μ) / σ
```

Converts features into standardized values using their mean and standard deviation.

**7. Soft-Margin Objective**

```text
Minimize:

(1/2) × ||w||²
+
C × Σ max(0, 1 - yᵢf(xᵢ))
```

- First term: Encourages a wider margin.
- Second term: Penalizes margin violations.
- C: Controls the trade-off between margin width and classification errors.

---

## 3. Hinge Loss – Quick Calculation

Formula:

```text
L = max(0, 1 - y × f(x))
```

| Actual Label (y) | Decision Score f(x) | Calculation | Loss |
|---:|---:|---|---:|
| +1 | 2 | max(0, 1 - 1×2) | 0 |
| +1 | 0.5 | max(0, 1 - 1×0.5) | 0.5 |
| +1 | -1 | max(0, 1 - 1×(-1)) | 2 |

**Remember:** The larger the margin violation, the larger the hinge loss.

---

## 4. Hard Margin vs Soft Margin

| Hard Margin | Soft Margin |
|---|---|
| No training classification errors allowed | Some training violations allowed |
| Requires linearly separable data | Handles overlapping data |
| Sensitive to outliers | More flexible |
| Strict separation | Controlled separation |
| No margin violations | Uses penalty parameter C |

---

## 5. C Parameter

| C Value | Regularization | Error Tolerance | General Risk |
|---|---|---|---|
| Small C | Stronger regularization | More tolerance | Underfitting risk |
| Large C | Weaker regularization | Less tolerance | Overfitting risk |

**Memory Trick:**

- Small C = More tolerance for violations.
- Large C = Less tolerance for violations.

---

## 6. Linear vs Non-Linear Kernels

| Kernel | Meaning | When to Consider |
|---|---|---|
| Linear | Linear decision boundary | Approximately linear patterns |
| Polynomial | Polynomial-based relationships | Curved polynomial patterns |
| RBF | Flexible non-linear boundary | Complex non-linear patterns |
| Sigmoid | Sigmoid-based similarity | Specific sigmoid-like relationships |

### Important Kernel Formulas

| Kernel | Formula |
|---|---|
| Linear | `K(x,x') = xᵀx'` |
| Polynomial | `K(x,x') = (γxᵀx' + r)^d` |
| RBF | `K(x,x') = exp(-γ||x-x'||²)` |
| Sigmoid | `K(x,x') = tanh(γxᵀx' + r)` |

Where:
- `γ` = Gamma
- `r` = Constant term (`coef0`)
- `d` = Polynomial degree

---

## 7. Gamma Parameter

| Gamma | Effect |
|---|---|
| Low Gamma | Wider influence, smoother boundary |
| High Gamma | Local influence, potentially complex boundary |

**Remember:**

- C = Error-versus-margin trade-off.
- Gamma = Influence range, especially in RBF kernel.
- High Gamma can cause overfitting.
- Low Gamma can cause underfitting.

---

## 8. Feature Scaling

**Why is scaling important?**

SVM uses distances and dot products. Features with large numerical ranges can dominate the calculations.

### Standardization Formula

```text
z = (x - μ) / σ
```

| Term | Meaning |
|---|---|
| x | Original value |
| μ | Feature mean |
| σ | Feature standard deviation |
| z | Standardized value |

### Min-Max Scaling Formula

```text
X_scaled = (X - Xmin) / (Xmax - Xmin)
```

| Term | Meaning |
|---|---|
| X | Original value |
| Xmin | Minimum value |
| Xmax | Maximum value |
| X_scaled | Scaled value |

**Important:** Use `StandardScaler` inside a `Pipeline`. Fit preprocessing only on training data to avoid data leakage.

---

## 9. SVC vs SVR

| SVC | SVR |
|---|---|
| Support Vector Classification | Support Vector Regression |
| Used for classification | Used for regression |
| Predicts categories | Predicts numerical values |
| Example: Spam detection | Example: House price prediction |
| `SVC()` | `SVR()` |
| Uses classification margin | Uses epsilon-insensitive regression loss |

### Important SVR Concept

**Epsilon (ε):** Defines the width of the error-insensitive tube. Errors inside this tube are not penalized by the epsilon-insensitive loss.

---

## 10. Important Python Functions

| Function | Purpose |
|---|---|
| `SVC()` | Classification |
| `SVR()` | Regression |
| `StandardScaler()` | Feature scaling |
| `Pipeline()` | Combines preprocessing and model |
| `.fit()` | Trains the model |
| `.predict()` | Predicts output |
| `.predict_proba()` | Predicts class probabilities when supported and enabled |
| `accuracy_score()` | Classification accuracy |
| `confusion_matrix()` | Classification error summary |
| `classification_report()` | Precision, Recall and F1 |
| `mean_squared_error()` | Regression MSE |
| `r2_score()` | Regression R² |
| `GridSearchCV()` | Hyperparameter tuning |
| `StratifiedKFold()` | Preserves class proportions across classification folds |
| `train_test_split()` | Splits data into training and testing sets |

---

## 11. GridSearchCV – Important Parameters

| Parameter | Meaning |
|---|---|
| `estimator` | Model or pipeline |
| `param_grid` | Parameter combinations |
| `cv` | Cross-validation |
| `scoring` | Evaluation metric |
| `n_jobs` | Parallel processing |
| `best_params_` | Best parameters |
| `best_score_` | Best cross-validation score |
| `best_estimator_` | Best fitted model |

**Memory Trick:** GridSearchCV = Try combinations + Cross-validation + Select best.

### Important SVM Hyperparameters

| Hyperparameter | Purpose |
|---|---|
| `C` | Controls error-versus-margin trade-off |
| `kernel` | Selects kernel function |
| `gamma` | Controls influence range for applicable kernels |
| `degree` | Polynomial kernel degree |
| `coef0` | Independent term for polynomial and sigmoid kernels |
| `epsilon` | SVR error-insensitive tube width |

---

## 12. SVM vs Logistic Regression vs Decision Tree

| Feature | SVM | Logistic Regression | Decision Tree |
|---|---|---|---|
| Main Use | Classification | Classification | Classification and Regression |
| Boundary | Maximum margin | Linear decision boundary | Rule-based splits |
| Non-linear Support | Kernels | Feature engineering | Naturally supports non-linear patterns |
| Scaling | Important | Often important | Usually not required |
| Interpretability | Lower | Relatively high | Relatively high |
| Probability Output | Available with probability estimation enabled in SVC | Native probability estimates | Available through class probabilities |

---

## 13. Advantages vs Disadvantages

| Advantages | Disadvantages |
|---|---|
| Effective in high-dimensional spaces | Can be slow on large datasets |
| Can model non-linear data | Kernel selection can be difficult |
| Uses support vectors | Requires scaling in many situations |
| Supports classification and regression | Hyperparameter tuning can take time |
| Regularization controls complexity | Less interpretable |
| Effective when a clear margin exists | Sensitive to unsuitable parameter choices |

---

## 14. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Not scaling data | Use StandardScaler |
| Random kernel selection | Compare suitable kernels |
| Very high C without validation | Tune C using cross-validation |
| Very high gamma without validation | Tune gamma using cross-validation |
| Scaling before splitting | Use Pipeline |
| Checking training accuracy only | Evaluate on test data |
| Confusing SVC and SVR | Classification vs Regression |
| Ignoring class imbalance | Check suitable classification metrics |
| Tuning on test data | Use training data and cross-validation for tuning |

---

## 15. Interview Quick Answers

| Question | Answer |
|---|---|
| What is SVM? | Maximum-margin supervised learning algorithm |
| What is a Hyperplane? | Decision boundary |
| What are Support Vectors? | Important points closest to the margin boundaries |
| What is Margin? | Distance between margin boundaries |
| What is Hinge Loss? | Classification margin violation loss |
| What is Kernel Trick? | Helps model non-linear relationships |
| What is C? | Controls error-versus-margin trade-off |
| What is Gamma? | Controls influence range in applicable kernels |
| Why feature scaling? | Prevents large-scale features from dominating |
| What is SVC? | Classification |
| What is SVR? | Regression |
| What is Hard Margin? | Does not allow training classification errors |
| What is Soft Margin? | Allows some training violations |
| What is RBF Kernel? | A popular non-linear kernel |
| What is GridSearchCV? | Hyperparameter tuning using cross-validation |
| What is Epsilon in SVR? | Width of the error-insensitive tube |

---

## ⭐ 16. Final Formula Memory Sheet

```text
HYPERPLANE
wᵀx + b = 0

DECISION FUNCTION
f(x) = wᵀx + b

MARGIN WIDTH
2 / ||w||

HINGE LOSS
max(0, 1 - y × f(x))

RBF KERNEL
exp(-γ × ||x - x'||²)

LINEAR KERNEL
xᵀx'

POLYNOMIAL KERNEL
(γxᵀx' + r)^d

SIGMOID KERNEL
tanh(γxᵀx' + r)

STANDARDIZATION
(x - μ) / σ

MIN-MAX SCALING
(X - Xmin) / (Xmax - Xmin)

SOFT-MARGIN OBJECTIVE
(1/2)||w||² + C × Σ max(0, 1 - yᵢf(xᵢ))
```

---

## ⭐ 17. Final Concept Memory Sheet

```text
SVM
= Maximum Margin

Hyperplane
= Decision Boundary

Support Vectors
= Important Boundary Points

Margin
= Separation Gap

Hard Margin
= Strict

Soft Margin
= Flexible

C
= Error-versus-Margin Trade-off

Gamma
= Influence Range

Kernel
= Non-Linear Patterns

Hinge Loss
= Margin Violation Penalty

SVC
= Classification

SVR
= Regression

StandardScaler
= Comparable Feature Scales

GridSearchCV
= Hyperparameter Tuning

Epsilon
= SVR Error-Insensitive Tube
```

## ⭐ One-Line Revision

**SVM finds a maximum-margin decision boundary using support vectors and can handle non-linear data through kernel functions.**

## ✅ Self-Assessment Checklist

- [ ] I can explain SVM in simple words.
- [ ] I understand hyperplane and margin.
- [ ] I can identify support vectors.
- [ ] I can calculate hinge loss.
- [ ] I understand Hard Margin vs Soft Margin.
- [ ] I understand C and Gamma.
- [ ] I can explain Linear, Polynomial and RBF kernels.
- [ ] I understand why feature scaling is important.
- [ ] I know the difference between SVC and SVR.
- [ ] I can use SVM with Scikit-learn.
- [ ] I understand GridSearchCV.
- [ ] I can explain SVM in an interview.