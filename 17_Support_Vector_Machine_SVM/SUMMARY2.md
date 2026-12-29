# 📘 Chapter 17: SVM – Final Revision Table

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

## 2. Important SVM Formulas

| Formula | Purpose |
|---|---|
| `w^T x + b = 0` | Hyperplane |
| `f(x) = w^T x + b` | Decision function |
| `Margin = 2 / ||w||` | Margin width |
| `L = max(0, 1 - y*f(x))` | Hinge Loss |
| `K(x,x') = exp(-gamma*||x-x'||²)` | RBF Kernel |
| `z = (x - mean) / standard deviation` | Standardization |

### Formula Explanation

**1. Hyperplane**

```text
w^T x + b = 0
```

Represents the decision boundary.

**2. Margin**

```text
Margin = 2 / ||w||
```

Represents the width between the two margin boundaries for the canonical linear SVM.

**3. Hinge Loss**

```text
L = max(0, 1 - y*f(x))
```

- Loss = 0: Correct with sufficient margin.
- Loss = 0.5: Correct but insufficient margin.
- Loss = 2: Incorrect prediction in the example.

**4. RBF Kernel**

```text
K(x,x') = exp(-gamma*||x-x'||²)
```

Controls similarity between points in the transformed feature space.

## 3. Hinge Loss – Quick Calculation

| Actual Label | Decision Score | Loss |
|---:|---:|---:|
| +1 | 2 | 0 |
| +1 | 0.5 | 0.5 |
| +1 | -1 | 2 |

**Remember:** The larger the margin violation, the larger the hinge loss.

## 4. Hard Margin vs Soft Margin

| Hard Margin | Soft Margin |
|---|---|
| No training errors allowed | Some errors allowed |
| Requires separable data | Handles overlapping data |
| Sensitive to outliers | More flexible |
| Strict separation | Controlled separation |

## 5. C Parameter

| C Value | Regularization | Training Error Tolerance | General Risk |
|---|---|---|---|
| Small C | Stronger | More tolerance | Underfitting |
| Large C | Weaker | Less tolerance | Overfitting |

**Memory Trick:** Small C = More tolerance. Large C = Less tolerance.

## 6. Linear vs Non-Linear Kernels

| Kernel | Meaning | When to Consider |
|---|---|---|
| Linear | Linear decision boundary | Linear patterns |
| Polynomial | Polynomial relationships | Curved polynomial patterns |
| RBF | Flexible non-linear boundary | Non-linear patterns |
| Sigmoid | Sigmoid-based similarity | Specific sigmoid-like relationships |

## 7. Gamma Parameter

| Gamma | Effect |
|---|---|
| Low | Wider influence, smoother boundary |
| High | Local influence, potentially complex boundary |

**Remember:**

- C = Error-versus-margin trade-off.
- Gamma = Influence range of points in RBF.

## 8. Feature Scaling

**Why?** SVM uses distances and dot products. Features with large numerical ranges can dominate.

### Standardization Formula

```text
z = (x - mean) / standard deviation
```

| Term | Meaning |
|---|---|
| x | Original value |
| Mean | Feature mean |
| Standard deviation | Feature standard deviation |
| z | Standardized value |

**Important:** Use `StandardScaler` inside a Pipeline. Fit preprocessing only on training data.

## 9. SVC vs SVR

| SVC | SVR |
|---|---|
| Classification | Regression |
| Predicts categories | Predicts numerical values |
| Example: Spam detection | Example: House price |
| `SVC()` | `SVR()` |

## 10. Important Python Functions

| Function | Purpose |
|---|---|
| `SVC()` | Classification |
| `SVR()` | Regression |
| `StandardScaler()` | Feature scaling |
| `Pipeline()` | Combines preprocessing and model |
| `.fit()` | Train model |
| `.predict()` | Predict output |
| `accuracy_score()` | Classification accuracy |
| `confusion_matrix()` | Classification error summary |
| `classification_report()` | Precision, Recall, F1 |
| `mean_squared_error()` | Regression MSE |
| `r2_score()` | Regression R² |
| `GridSearchCV()` | Hyperparameter tuning |

## 11. GridSearchCV Important Parameters

| Parameter | Meaning |
|---|---|
| `estimator` | Model or pipeline |
| `param_grid` | Parameter combinations |
| `cv` | Cross-validation |
| `scoring` | Evaluation metric |
| `n_jobs` | Parallel processing |
| `best_params_` | Best parameters |
| `best_score_` | Best CV score |
| `best_estimator_` | Best fitted model |

**Memory Trick:** GridSearchCV = Try combinations + Cross-validation + Select best.

## 12. SVM vs Logistic Regression vs Decision Tree

| Feature | SVM | Logistic Regression | Decision Tree |
|---|---|---|---|
| Main Use | Classification | Classification | Classification and Regression |
| Boundary | Maximum margin | Linear probability boundary | Rule-based splits |
| Non-linear Support | Kernels | Feature engineering | Naturally supports non-linear patterns |
| Scaling | Important | Often important | Usually not required |
| Interpretability | Lower | Relatively high | Relatively high |

## 13. Advantages vs Disadvantages

| Advantages | Disadvantages |
|---|---|
| Effective in high dimensions | Can be slow on large datasets |
| Can model non-linear data | Kernel selection can be difficult |
| Uses support vectors | Requires scaling in many situations |
| Supports classification and regression | Hyperparameter tuning can take time |
| Regularization controls complexity | Less interpretable |

## 14. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Not scaling data | Use StandardScaler |
| Random kernel selection | Compare kernels |
| Very high C without validation | Tune C |
| Very high gamma without validation | Tune gamma |
| Scaling before splitting | Use Pipeline |
| Training accuracy only | Evaluate test data |
| Confusing SVC and SVR | Classification vs Regression |

## 15. Interview Quick Answers

| Question | Answer |
|---|---|
| What is SVM? | Maximum-margin supervised algorithm |
| What is Hyperplane? | Decision boundary |
| What are Support Vectors? | Nearest important points |
| What is Margin? | Distance between margin boundaries |
| What is Hinge Loss? | Classification margin violation loss |
| What is Kernel Trick? | Models non-linear relationships |
| What is C? | Controls error-versus-margin trade-off |
| What is Gamma? | Controls point influence range |
| Why scaling? | Features have different ranges |
| SVC? | Classification |
| SVR? | Regression |
| Hard Margin? | No training errors allowed |
| Soft Margin? | Some errors allowed |

## ⭐ Final Memory Sheet

```text
SVM
 = Maximum Margin

Hyperplane
 = Decision Boundary

Support Vectors
 = Nearest Important Points

Margin
 = Separation Gap

Hard Margin
 = Strict

Soft Margin
 = Flexible

C
 = Error Tolerance

Gamma
 = Influence Range

Kernel
 = Non-Linear Patterns

SVC
 = Classification

SVR
 = Regression

StandardScaler
 = Comparable Feature Scales

GridSearchCV
 = Hyperparameter Tuning
```

### ⭐ One-Line Revision

**SVM finds a maximum-margin decision boundary using support vectors and can handle non-linear data through kernel functions.**