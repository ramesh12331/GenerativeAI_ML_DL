# 📘 CHAPTER 05: REGULARIZATION – L1 (LASSO) AND L2 (RIDGE)

> 🎯 **Main Goal:** Understand how Regularization controls model complexity and helps reduce overfitting in Machine Learning.

---

## 📌 1. What is Regularization?

### Definition

**Regularization is a technique used in Machine Learning to reduce overfitting by adding a penalty term to the model's loss or cost function.**

### Why do we need Regularization?

A model may learn the training data too closely, including noise and unnecessary patterns. This can cause poor performance on unseen data.

**Regularization discourages unnecessarily large model coefficients.**

### తెలుగు వివరణ

Regularization అనేది Machine Learning లో **Overfitting తగ్గించడానికి** ఉపయోగించే Technique.

కొన్నిసార్లు Model Training Data ను చాలా ఎక్కువగా నేర్చుకుంటుంది. అందువల్ల కొత్త Data వచ్చినప్పుడు సరైన Predictions ఇవ్వలేకపోవచ్చు.

Regularization అనేది Model Coefficients పై Penalty విధించి Model Complexity ను నియంత్రించడంలో సహాయపడుతుంది.

---

## 📌 2. What is Overfitting?

### Definition

**Overfitting occurs when a model learns the training data too closely, including noise, and performs poorly on unseen data.**

### Example

Suppose a model performs like this:

| Dataset | Accuracy |
|---|---:|
| Training Data | 99% |
| Testing Data | 65% |

**Observation:** The model performs very well on training data but poorly on testing data.

This may indicate overfitting.

### Underfitting vs Overfitting

| Underfitting | Good Fit | Overfitting |
|---|---|---|
| Model is too simple | Learns useful patterns | Learns noise too |
| High training error | Low training error | Very low training error |
| High testing error | Low testing error | High testing error |
| High bias | Balanced bias and variance | High variance |

**Remember:** Regularization is commonly used to control overfitting, not to guarantee that overfitting will disappear.

---

## 📌 3. What is a Model Coefficient?

Consider a Linear Regression equation:

$$
\hat Y=b_0+b_1X_1+b_2X_2+b_3X_3
$$

Here:

- b₀ = Intercept
- b₁, b₂, b₃ = Model coefficients

**Important:** Regularization penalizes model coefficients, generally excluding the intercept.

Large coefficients can sometimes indicate that the model is overly sensitive to changes in input features.

---

## 📌 4. What is L1 Regularization (LASSO)?

### Definition

**L1 Regularization, also called LASSO (Least Absolute Shrinkage and Selection Operator), adds the sum of the absolute values of coefficients as a penalty to the loss function.**

### ⭐ L1 Formula

$$
\boxed{
J(\beta)=MSE+\lambda\sum_{j=1}^{p}|\beta_j|
}
$$

Where:

| Symbol | Meaning |
|---|---|
| MSE | Mean Squared Error |
| λ | Regularization strength |
| βⱼ | Model coefficient |
| p | Number of features |
| \|βⱼ\| | Absolute value of coefficient |

**Important sentence:** L1 Regularization can shrink some coefficients exactly to zero, which can perform automatic feature selection.

### Example

Suppose the original coefficients are:

$$
[5,\ 3,\ 2,\ 1]
$$

After L1 regularization, they might become:

$$
[4.2,\ 2.1,\ 0,\ 0]
$$

**Interpretation:** Some features may receive zero coefficients and therefore are excluded from the model's prediction.

*These values are illustrative, not the result of a specific fitted dataset.*

### తెలుగు వివరణ

L1 Regularization ను **LASSO** అని కూడా అంటారు.

ఇది Model Coefficients యొక్క Absolute Values మొత్తాన్ని Penalty గా ఉపయోగిస్తుంది.

**ముఖ్యమైన విషయం:** L1 కొన్ని Coefficients ను ఖచ్చితంగా Zero చేయగలదు. అందువల్ల Feature Selection కు ఉపయోగపడుతుంది.

---

## 📌 5. What is L2 Regularization (RIDGE)?

### Definition

**L2 Regularization, also called Ridge Regression, adds the sum of squared coefficients as a penalty to the loss function.**

### ⭐ L2 Formula

$$
\boxed{
J(\beta)=MSE+\lambda\sum_{j=1}^{p}\beta_j^2
}
$$

Where:

- MSE = Mean Squared Error
- λ = Regularization strength
- βⱼ = Model coefficient
- p = Number of features

**Important sentence:** L2 Regularization shrinks coefficients towards zero but generally does not make them exactly zero.

### Example

Original coefficients:

$$
[5,\ 3,\ 2,\ 1]
$$

After L2 regularization, they might become:

$$
[4.1,\ 2.4,\ 1.5,\ 0.7]
$$

**Interpretation:** Coefficients become smaller, but they generally remain non-zero.

*These values are illustrative, not the result of a specific fitted dataset.*

### తెలుగు వివరణ

L2 Regularization ను **Ridge Regression** అని అంటారు.

ఇది Model Coefficients యొక్క Squared Values మొత్తాన్ని Penalty గా ఉపయోగిస్తుంది.

**ముఖ్యమైన విషయం:** L2 Coefficients ను Zero వైపు తగ్గిస్తుంది. కానీ సాధారణంగా వాటిని ఖచ్చితంగా Zero చేయదు.

---

## 📌 6. L1 vs L2 Regularization

<badge color="success">Very Important Interview Topic</badge>

| Feature | L1 (LASSO) | L2 (RIDGE) |
|---|---|---|
| Penalty | Absolute values | Squared values |
| Formula | λΣ\|βⱼ\| | λΣβⱼ² |
| Coefficients | Can become exactly zero | Generally remain non-zero |
| Feature Selection | Can perform it | Does not usually perform it |
| Model | Lasso | Ridge |
| Useful when | Sparse model is desirable | Coefficients need shrinkage |

### Memory Trick

- **L1 = Absolute = Feature Selection**
- **L2 = Square = Coefficient Shrinkage**

**Important:** Both techniques help control model complexity, but they do so differently.

---

## 📌 7. What is Lambda (λ)?

### Definition

**Lambda (λ) is the regularization parameter that controls the strength of the penalty.**

### Effect of Lambda

| Lambda Value | Effect |
|---|---|
| λ = 0 | No regularization penalty |
| Small λ | Weak penalty |
| Large λ | Strong penalty |

### Important Understanding

- **Small λ:** Model has more freedom to fit the training data.
- **Large λ:** Coefficients are pushed more strongly towards zero.
- **Extremely large λ:** Model may become too simple and underfit.

**Remember:** The best λ should be selected using validation data or cross-validation.

### తెలుగు వివరణ

Lambda అనేది Regularization ఎంత బలంగా పనిచేయాలో నిర్ణయించే Parameter.

- Lambda చిన్నగా ఉంటే Penalty తక్కువగా ఉంటుంది.
- Lambda పెరిగితే Coefficients పై Penalty పెరుగుతుంది.
- Lambda చాలా ఎక్కువైతే Underfitting రావచ్చు.

---

## 📌 8. Why Do We Need Feature Scaling?

**Feature Scaling is important for L1 and L2 Regularization because the penalty depends on coefficient magnitudes.**

When features have very different scales, regularization may affect their coefficients unevenly.

### Example

| Feature | Scale |
|---|---:|
| House Area | 1000–3000 |
| Bedrooms | 1–5 |
| Age | 1–30 |

Without scaling, the penalty may interact differently with coefficients associated with features on different scales.

**Important:** Use `StandardScaler` and fit it only on training data. A Scikit-learn Pipeline helps prevent data leakage.

---

## 📌 9. Python Implementation – L1 (LASSO)

### Using Scikit-learn

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score

# Dataset
X = np.array([
    [1, 10, 100],
    [2, 20, 200],
    [3, 30, 300],
    [4, 40, 400],
    [5, 50, 500],
    [6, 60, 600],
    [7, 70, 700],
    [8, 80, 800],
    [9, 90, 900],
    [10, 100, 1000]
])

Y = np.array([15, 25, 35, 45, 55, 65, 75, 85, 95, 105])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", Lasso(alpha=0.1))
])

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Coefficients
print("Coefficients:", model.named_steps["lasso"].coef_)
```

**Important methods:**

| Method | Purpose |
|---|---|
| `Lasso()` | Creates L1 model |
| `alpha` | Controls regularization strength |
| `fit()` | Trains model |
| `predict()` | Predicts output |
| `coef_` | Returns coefficients |

---

## 📌 10. Python Implementation – L2 (RIDGE)

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# Dataset
X = np.array([
    [1, 10, 100],
    [2, 20, 200],
    [3, 30, 300],
    [4, 40, 400],
    [5, 50, 500],
    [6, 60, 600],
    [7, 70, 700],
    [8, 80, 800],
    [9, 90, 900],
    [10, 100, 1000]
])

Y = np.array([15, 25, 35, 45, 55, 65, 75, 85, 95, 105])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0))
])

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Coefficients
print("Coefficients:", model.named_steps["ridge"].coef_)
```

**Important methods:**

| Method | Purpose |
|---|---|
| `Ridge()` | Creates L2 model |
| `alpha` | Controls regularization strength |
| `fit()` | Trains model |
| `predict()` | Predicts output |
| `coef_` | Returns coefficients |

**Note:** The example dataset is deliberately simple for practice. Use realistic datasets and cross-validation to compare LASSO and Ridge meaningfully.

---

## 📌 11. Formula-to-Code Mapping

| Concept | Formula / Meaning | Python |
|---|---|---|
| L1 Penalty | λΣ\|βⱼ\| | `Lasso(alpha=...)` |
| L2 Penalty | λΣβⱼ² | `Ridge(alpha=...)` |
| Regularization strength | λ | `alpha` |
| Feature Scaling | Standardization | `StandardScaler()` |
| Training | Fit coefficients | `model.fit()` |
| Prediction | Estimate output | `model.predict()` |

**Remember:** In Scikit-learn, the regularization parameter is named `alpha`, corresponding to the penalty strength commonly represented by λ.

---

## 📌 12. Advantages and Disadvantages

### L1 – LASSO

**Advantages**
- Can perform automatic feature selection.
- Can produce sparse models.
- Useful when many features may be unnecessary.

**Disadvantages**
- May select only one feature among highly correlated features.
- Feature selection can be unstable when predictors are strongly correlated.
- Requires tuning of alpha.

### L2 – RIDGE

**Advantages**
- Shrinks large coefficients.
- Helps when predictors are correlated.
- Often provides stable coefficient estimates.

**Disadvantages**
- Generally does not eliminate features completely.
- Does not usually produce sparse models.
- Requires tuning of alpha.

---

## 📌 13. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Confusing L1 and L2 | L1 uses absolute values; L2 uses squares |
| Ignoring feature scaling | Scale features for regularized models |
| Choosing very large alpha | May cause underfitting |
| Choosing alpha using test data | Use validation or cross-validation |
| Scaling before splitting | Fit scaler only on training data |
| Assuming L2 sets coefficients to zero | L2 generally shrinks coefficients |
| Assuming L1 always improves accuracy | Evaluate on unseen data |

---

## 📌 14. Interview Questions

### Beginner Level

**Q1. What is Regularization?**

Answer: A technique that adds a penalty to the model's loss function to control complexity and help reduce overfitting.

**Q2. What is L1 Regularization?**

Answer: A penalty based on the sum of absolute coefficient values.

**Q3. What is L2 Regularization?**

Answer: A penalty based on the sum of squared coefficient values.

**Q4. What is LASSO?**

Answer: Least Absolute Shrinkage and Selection Operator; it uses L1 regularization.

**Q5. What is Ridge Regression?**

Answer: Linear Regression with an L2 penalty.

### Intermediate Level

**Q6. What is the main difference between L1 and L2?**

Answer: L1 can make some coefficients exactly zero, while L2 generally shrinks coefficients without making them exactly zero.

**Q7. What is Lambda?**

Answer: The parameter that controls regularization strength.

**Q8. Why is feature scaling important?**

Answer: Regularization depends on coefficient magnitudes, so features on different scales can be penalized unevenly.

### Scenario-Based

**Q9. You have 100 features, and many may be irrelevant. Which regularization technique could help?**

Answer: LASSO may help because it can shrink some coefficients to zero.

**Q10. Your dataset has highly correlated input features. Which method might be useful?**

Answer: Ridge is often useful because it shrinks correlated feature coefficients and can improve stability.

---

## 📌 15. Practice Questions

### Conceptual Practice

1. Define Regularization.
2. What is Overfitting?
3. Explain L1 Regularization.
4. Explain L2 Regularization.
5. What is Lambda?
6. Why do we need Feature Scaling?
7. What is the difference between LASSO and Ridge?

### Formula Practice

Write the formulas for:

1. L1 penalty.
2. L2 penalty.
3. Regularized cost function.
4. Explain the role of λ.

### Python Practice

1. Implement LASSO using Scikit-learn.
2. Implement Ridge using Scikit-learn.
3. Compare their coefficients.
4. Experiment with different alpha values.
5. Evaluate using MSE and R².
6. Use cross-validation to choose alpha.

### Mini Project

**House Price Prediction with Regularization**

Tasks:
1. Load a house-price dataset.
2. Select multiple input features.
3. Split the dataset into training and testing sets.
4. Build a StandardScaler + LASSO Pipeline.
5. Build a StandardScaler + Ridge Pipeline.
6. Tune alpha using cross-validation.
7. Compare coefficients.
8. Compare test MSE and R².
9. Explain which model performs better and why.

---

## 📌 16. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Regularization | Controls model complexity |
| Overfitting | Learns training noise |
| L1 | Absolute coefficient penalty |
| LASSO | Can set coefficients to zero |
| L2 | Squared coefficient penalty |
| Ridge | Shrinks coefficients |
| Lambda (λ) | Penalty strength |
| Alpha | Scikit-learn regularization parameter |
| StandardScaler | Scales features |
| Cross-validation | Helps select alpha |

### ⭐ Top 10 Important Points

1. **Regularization helps reduce overfitting.**
2. **L1 is called LASSO.**
3. **L2 is called Ridge.**
4. **L1 uses absolute coefficient values.**
5. **L2 uses squared coefficient values.**
6. **L1 can make coefficients exactly zero.**
7. **L2 generally shrinks coefficients towards zero.**
8. **Lambda controls penalty strength.**
9. **Feature scaling is important.**
10. **Use cross-validation to tune alpha.**

---

## 📌 17. Important Formulas – Final Revision

### L1 Regularization

$$
\boxed{J(\beta)=MSE+\lambda\sum_{j=1}^{p}|\beta_j|}
$$

### L2 Regularization

$$
\boxed{J(\beta)=MSE+\lambda\sum_{j=1}^{p}\beta_j^2}
$$

### L1 Penalty

$$
\boxed{P_{L1}=\lambda\sum|\beta_j|}
$$

### L2 Penalty

$$
\boxed{P_{L2}=\lambda\sum\beta_j^2}
$$

**Note:** These formulas use MSE as the data-fitting loss. Some implementations use a different normalization, but the distinction between absolute-value and squared penalties remains the same.

---

## 📌 18. Learning Resources

- [Scikit-learn LASSO Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [Scikit-learn Ridge Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [Scikit-learn Linear Models Guide](https://scikit-learn.org/stable/modules/linear_model.html)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [StatQuest YouTube Channel](https://www.youtube.com/@statquest)

---

## 📌 19. Self-Assessment Checklist

- [ ] I understand Regularization.
- [ ] I understand Overfitting.
- [ ] I understand model coefficients.
- [ ] I can explain L1 Regularization.
- [ ] I can explain L2 Regularization.
- [ ] I know the LASSO formula.
- [ ] I know the Ridge formula.
- [ ] I understand Lambda.
- [ ] I understand Feature Scaling.
- [ ] I can implement LASSO.
- [ ] I can implement Ridge.
- [ ] I can compare both models.

---

## 🎯 FINAL MEMORY TRICK

**L1 = LASSO = ABSOLUTE = FEATURE SELECTION**

**L2 = RIDGE = SQUARE = COEFFICIENT SHRINKAGE**

**Regularization = Penalty + Loss Function = Controlled Model Complexity**

### 🧠 One-Sentence Summary

**Regularization controls model complexity by adding a penalty to the loss function; L1 can eliminate some coefficients, while L2 generally shrinks coefficients towards zero.**

### NEXT CHAPTER

**CHAPTER 06 – LOGISTIC REGRESSION**