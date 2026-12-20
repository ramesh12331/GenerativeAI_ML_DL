# 📘 CHAPTER 04: MULTIPLE LINEAR REGRESSION

> 🎯 **Main Goal:** Learn how to predict one continuous numerical output using two or more independent variables.

## 📌 1. What is Multiple Linear Regression?

### Definition

**Multiple Linear Regression is a Supervised Machine Learning algorithm used to predict a continuous numerical value using two or more independent variables.**

### Example: House Price Prediction

A house price may depend on multiple factors:

- House Area
- Number of Bedrooms
- House Age
- Distance from City

| Area (sq.ft) | Bedrooms | Age (Years) | Price (Lakhs) |
|---:|---:|---:|---:|
| 800 | 2 | 10 | 35 |
| 1000 | 2 | 8 | 45 |
| 1200 | 3 | 5 | 60 |
| 1500 | 3 | 4 | 75 |
| 1800 | 4 | 2 | 95 |

**Important:** Multiple Linear Regression uses multiple input features to predict one target variable.

## 📌 2. Why Do We Use Multiple Linear Regression?

We use it when:
- The output depends on **multiple input variables**.
- One feature alone is insufficient for prediction.
- We want to understand how different features relate to the target.
- The relationship can reasonably be approximated by a linear model.

**Real-world examples:**

| Application | Independent Variables | Dependent Variable |
|---|---|---|
| House Price | Area, Bedrooms, Age | Price |
| Salary Prediction | Experience, Skills, Education | Salary |
| Sales Prediction | Advertising, Price, Discounts | Sales |
| Student Performance | Study Hours, Attendance | Marks |
| Car Price | Age, Mileage, Brand-related features | Price |

## 📌 3. Simple vs Multiple Linear Regression

| Simple Linear Regression | Multiple Linear Regression |
|---|---|
| One independent variable | Two or more independent variables |
| One input feature | Multiple input features |
| Ŷ = mX + c | Ŷ = b₀ + b₁X₁ + b₂X₂ + ... |
| Experience → Salary | Experience + Skills → Salary |

**Remember:** Multiple Linear Regression is an extension of Simple Linear Regression.

## 📌 4. Multiple Linear Regression Equation

<badge color="success">Most Important Formula</badge>

$$
\boxed{\hat Y=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n}
$$

Where:

| Symbol | Meaning |
|---|---|
| Ŷ | Predicted output |
| b₀ | Intercept |
| b₁, b₂, ... | Regression coefficients |
| X₁, X₂, ... | Independent variables |
| n | Number of independent variables |

**Important sentence:** Each coefficient represents the expected change in the predicted output for a one-unit increase in its feature, **while keeping the other features constant**.

### Example

$$
\hat Y=10+5X_1+3X_2
$$

Suppose:
- X₁ = Study Hours
- X₂ = Attendance Score

For X₁ = 4 and X₂ = 10:

$$
\hat Y=10+5(4)+3(10)
$$

$$
=10+20+30
$$

$$
\boxed{\hat Y=60}
$$

**Predicted output = 60.**

## 📌 5. Understanding Coefficients

### Intercept (b₀)

**The intercept is the predicted value of Y when all independent variables are zero.**

### Coefficient (b₁)

**b₁ represents the expected change in Y for a one-unit increase in X₁, keeping other features constant.**

### Coefficient (b₂)

**b₂ represents the expected change in Y for a one-unit increase in X₂, keeping other features constant.**

Example:

$$
\hat Y=10+5X_1+3X_2
$$

- Intercept = 10
- X₁ coefficient = 5
- X₂ coefficient = 3

**Interpretation:**
- Increasing X₁ by one unit increases predicted Y by 5, keeping X₂ constant.
- Increasing X₂ by one unit increases predicted Y by 3, keeping X₁ constant.

## 📌 6. Important Terminology

| Term | Definition |
|---|---|
| Independent Variables | Input features |
| Dependent Variable | Target output |
| Intercept | Predicted output when all inputs are zero |
| Coefficient | Effect of a feature on predicted output, holding other features constant |
| Multicollinearity | Strong linear relationship among independent variables |
| OLS | Ordinary Least Squares |
| Residual | Actual value minus predicted value |
| SSE | Sum of Squared Errors |
| MSE | Mean Squared Error |
| R² | Coefficient of Determination |

## 📌 7. Mathematical Formula – OLS

Multiple Linear Regression commonly estimates coefficients using **Ordinary Least Squares (OLS)**.

### Matrix Equation

$$
\boxed{\hat{\beta}=(X^TX)^{-1}X^TY}
$$

Where:
- X = Feature matrix including a column of ones for the intercept.
- Y = Target vector.
- Xᵀ = Transpose of X.
- (XᵀX)⁻¹ = Inverse of XᵀX, when it exists.
- β̂ = Estimated coefficient vector.

**Important:** This is the closed-form OLS solution when the required inverse exists. If features are perfectly collinear, this inverse does not exist; numerical methods such as the pseudoinverse can be used.

### Cost Function

$$
\boxed{
J(\beta)=\frac{1}{n}\sum_{i=1}^{n}
(y_i-\hat y_i)^2
}
$$

**Objective: Minimize the squared prediction errors.**

## 📌 8. Manual Calculation – Step by Step

For learning, consider a small dataset with two independent variables.

### Given Dataset

| X₁ | X₂ | Y |
|---:|---:|---:|
| 0 | 0 | 5 |
| 1 | 0 | 8 |
| 0 | 1 | 9 |
| 1 | 1 | 12 |

We want to find:

$$
\hat Y=b_0+b_1X_1+b_2X_2
$$

### Step 1: Create Equations

For the first record:

$$
5=b_0+b_1(0)+b_2(0)
$$

$$
b_0=5
$$

For the second record:

$$
8=5+b_1
$$

$$
b_1=3
$$

For the third record:

$$
9=5+b_2
$$

$$
b_2=4
$$

### Step 2: Verify the Fourth Record

$$
\hat Y=5+3(1)+4(1)
$$

$$
\boxed{\hat Y=12}
$$

Actual Y = 12.

**The predicted value matches the actual value.**

### Final Equation

$$
\boxed{\hat Y=5+3X_1+4X_2}
$$

**This is a perfectly fitted illustrative dataset. Real-world data usually contains errors and noise.**

## 📌 9. Residual, SSE and MSE

### Residual

$$
\boxed{e_i=Y_i-\hat Y_i}
$$

**Residual = Actual value − Predicted value.**

### Sum of Squared Errors

$$
\boxed{SSE=\sum_{i=1}^{n}(Y_i-\hat Y_i)^2}
$$

### Mean Squared Error

$$
\boxed{MSE=\frac{1}{n}\sum_{i=1}^{n}(Y_i-\hat Y_i)^2}
$$

**Remember:**
- SSE measures total squared error.
- MSE measures average squared error.
- Lower MSE generally means smaller squared errors on the same evaluation dataset.

## 📌 10. R² Score

### Definition

**R² measures the proportion of variation in the target variable explained by the model, relative to predicting the target mean.**

$$
\boxed{R^2=1-\frac{SSE}{SST}}
$$

Where:

- SSE = Sum of Squared Residuals.
- SST = Total Sum of Squares.

$$
SST=\sum_{i=1}^{n}(Y_i-\bar Y)^2
$$

**Interpretation:**
- R² = 1: Perfect fit on the evaluated data.
- R² = 0: No improvement over predicting the mean, under the standard test-set definition.
- R² below 0: Worse than predicting the mean on that evaluation data.

**Important:** A high R² does not automatically mean the model is reliable or that the features cause the target.

## 📌 11. Python Implementation From Scratch

### Using NumPy

```python
import numpy as np

# Independent variables
X = np.array([
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1]
])

# Dependent variable
Y = np.array([5, 8, 9, 12])

# Add intercept column
X_b = np.c_[np.ones(X.shape[0]), X]

# Calculate coefficients using pseudoinverse
beta = np.linalg.pinv(X_b) @ Y

# Extract coefficients
b0 = beta[0]
b1 = beta[1]
b2 = beta[2]

print("Intercept:", b0)
print("Coefficient X1:", b1)
print("Coefficient X2:", b2)

# Prediction
new_data = np.array([1, 1])
new_data_b = np.r_[1, new_data]

prediction = new_data_b @ beta

print("Prediction:", prediction)
```

### Expected Output

```text
Intercept: 5.0
Coefficient X1: 3.0
Coefficient X2: 4.0
Prediction: 12.0
```

**Important:** `np.linalg.pinv()` calculates the Moore-Penrose pseudoinverse. It is useful when a direct matrix inverse is unsuitable.

## 📌 12. Scikit-learn Implementation

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Features: X1 and X2
X = np.array([
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
    [2, 1],
    [1, 2],
    [2, 2],
    [3, 2],
    [2, 3],
    [3, 3]
])

# Target
Y = np.array([5, 8, 9, 12, 15, 16, 19, 22, 23, 26])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Model parameters
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict new record
new_data = np.array([[4, 3]])

print("New Prediction:", model.predict(new_data))
```

### Important Methods

| Method | Purpose |
|---|---|
| `LinearRegression()` | Create model |
| `fit()` | Train model |
| `predict()` | Predict values |
| `coef_` | Return feature coefficients |
| `intercept_` | Return intercept |
| `mean_squared_error()` | Calculate MSE |
| `mean_absolute_error()` | Calculate MAE |
| `r2_score()` | Calculate R² |

**Remember:** Scikit-learn expects a 2D feature array: rows represent observations and columns represent features.

## 📌 13. Formula-to-Code Mapping

| Concept | Formula | Python |
|---|---|---|
| Regression Equation | Ŷ = b₀ + b₁X₁ + b₂X₂ | `model.predict(X)` |
| Intercept | b₀ | `model.intercept_` |
| Coefficients | b₁, b₂ | `model.coef_` |
| Residual | Y − Ŷ | `Y - y_pred` |
| SSE | Σ(Y − Ŷ)² | `np.sum((Y-y_pred)**2)` |
| MSE | SSE / n | `mean_squared_error()` |
| R² | 1 − SSE/SST | `r2_score()` |

## 📌 14. Assumptions of Multiple Linear Regression

| Assumption | Meaning |
|---|---|
| Linearity | The conditional mean is linear in the model parameters |
| Independence | Errors/observations are independent |
| Homoscedasticity | Residual variance is approximately constant |
| Normality of Residuals | Important for classical inference |
| No Perfect Multicollinearity | No predictor is an exact linear combination of others |
| No influential outliers | Investigate observations with excessive influence |

**Important:** Assumptions should be checked using data exploration and residual diagnostics.

## 📌 15. Multicollinearity

### Definition

**Multicollinearity occurs when two or more independent variables have a strong linear relationship with each other.**

Example:

- X₁ = House Area in square feet.
- X₂ = House Area in square metres.

These features contain almost the same information.

### Why Is It a Problem?

- Coefficients can become unstable.
- It becomes difficult to separate individual feature effects.
- Standard errors can increase.
- Coefficient interpretation becomes less reliable.

### Common Detection Methods

- Correlation matrix.
- Variance Inflation Factor (VIF).
- Checking redundant features.

**Remember:** Multicollinearity affects coefficient interpretation and stability; it does not always destroy predictive performance.

## 📌 16. Advantages and Disadvantages

### Advantages

- Uses multiple input features.
- Easy to implement.
- Interpretable coefficients.
- Fast training.
- Useful as a baseline model.

### Disadvantages

- Sensitive to outliers.
- Multicollinearity can affect coefficients.
- Assumes a linear relationship in the predictors.
- May not capture complex nonlinear patterns.
- Requires careful feature selection and evaluation.

## 📌 17. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Using one feature only | That is Simple Linear Regression |
| Confusing X and Y | X = Inputs; Y = Target |
| Ignoring multicollinearity | Check feature relationships |
| Training on all data | Keep test data separate |
| Evaluating only on training data | Evaluate on unseen data |
| Ignoring data leakage | Fit preprocessing on training data only |
| Treating coefficients as causal effects | Regression association alone does not prove causation |

## 📌 18. Interview Questions

### Beginner Level

**Q1. What is Multiple Linear Regression?**

Answer: A supervised learning algorithm that predicts a continuous output using two or more independent variables.

**Q2. What is the equation?**

$$
\hat Y=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n
$$

**Q3. What is an independent variable?**

Answer: An input feature used to predict the target.

**Q4. What is a dependent variable?**

Answer: The output variable we want to predict.

**Q5. What is a coefficient?**

Answer: It represents the expected change in predicted output for a one-unit change in its feature, holding other features constant.

### Intermediate Level

**Q6. What is multicollinearity?**

Answer: A strong linear relationship among two or more independent variables.

**Q7. What is the difference between Simple and Multiple Linear Regression?**

Answer: Simple uses one input feature; Multiple uses two or more input features.

**Q8. What is OLS?**

Answer: A method that estimates coefficients by minimizing the sum of squared residuals.

### Scenario-Based

**Q9. You have house area, bedrooms and age. Which algorithm can you use?**

Answer: Multiple Linear Regression, if a linear model is suitable for the data.

**Q10. Your model has a high R² but unstable coefficients. What might be the reason?**

Answer: Multicollinearity may be present. Check correlations and VIF, and investigate redundant features.

## 📌 19. Practice Questions

### Conceptual Practice

1. Define Multiple Linear Regression.
2. Explain the difference between SLR and MLR.
3. What is an intercept?
4. What is a regression coefficient?
5. Explain multicollinearity.

### Manual Calculation

Given:

| X₁ | X₂ | Y |
|---:|---:|---:|
| 0 | 0 | 4 |
| 1 | 0 | 7 |
| 0 | 1 | 8 |
| 1 | 1 | 11 |

Calculate:

1. Intercept.
2. Coefficient of X₁.
3. Coefficient of X₂.
4. Regression equation.
5. Predict Y when X₁ = 2 and X₂ = 3.

### Python Practice

1. Create a dataset with three independent variables.
2. Implement Multiple Linear Regression using NumPy.
3. Train a Scikit-learn model.
4. Print intercept and coefficients.
5. Calculate MSE, MAE and R².
6. Predict a new record.

### Mini Project

**House Price Prediction Using Multiple Linear Regression**

Features:
- House Area
- Number of Bedrooms
- House Age

Target:
- House Price

Tasks:
1. Load a dataset.
2. Inspect missing values.
3. Explore feature relationships.
4. Split training and test data.
5. Train the model.
6. Predict house prices.
7. Evaluate performance.
8. Inspect coefficients and residuals.

## 📌 20. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Multiple Linear Regression | Uses multiple input features |
| X₁, X₂, X₃ | Independent variables |
| Y | Dependent variable |
| b₀ | Intercept |
| b₁, b₂ | Regression coefficients |
| OLS | Minimizes squared residuals |
| Residual | Actual − Predicted |
| MSE | Average squared error |
| R² | Explained variation relative to the mean baseline |
| Multicollinearity | Linear relationship among predictors |

### ⭐ Top 10 Important Points

1. **MLR uses two or more independent variables.**
2. **It predicts one continuous target variable.**
3. **It is a Supervised Learning algorithm.**
4. **b₀ represents the intercept.**
5. **b₁, b₂ and other coefficients represent feature effects, holding other features constant.**
6. **OLS estimates the coefficients.**
7. **Residual = Actual − Predicted.**
8. **MSE measures average squared error.**
9. **R² measures explained variation relative to a mean baseline.**
10. **Always check multicollinearity and evaluate on unseen data.**

## 📌 21. Important Formulas – Final Revision

### Regression Equation

$$
\boxed{\hat Y=b_0+b_1X_1+\cdots+b_nX_n}
$$

### OLS Matrix Solution

$$
\boxed{\hat{\beta}=(X^TX)^{-1}X^TY}
$$

### Residual

$$
\boxed{e_i=Y_i-\hat Y_i}
$$

### SSE

$$
\boxed{SSE=\sum(Y_i-\hat Y_i)^2}
$$

### MSE

$$
\boxed{MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2}
$$

### R²

$$
\boxed{R^2=1-\frac{SSE}{SST}}
$$

## 📌 22. Learning Resources

- [Scikit-learn Linear Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Scikit-learn Linear Models Guide](https://scikit-learn.org/stable/modules/linear_model.html)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [StatQuest YouTube Channel](https://www.youtube.com/@statquest)

## 📌 23. Self-Assessment Checklist

- [ ] I understand Multiple Linear Regression.
- [ ] I know the difference between SLR and MLR.
- [ ] I can identify multiple independent variables.
- [ ] I understand the regression equation.
- [ ] I understand coefficients and intercept.
- [ ] I can calculate predictions manually.
- [ ] I understand OLS.
- [ ] I understand residuals and MSE.
- [ ] I understand R².
- [ ] I understand multicollinearity.
- [ ] I can implement MLR using NumPy.
- [ ] I can implement MLR using Scikit-learn.

---

## 🎯 FINAL MEMORY TRICK

**Multiple Linear Regression = MULTIPLE INPUTS + ONE OUTPUT + LINEAR EQUATION**

- **X₁, X₂, X₃:** Inputs.
- **Y:** Actual output.
- **b₀:** Intercept.
- **b₁, b₂, b₃:** Coefficients.
- **OLS:** Finds coefficients by minimizing squared errors.
- **MSE:** Measures average squared error.
- **R²:** Measures explained variation relative to the mean baseline.

### 🧠 One-Sentence Summary

**Multiple Linear Regression predicts one continuous numerical output using two or more independent variables by estimating the best-fitting linear relationship between the features and target.**

### NEXT CHAPTER

**CHAPTER 05 – REGULARIZATION: L1 (LASSO) AND L2 (RIDGE)**