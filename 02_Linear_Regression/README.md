# 📘 CHAPTER 02: LINEAR REGRESSION

> 🎯 **Main Goal:** Understand how Linear Regression predicts a continuous numerical value by finding the best-fit line between input and output variables.

---

## 📌 1. What is Linear Regression?

### Definition

**Linear Regression is a Supervised Machine Learning algorithm used to predict a continuous numerical value by identifying the linear relationship between independent and dependent variables.**

**Important words:**
- **Supervised Learning:** Learning from labelled data.
- **Independent Variable (X):** Input or feature.
- **Dependent Variable (Y):** Output or target.
- **Continuous Value:** A numerical value that can have decimal values.
- **Linear Relationship:** A relationship that can be represented approximately by a straight line.

### తెలుగు వివరణ

**Linear Regression అనేది ఒక Supervised Machine Learning Algorithm.** ఇది గత డేటాలోని సంబంధాన్ని గుర్తించి, కొత్త Input ఆధారంగా ఒక Numerical Output ను Predict చేస్తుంది.

**Example:** ఇంటి విస్తీర్ణం ఆధారంగా ఇంటి ధరను అంచనా వేయడం.

| House Area (X) | Price (Y) |
|---:|---:|
| 800 sq.ft | ₹30 Lakhs |
| 1000 sq.ft | ₹40 Lakhs |
| 1200 sq.ft | ₹50 Lakhs |
| 1400 sq.ft | ₹60 Lakhs |
| 1600 sq.ft | ₹70 Lakhs |

**Observation:** Generally, as house area increases, house price also increases.

---

## 📌 2. Why Do We Use Linear Regression?

We use Linear Regression when:
- We want to **predict numerical values**.
- We want to understand the **relationship between variables**.
- We want to estimate future values using historical data.
- The relationship between input and output is approximately linear.

**Real-world applications:**

| Application | Input (X) | Output (Y) |
|---|---|---|
| House Price Prediction | House Area | House Price |
| Salary Prediction | Experience | Salary |
| Sales Prediction | Advertising Cost | Sales |
| Temperature Prediction | Time | Temperature |
| Demand Prediction | Product Price | Demand |

---

## 📌 3. Important Terminology

| Term | Definition | Easy Meaning |
|---|---|---|
| Independent Variable (X) | Input variable | Feature |
| Dependent Variable (Y) | Output variable | Target |
| Slope (m) | Change in Y for one-unit change in X | Line direction |
| Intercept (c) | Predicted Y when X = 0 | Starting value |
| Prediction (Ŷ) | Model's estimated output | Expected value |
| Residual | Actual value minus predicted value | Prediction error |
| Best-Fit Line | Line that minimizes squared residuals | Best matching line |
| OLS | Ordinary Least Squares | Error minimization method |
| SSE | Sum of Squared Errors | Total squared error |
| MSE | Mean Squared Error | Average squared error |
| Cost Function | Function measuring model error | Error measurement |

**Remember:**
- **X = Input**
- **Y = Actual Output**
- **Ŷ = Predicted Output**
- **Residual = Y − Ŷ**
- **Slope = m**
- **Intercept = c**

### తెలుగు వివరణ

- **X:** మోడల్‌కు ఇచ్చే Input.
- **Y:** మన దగ్గర ఉన్న అసలు Output.
- **Ŷ:** మోడల్ అంచనా వేసిన Output.
- **Residual:** అసలు విలువకు, అంచనా విలువకు మధ్య ఉన్న తేడా.
- **Slope:** X మారినప్పుడు Y ఎంత మారుతుందో తెలియజేస్తుంది.
- **Intercept:** X విలువ సున్నా అయినప్పుడు అంచనా వేసిన Y విలువ.

---

## 📌 4. Linear Regression Equation

### ⭐ Most Important Formula

$$
\boxed{\hat{Y}=mX+c}
$$

Where:

| Symbol | Meaning |
|---|---|
| Ŷ | Predicted Output |
| m | Slope |
| X | Input Feature |
| c | Y-intercept |

**Important sentence:** The Linear Regression equation represents a straight line that predicts the output based on the input.

### Example

Suppose:

- m = 0.05
- c = -10
- X = 1300

$$
\hat{Y}=0.05(1300)-10
$$

$$
\hat{Y}=65-10
$$

$$
\boxed{\hat{Y}=55}
$$

**Answer: Predicted house price = ₹55 Lakhs.**

---

## 📌 5. Understanding Slope (m)

### Definition

**Slope represents the change in the predicted output (Y) for every one-unit increase in input (X).**

### Formula

$$
\boxed{m=\frac{\Delta Y}{\Delta X}}
$$

For two points:

$$
m=\frac{Y_2-Y_1}{X_2-X_1}
$$

### Types of Slope

| Type | Meaning |
|---|---|
| Positive Slope (+) | X increases, Y increases |
| Negative Slope (−) | X increases, Y decreases |
| Zero Slope (0) | Y remains constant |

**Important:** The sign of the slope tells us the direction of the relationship.

### తెలుగు వివరణ

**Slope అనేది X లో ఒక యూనిట్ మార్పు వచ్చినప్పుడు Y లో ఎంత మార్పు వస్తుందో తెలియజేస్తుంది.**

- Positive Slope: X పెరిగితే Y కూడా పెరుగుతుంది.
- Negative Slope: X పెరిగితే Y తగ్గుతుంది.
- Zero Slope: X మారినా Y స్థిరంగా ఉంటుంది.

---

## 📌 6. Understanding Intercept (c)

### Definition

**Intercept is the predicted value of Y when X is equal to zero.**

### Formula

$$
\boxed{c=\bar{Y}-m\bar{X}}
$$

Where:

- Ȳ = Mean of Y
- X̄ = Mean of X
- m = Slope

**Important sentence:** The intercept is where the regression line crosses the Y-axis.

---

## 📌 7. Best-Fit Line

**A Best-Fit Line is the line that minimizes the sum of squared differences between actual and predicted values.**

### Important concepts

- A regression line represents the relationship between X and Y.
- The line should be as close as possible to the observed data points.
- The distance between an actual point and its predicted point is called a **Residual**.
- Ordinary Least Squares (OLS) finds the line by minimizing the **Sum of Squared Residuals**.

### తెలుగు వివరణ

Best-Fit Line అంటే డేటాలోని పాయింట్లకు సాధ్యమైనంత దగ్గరగా ఉండే సరైన రేఖ. ఈ రేఖను కనుగొనడానికి మోడల్ Prediction Errors ను పరిశీలిస్తుంది.

---

## 📌 8. Ordinary Least Squares (OLS)

### Definition

**Ordinary Least Squares (OLS) is a mathematical method used to find the regression line by minimizing the sum of squared residuals.**

### ⭐ Slope Formula

$$
\boxed{
m=\frac{\sum(X_i-\bar X)(Y_i-\bar Y)}
{\sum(X_i-\bar X)^2}
}
$$

### ⭐ Intercept Formula

$$
\boxed{c=\bar Y-m\bar X}
$$

**Remember:** OLS calculates the slope and intercept of the best-fit linear regression line.

### Formula symbols

| Symbol | Meaning |
|---|---|
| Xi | Individual X value |
| Yi | Individual Y value |
| X̄ | Mean of X |
| Ȳ | Mean of Y |
| Σ | Summation |
| m | Slope |
| c | Intercept |

---

## 📌 9. Manual Calculation – Step by Step

### Given Dataset

| X (Area) | Y (Price) |
|---:|---:|
| 800 | 30 |
| 1000 | 40 |
| 1200 | 50 |
| 1400 | 60 |
| 1600 | 70 |

### Step 1: Calculate Mean

$$
\bar X=\frac{800+1000+1200+1400+1600}{5}
$$

$$
\boxed{\bar X=1200}
$$

$$
\bar Y=\frac{30+40+50+60+70}{5}
$$

$$
\boxed{\bar Y=50}
$$

### Step 2: Prepare Calculation Table

| X | Y | X − X̄ | Y − Ȳ | Product | (X − X̄)² |
|---:|---:|---:|---:|---:|---:|
| 800 | 30 | -400 | -20 | 8000 | 160000 |
| 1000 | 40 | -200 | -10 | 2000 | 40000 |
| 1200 | 50 | 0 | 0 | 0 | 0 |
| 1400 | 60 | 200 | 10 | 2000 | 40000 |
| 1600 | 70 | 400 | 20 | 8000 | 160000 |
| **Total** | | **0** | **0** | **20000** | **400000** |

### Step 3: Calculate Slope

$$
m=\frac{20000}{400000}
$$

$$
\boxed{m=0.05}
$$

### Step 4: Calculate Intercept

$$
c=\bar Y-m\bar X
$$

$$
c=50-(0.05\times1200)
$$

$$
\boxed{c=-10}
$$

### Step 5: Final Regression Equation

$$
\boxed{\hat Y=0.05X-10}
$$

### Step 6: Predict House Price

For X = 1300:

$$
\hat Y=0.05(1300)-10
$$

$$
\boxed{\hat Y=55}
$$

**Final Answer: ₹55 Lakhs.**

**Important:** This dataset follows a perfect straight-line relationship, so its OLS predictions have zero residual error.

---

## 📌 10. Residual and Prediction Error

### Definition

**Residual is the difference between the actual value and the predicted value.**

### ⭐ Formula

$$
\boxed{e_i=Y_i-\hat Y_i}
$$

Where:

- Yi = Actual value
- Ŷi = Predicted value
- ei = Residual

### Example

| Actual (Y) | Predicted (Ŷ) | Residual |
|---:|---:|---:|
| 30 | 32 | -2 |
| 40 | 40 | 0 |
| 50 | 48 | 2 |
| 60 | 56 | 4 |
| 70 | 64 | 6 |

**Remember:**
- Positive residual: Actual value is greater than predicted value.
- Negative residual: Actual value is smaller than predicted value.
- Zero residual: Actual and predicted values are equal.

---

## 📌 11. Sum of Squared Errors (SSE)

### Definition

**SSE is the sum of all squared residuals.**

### ⭐ Formula

$$
\boxed{SSE=\sum(Y_i-\hat Y_i)^2}
$$

Using the previous example:

| Residual | Squared Residual |
|---:|---:|
| -2 | 4 |
| 0 | 0 |
| 2 | 4 |
| 4 | 16 |
| 6 | 36 |

$$
SSE=4+0+4+16+36
$$

$$
\boxed{SSE=60}
$$

**Important:** Squaring prevents positive and negative residuals from cancelling each other out.

---

## 📌 12. Mean Squared Error (MSE)

### Definition

**Mean Squared Error measures the average squared difference between actual and predicted values.**

### ⭐ Formula

$$
\boxed{MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2}
$$

Where:

- n = Number of observations
- Yi = Actual value
- Ŷi = Predicted value

### Calculation

$$
MSE=\frac{SSE}{n}
$$

$$
MSE=\frac{60}{5}
$$

$$
\boxed{MSE=12}
$$

**Important:** A lower MSE generally indicates smaller squared prediction errors on the same evaluation dataset.

**Remember:** MSE is always non-negative. Its value is zero when every prediction is exactly correct.

---

## 📌 13. Cost Function

### Definition

**A Cost Function measures how far the model's predictions are from the actual values.**

For Linear Regression, we commonly use:

$$
\boxed{
J(m,c)=\frac{1}{n}\sum_{i=1}^{n}
(Y_i-(mX_i+c))^2
}
$$

**Main objective:**

$$
\boxed{\text{Minimize the Cost Function}}
$$

### తెలుగు వివరణ

Cost Function అనేది మోడల్ చేసిన Predictions ఎంత తప్పుగా ఉన్నాయో కొలుస్తుంది. Linear Regression లో Error తక్కువగా వచ్చే Slope మరియు Intercept ను కనుగొనడం ప్రధాన లక్ష్యం.

---

## 📌 14. Linear Regression Workflow

```text
              Dataset
                  |
                  v
          Identify X and Y
                  |
                  v
          Prepare the Data
                  |
                  v
        Split Train and Test
                  |
                  v
          Train the Model
                  |
                  v
          Find Best-Fit Line
                  |
                  v
             Prediction
                  |
                  v
          Model Evaluation
                  |
                  v
             Final Result
```

**Important steps:**

1. **Data Collection:** Collect the dataset.
2. **Data Preprocessing:** Clean and prepare the data.
3. **Feature Selection:** Identify X and Y.
4. **Train-Test Split:** Divide the dataset.
5. **Model Training:** Learn the relationship.
6. **Prediction:** Predict new values.
7. **Evaluation:** Measure model performance.

---

## 📌 15. Python Implementation From Scratch

### Using NumPy

```python
import numpy as np

# Input data
X = np.array([800, 1000, 1200, 1400, 1600])

# Actual output
Y = np.array([30, 40, 50, 60, 70])

# Calculate mean
X_mean = np.mean(X)
Y_mean = np.mean(Y)

# Calculate slope
numerator = np.sum((X - X_mean) * (Y - Y_mean))
denominator = np.sum((X - X_mean) ** 2)

m = numerator / denominator

# Calculate intercept
c = Y_mean - (m * X_mean)

# Regression equation
print("Slope:", m)
print("Intercept:", c)

# Prediction
new_X = 1300
prediction = m * new_X + c

print("Predicted Price:", prediction)
```

### Expected Output

```text
Slope: 0.05
Intercept: -10.0
Predicted Price: 55.0
```

**Important:** This implementation calculates Linear Regression using the OLS formulas without using Scikit-learn.

---

## 📌 16. Visualize Linear Regression

```python
import numpy as np
import matplotlib.pyplot as plt

X = np.array([800, 1000, 1200, 1400, 1600])
Y = np.array([30, 40, 50, 60, 70])

# Calculate slope and intercept
m = 0.05
c = -10

# Predict values
Y_pred = m * X + c

# Plot actual data
plt.scatter(X, Y, label="Actual Data")

# Plot regression line
plt.plot(X, Y_pred, color="red", label="Best Fit Line")

plt.xlabel("House Area")
plt.ylabel("House Price")
plt.title("Linear Regression")
plt.legend()
plt.show()
```

**Graph understanding:**
- **Scatter Plot:** Shows actual data points.
- **Regression Line:** Shows predicted values.
- **Distance from the line:** Represents residual error.

---

## 📌 17. Scikit-learn Implementation

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Dataset
X = np.array([
    [800], [1000], [1200], [1400], [1600],
    [1800], [2000], [2200], [2400], [2600]
])

Y = np.array([30, 40, 50, 60, 70, 80, 90, 100, 110, 120])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Slope:", model.coef_)
print("Intercept:", model.intercept_)

print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

### Important Scikit-learn Methods

| Method | Purpose |
|---|---|
| `train_test_split()` | Splits data |
| `LinearRegression()` | Creates model |
| `fit()` | Trains model |
| `predict()` | Predicts output |
| `coef_` | Returns slope coefficients |
| `intercept_` | Returns intercept |
| `mean_squared_error()` | Calculates MSE |
| `mean_absolute_error()` | Calculates MAE |
| `r2_score()` | Calculates R² |

**Important:** The example dataset is perfectly linear. It is useful for learning, but its evaluation scores should not be treated as evidence of real-world model performance.

---

## 📌 18. Formula-to-Code Mapping

| Mathematical Concept | Formula | Python |
|---|---|---|
| Mean of X | X̄ | `np.mean(X)` |
| Mean of Y | Ȳ | `np.mean(Y)` |
| Slope | m | `numerator / denominator` |
| Intercept | c | `Y_mean - m * X_mean` |
| Prediction | Ŷ = mX + c | `m * X + c` |
| Residual | Y − Ŷ | `Y - Y_pred` |
| SSE | Σ(Y − Ŷ)² | `np.sum((Y-Y_pred)**2)` |
| MSE | SSE / n | `np.mean((Y-Y_pred)**2)` |

**Remember:** Every important Linear Regression formula has a corresponding Python implementation.

---

## 📌 19. Assumptions of Linear Regression

| Assumption | Meaning |
|---|---|
| Linearity | Relationship between X and Y is linear |
| Independence | Observations or errors are independent |
| Homoscedasticity | Residual variance is approximately constant |
| Normality of Residuals | Residuals are approximately normal for classical inference |
| No Perfect Multicollinearity | Predictors are not perfectly linearly dependent |

**Important:** These assumptions matter particularly when interpreting coefficients and performing statistical inference.

### తెలుగు వివరణ

Linear Regression సరిగ్గా పనిచేయడానికి కొన్ని ముఖ్యమైన Assumptions ఉంటాయి. ముఖ్యంగా Variables మధ్య Linear Relationship ఉండాలి. అలాగే Residuals యొక్క ప్రవర్తనను పరిశీలించాలి.

---

## 📌 20. Advantages and Disadvantages

### Advantages

- **Simple and easy to understand.**
- Easy to implement.
- Fast training.
- Highly interpretable.
- Useful as a baseline model.

### Disadvantages

- Cannot naturally capture complex nonlinear relationships.
- Sensitive to outliers.
- Performance depends on data quality.
- May underperform when the true relationship is nonlinear.
- Multicollinearity can make coefficient interpretation difficult.

---

## 📌 21. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Confusing X and Y | X = Input, Y = Actual Output |
| Confusing Y and Ŷ | Y = Actual, Ŷ = Predicted |
| Wrong slope formula | Use OLS formula carefully |
| Ignoring outliers | Examine unusual observations |
| Evaluating only on training data | Use unseen test data |
| Data leakage | Do not use test information during training |
| Assuming correlation means causation | Association does not prove causation |

**Most Important:** Always evaluate your model on unseen test data, not only on training data.

---

## 📌 22. Interview Questions

### 🟢 Beginner Level

**Q1. What is Linear Regression?**

**Answer:** Linear Regression is a supervised learning algorithm used to predict continuous numerical values by finding a linear relationship between input and output variables.

**Q2. What is the equation of Linear Regression?**

**Answer:**

$$
\hat Y=mX+c
$$

**Q3. What is a slope?**

**Answer:** Slope represents the change in predicted Y for a one-unit change in X.

**Q4. What is an intercept?**

**Answer:** Intercept is the predicted value of Y when X is zero.

**Q5. What is a residual?**

**Answer:** Residual is the difference between actual and predicted values.

$$
e=Y-\hat Y
$$

### 🟡 Intermediate Level

**Q6. What is OLS?**

**Answer:** Ordinary Least Squares is a method that finds the regression line by minimizing the sum of squared residuals.

**Q7. What is MSE?**

**Answer:** MSE is the average of squared differences between actual and predicted values.

**Q8. What is a Best-Fit Line?**

**Answer:** It is the regression line that minimizes the sum of squared residuals.

### 🔴 Scenario-Based

**Q9. Your Linear Regression model predicts house prices poorly. What will you check?**

**Answer:**
- Check data quality.
- Check outliers.
- Examine the relationship between features and target.
- Check Linear Regression assumptions.
- Evaluate using suitable metrics.
- Consider nonlinear models if the relationship is nonlinear.

**Q10. What happens if you use a nonlinear dataset in Linear Regression?**

**Answer:** A straight-line model may not capture the underlying pattern, resulting in larger prediction errors.

---

## 📌 23. Practice Questions

### Conceptual Questions

1. What is Linear Regression?
2. What is the difference between X and Y?
3. Explain Slope and Intercept.
4. What is OLS?
5. What is a Residual?

### Manual Calculation

Given:

| X | Y |
|---:|---:|
| 2 | 5 |
| 4 | 9 |
| 6 | 13 |
| 8 | 17 |

1. Calculate X̄ and Ȳ.
2. Calculate Slope (m).
3. Calculate Intercept (c).
4. Write the Regression Equation.
5. Predict Y when X = 10.

### Python Coding

1. Implement Linear Regression using NumPy.
2. Calculate Slope and Intercept.
3. Predict a new value.
4. Calculate Residuals and MSE.
5. Visualize the Best-Fit Line.

### Mini Project

**House Price Prediction Using Linear Regression**

Tasks:
1. Load a house-price dataset.
2. Identify input features and target.
3. Perform data preprocessing.
4. Split the dataset.
5. Train a Linear Regression model.
6. Predict house prices.
7. Evaluate the model.
8. Visualize actual vs predicted values.

---

## 📌 24. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Linear Regression | Predict continuous values |
| X | Input / Feature |
| Y | Actual Output / Target |
| Ŷ | Predicted Output |
| Slope | Change in Y for one-unit change in X |
| Intercept | Predicted Y when X = 0 |
| Regression Equation | Ŷ = mX + c |
| OLS | Minimizes squared residuals |
| Residual | Y − Ŷ |
| SSE | Sum of squared residuals |
| MSE | Average squared error |
| Cost Function | Measures prediction error |
| Best-Fit Line | Minimizes squared residuals |

### ⭐ Top 10 Important Points

1. **Linear Regression is a Supervised Learning algorithm.**
2. **It predicts continuous numerical values.**
3. **X represents the input feature.**
4. **Y represents the actual target.**
5. **Ŷ represents the predicted output.**
6. **Slope represents the rate of change.**
7. **Intercept represents the predicted Y when X = 0.**
8. **OLS minimizes the sum of squared residuals.**
9. **MSE measures average squared prediction error.**
10. **Always evaluate performance on unseen data.**

---

## 📌 25. Important Formulas – Final Revision

### 1. Regression Equation

$$
\boxed{\hat Y=mX+c}
$$

### 2. Slope

$$
\boxed{
m=\frac{\sum(X_i-\bar X)(Y_i-\bar Y)}
{\sum(X_i-\bar X)^2}
}
$$

### 3. Intercept

$$
\boxed{c=\bar Y-m\bar X}
$$

### 4. Residual

$$
\boxed{e_i=Y_i-\hat Y_i}
$$

### 5. SSE

$$
\boxed{SSE=\sum(Y_i-\hat Y_i)^2}
$$

### 6. MSE

$$
\boxed{MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2}
$$

### 7. Cost Function

$$
\boxed{
J(m,c)=\frac{1}{n}\sum_{i=1}^{n}
(Y_i-(mX_i+c))^2
}
$$

---

## 📌 26. Learning Resources

- **Scikit-learn Official Documentation:** [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- **Scikit-learn Linear Models:** [Linear Models Guide](https://scikit-learn.org/stable/modules/linear_model.html)
- **Google ML Crash Course:** [Machine Learning Course](https://developers.google.com/machine-learning/crash-course)
- **StatQuest:** [YouTube Channel](https://www.youtube.com/@statquest)
- **Telugu Linear Regression Tutorial:** [Watch on YouTube](https://www.youtube.com/watch?v=nPegVII6Z80)
- **Telugu Practical Implementation:** [Watch on YouTube](https://www.youtube.com/watch?v=6BbdrwBSh8U)

---

## 📌 27. Self-Assessment Checklist

- [ ] I understand Linear Regression.
- [ ] I understand Independent and Dependent Variables.
- [ ] I can explain Slope and Intercept.
- [ ] I can calculate Mean manually.
- [ ] I can calculate Slope manually.
- [ ] I can calculate Intercept manually.
- [ ] I understand OLS.
- [ ] I understand Residual and SSE.
- [ ] I can calculate MSE.
- [ ] I can implement Linear Regression using NumPy.
- [ ] I can implement Linear Regression using Scikit-learn.
- [ ] I can explain the Best-Fit Line.

---

## 🎯 FINAL MEMORY TRICK

**Linear Regression = Input + Best-Fit Line + Prediction**

- **X:** What we give.
- **Y:** What actually happened.
- **Ŷ:** What the model predicts.
- **m:** How much Y changes.
- **c:** Starting point of the line.
- **Residual:** Prediction mistake.
- **OLS:** Finds the best-fit line.
- **MSE:** Measures average squared error.

### 🧠 One-Sentence Summary

**Linear Regression learns the relationship between input and output variables by finding a best-fit straight line and uses that line to predict continuous numerical values.**

### తెలుగు సారాంశం

**Linear Regression అనేది Input మరియు Output మధ్య సంబంధాన్ని గుర్తించి, Best-Fit Line సహాయంతో కొత్త Numerical Values ను Predict చేసే Supervised Machine Learning Algorithm.**

---

**NEXT CHAPTER: CHAPTER 03 – SIMPLE LINEAR REGRESSION**

**Before moving to the next chapter, make sure you can calculate Slope, Intercept, Prediction, Residual and MSE manually.**