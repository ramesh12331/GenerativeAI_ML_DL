# **📘 CHAPTER 03: SIMPLE LINEAR REGRESSION**



Chapter 03 of 21

Beginner Level



**Topic:** Simple Linear Regression (SLR)

**Learning Goal:** Understand how to predict a numerical output using **only ONE independent variable (X)**.

## **1. What is Simple Linear Regression?**

### **Definition**

**Simple Linear Regression is a Supervised Machine Learning algorithm used to predict a continuous numerical value using one independent variable and one dependent variable.**

**Important words:**

| Term                     | Meaning                                |
| ------------------------ | -------------------------------------- |
| Simple                   | Only one independent variable          |
| Linear                   | Straight-line relationship             |
| Regression               | Predicting continuous numerical values |
| Independent Variable (X) | Input feature                          |
| Dependent Variable (Y)   | Output or target                       |

### **తెలుగు వివరణ**

**Simple Linear Regression** అనేది ఒక Supervised Machine Learning Algorithm. ఇందులో కేవలం **ఒక Input Feature (X)** ఆధారంగా ఒక **Numerical Output (Y)** ను Predict చేస్తాము.

ఉదాహరణకు, ఒక వ్యక్తి ఎన్ని సంవత్సరాలు పని చేశాడో (Experience) ఆధారంగా అతని Salary ను అంచనా వేయడం.

[Regression Analysis - NashTech Blog](https://images.openai.com/static-rsc-4/XCre-0TsNx8SZq-9-XMDzhN-dGqU2-CueFkZac0d2NFBOU8BASHSUI-qgB4mjWNrSx_9cFOCF5pnyQXRKR3LBCueHy3GBTWYxKfJ0MmHetaYJieCEZFXwGd7U1nEG3FUPieQrPXPmghtBYWqoLqX6k1FeRcnV0M1SASccbCfu9o?purpose=inline)

[blog.nashtechglobal.com](https://blog.nashtechglobal.com/regression-analysis/?utm_source=chatgpt.com)

ఒక Input Feature ఆధారంగా Output ను అంచనా వేసే Straight Line.

## **2. Simple Linear Regression vs Linear Regression**

| Simple Linear Regression     | Multiple Linear Regression      |
| ---------------------------- | ------------------------------- |
| Uses **one input feature**   | Uses two or more input features |
| One independent variable     | Multiple independent variables  |
| Equation: Ŷ = mX + c         | Equation: Ŷ = b₀ + b₁X₁ + ...   |
| Example: Experience → Salary | Experience + Skills → Salary    |

**Remember:** Simple Linear Regression is a type of Linear Regression.

తెలుగులో: Simple Linear Regression లో ఒకే Input ఉంటుంది. Multiple Linear Regression లో రెండు లేదా అంతకంటే ఎక్కువ Inputs ఉంటాయి.

## **3. Simple Linear Regression Equation**

Most Important Formula

\\[ \boxed{\hat Y=mX+c} \\]

| Symbol | Meaning              |
| ------ | -------------------- |
| Ŷ      | Predicted Output     |
| X      | Independent Variable |
| m      | Slope                |
| c      | Intercept            |

**Important sentence:** The model learns the values of **Slope (m)** and **Intercept (c)** from the training data.

### **Example: Experience and Salary**

| Experience (X) | Salary (Y) |
| -------------- | ---------- |
| 1 year         | 20,000     |
| 2 years        | 30,000     |
| 3 years        | 40,000     |
| 4 years        | 50,000     |
| 5 years        | 60,000     |

We want to predict salary for 6 years of experience.

## **4. Understanding Independent and Dependent Variables**

**Independent Variable (X):** The variable used to make predictions.

**Dependent Variable (Y):** The variable we want to predict.

Example:

- X = Years of Experience
- Y = Salary

తెలుగు వివరణ:

- **X:** మనం మోడల్‌కు ఇచ్చే Input.
- **Y:** మోడల్ Predict చేయాల్సిన Output.

**Memory Trick:** X = Input, Y = Output.

## **5. Understanding Slope (m)**

### **Definition**

**Slope represents how much the predicted output changes when the input increases by one unit.**

### **Formula**

\\[ \boxed{m=\frac{\Delta Y}{\Delta X}} \\]

For two points:

\\[ m=\frac{Y_2-Y_1}{X_2-X_1} \\]

### **Example**

Using the first two records:

- X₁ = 1, Y₁ = 20,000
- X₂ = 2, Y₂ = 30,000

\\[ m=\frac{30000-20000}{2-1} \\]

\\[ \boxed{m=10000} \\]

**Interpretation:** For every additional year of experience, predicted salary increases by ₹10,000 in this example.

తెలుగు వివరణ: Experience ఒక సంవత్సరం పెరిగినప్పుడు Salary ₹10,000 పెరుగుతుందని Slope తెలియజేస్తుంది.

## **6. Understanding Intercept (c)**

### **Definition**

**Intercept is the predicted value of Y when X is zero.**

### **Formula**

\\[ \boxed{c=\bar Y-m\bar X} \\]

Using our dataset:

\\[ \bar X=\frac{1+2+3+4+5}{5}=3 \\]

\\[ \bar Y=\frac{20000+30000+40000+50000+60000}{5} =40000 \\]

\\[ c=40000-(10000\times3) \\]

\\[ \boxed{c=10000} \\]

**Interpretation:** The model predicts a salary of ₹10,000 when experience is zero. This is a mathematical model estimate, not necessarily a realistic starting salary.

## **7. Manual Calculation – Complete Example**

Important for Exams and Interviews

### **Given Dataset**

| X | Y      |
| - | ------ |
| 1 | 20,000 |
| 2 | 30,000 |
| 3 | 40,000 |
| 4 | 50,000 |
| 5 | 60,000 |

### **Step 1: Calculate Mean**

\\[ \bar X=3,\qquad \bar Y=40000 \\]

### **Step 2: Calculate Slope Using OLS**

\\[ m= \frac{\sum(X_i-\bar X)(Y_i-\bar Y)} {\sum(X_i-\bar X)^2} \\]

| X         | Y      | X − X̄ | Y − Ȳ   | Product     | (X − X̄)² |
| --------- | ------ | ------ | ------- | ----------- | --------- |
| 1         | 20,000 | -2     | -20,000 | 40,000      | 4         |
| 2         | 30,000 | -1     | -10,000 | 10,000      | 1         |
| 3         | 40,000 | 0      | 0       | 0           | 0         |
| 4         | 50,000 | 1      | 10,000  | 10,000      | 1         |
| 5         | 60,000 | 2      | 20,000  | 40,000      | 4         |
| **Total** |        | **0**  | **0**   | **100,000** | **10**    |

\\[ m=\frac{100000}{10} \\]

\\[ \boxed{m=10000} \\]

### **Step 3: Calculate Intercept**

\\[ c=\bar Y-m\bar X \\]

\\[ c=40000-(10000\times3) \\]

\\[ \boxed{c=10000} \\]

### **Step 4: Final Equation**

\\[ \boxed{\hat Y=10000X+10000} \\]

### **Step 5: Predict Salary for 6 Years**

\\[ \hat Y=10000(6)+10000 \\]

\\[ \boxed{\hat Y=70000} \\]

Final Prediction: ₹70,000

**Key takeaway:** The model uses one input variable (Experience) to predict one continuous output (Salary).

## **8. Prediction and Residual**

### **Prediction Formula**

\\[ \hat Y=mX+c \\]

### **Residual Formula**

\\[ \boxed{e=Y-\hat Y} \\]

Example:

- Actual Salary = ₹75,000
- Predicted Salary = ₹70,000

\\[ e=75000-70000 \\]

\\[ \boxed{e=5000} \\]

**Residual = ₹5,000**

తెలుగు వివరణ: అసలు Salary ₹75,000, మోడల్ అంచనా ₹70,000. కాబట్టి Prediction లో ₹5,000 తేడా ఉంది.

## **9. Python Implementation From Scratch**

### **Using NumPy**

```
import numpy as np# Independent variableX = np.array([1, 2, 3, 4, 5])# Dependent variableY = np.array([20000, 30000, 40000, 50000, 60000])# Calculate meanX_mean = np.mean(X)Y_mean = np.mean(Y)# Calculate slopenumerator = np.sum((X - X_mean) * (Y - Y_mean))denominator = np.sum((X - X_mean) ** 2)m = numerator / denominator# Calculate interceptc = Y_mean - (m * X_mean)# Print equation parametersprint("Slope:", m)print("Intercept:", c)# Predict salarynew_X = 6prediction = m * new_X + cprint("Predicted Salary:", prediction)
```

### **Expected Output**

```
Slope: 10000.0
Intercept: 10000.0
Predicted Salary: 70000.0
```

**Important:** This is a manual implementation of Simple Linear Regression using the OLS formulas.

## **10. Visualization Using Matplotlib**

```
import numpy as npimport matplotlib.pyplot as pltX = np.array([1, 2, 3, 4, 5])Y = np.array([20000, 30000, 40000, 50000, 60000])# Calculate slope and interceptm = 10000c = 10000# Predict valuesY_pred = m * X + c# Actual data pointsplt.scatter(X, Y, label="Actual Data")# Regression lineplt.plot(X, Y_pred, color="red", label="Regression Line")plt.xlabel("Years of Experience")plt.ylabel("Salary")plt.title("Simple Linear Regression")plt.legend()plt.show()
```

[Chapter 15 : Linear Regression Intuition | by Rahul Mishra(AI Engineer) | Coding Nexus | Medium](https://images.openai.com/static-rsc-4/05E_Q-K4aUFfHdK0_4TZR3JZF27w-k7vS6CeAtZ7vL1XIlIe64Cp48u-XxtrvJIQz70QtDmLlOJvCh8IbSihSmvBhIH1PQKbMtykU5TAj5sMECzGg8-cTjRTqmPZ0aBWdLtOzUF1dlV5_ow_ui_PP672Jeww2A8Z5PsBpNeLorc?purpose=inline)

[medium.com](https://medium.com/coding-nexus/chapter-15-linear-regression-intuition-a60dcac1bda9?utm_source=chatgpt.com)

**Graph Revision:**

- **X-axis:** Independent Variable.
- **Y-axis:** Dependent Variable.
- **Dots:** Actual observations.
- **Straight line:** Predicted relationship.

## **11. Scikit-learn Implementation**

```
import numpy as npfrom sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LinearRegressionfrom sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score# DatasetX = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)Y = np.array([    20000, 30000, 40000, 50000, 60000,    70000, 80000, 90000, 100000, 110000])# Split datasetX_train, X_test, y_train, y_test = train_test_split(    X, Y, test_size=0.2, random_state=42)# Create modelmodel = LinearRegression()# Train modelmodel.fit(X_train, y_train)# Predictiony_pred = model.predict(X_test)# Model parametersprint("Slope:", model.coef_[0])
```

### **Important Methods**

| Method                  | Purpose          |
| ----------------------- | ---------------- |
| `LinearRegression()`    | Create the model |
| `fit()`                 | Train the model  |
| `predict()`             | Predict output   |
| `coef_`                 | Get slope        |
| `intercept_`            | Get intercept    |
| `mean_squared_error()`  | Calculate MSE    |
| `mean_absolute_error()` | Calculate MAE    |
| `r2_score()`            | Calculate R²     |

**Important:** This dataset is perfectly linear and intended for practice. In real projects, always inspect data quality, test-set performance and whether extrapolating beyond the training range is reasonable.

## **12. Formula-to-Code Mapping**

| Concept    | Formula       | Python                    |
| ---------- | ------------- | ------------------------- |
| Mean X     | X̄            | `np.mean(X)`              |
| Mean Y     | Ȳ             | `np.mean(Y)`              |
| Slope      | m             | `numerator / denominator` |
| Intercept  | c             | `Y_mean - m * X_mean`     |
| Prediction | Ŷ = mX + c    | `m * X + c`               |
| Residual   | Y − Ŷ         | `Y - Y_pred`              |
| MSE        | Σ(Y − Ŷ)² / n | `np.mean((Y-Y_pred)**2)`  |

## **13. Assumptions of Simple Linear Regression**

| Assumption              | Explanation                                                |
| ----------------------- | ---------------------------------------------------------- |
| Linearity               | X and Y have a linear relationship                         |
| Independence            | Observations/errors are independent                        |
| Homoscedasticity        | Residual variance is approximately constant                |
| Normality of Residuals  | Residuals are approximately normal for classical inference |
| No influential outliers | Extreme observations should be investigated                |

**Remember:** A straight-line relationship should be appropriate for the data before relying on Simple Linear Regression.

## **14. Advantages and Disadvantages**

### **Advantages**

- **Easy to understand.**
- Simple implementation.
- Fast training.
- Easy to visualize.
- Coefficients are interpretable.

### **Disadvantages**

- Uses only **one independent variable**.
- Cannot naturally model complex nonlinear relationships.
- Sensitive to outliers.
- Poor predictions when the linear assumption is unsuitable.
- Extrapolation can be unreliable.

## **15. Common Mistakes**

| Mistake                              | Correct Understanding                     |
| ------------------------------------ | ----------------------------------------- |
| Using multiple features              | Simple Linear Regression uses one feature |
| Confusing X and Y                    | X = Input; Y = Target                     |
| Ignoring outliers                    | Examine influential observations          |
| Training on all data                 | Keep a separate test set                  |
| Confusing actual and predicted       | Y = Actual; Ŷ = Predicted                 |
| Assuming correlation means causation | Correlation does not prove causation      |

## **16. Interview Questions**

### **Beginner Level**

**Q1. What is Simple Linear Regression?**

Answer: It is a supervised learning algorithm that predicts a continuous numerical output using one independent variable.

**Q2. How many independent variables are used?**

Answer: Exactly one independent variable.

**Q3. What is the equation?**

Answer:

\\[ \hat Y=mX+c \\]

**Q4. What does slope represent?**

Answer: The change in predicted Y for a one-unit change in X.

**Q5. What is an intercept?**

Answer: The predicted Y value when X is zero.

### **Intermediate Level**

**Q6. What is the difference between Simple and Multiple Linear Regression?**

Answer: Simple Linear Regression uses one independent variable, while Multiple Linear Regression uses two or more.

**Q7. How do you calculate slope?**

Answer: Using the OLS formula based on deviations from the means of X and Y.

**Q8. Why do we use residuals?**

Answer: To measure the difference between actual and predicted values.

### **Scenario-Based**

**Q9. You have experience data and salary data. Which algorithm can you use?**

Answer: Simple Linear Regression, if the relationship is approximately linear.

**Q10. What happens if salary does not increase linearly with experience?**

Answer: A straight-line model may not fit well. We should inspect the data and consider transformations or nonlinear models.

## **17. Practice Questions**

### **Conceptual Practice**

1. Define Simple Linear Regression.
2. Explain independent and dependent variables.
3. What is the difference between Slope and Intercept?
4. Why is it called Simple Linear Regression?
5. Explain the role of OLS.

### **Manual Calculation**

Given:

| X | Y  |
| - | -- |
| 1 | 10 |
| 2 | 20 |
| 3 | 30 |
| 4 | 40 |

Calculate:

1. Mean of X.
2. Mean of Y.
3. Slope.
4. Intercept.
5. Regression equation.
6. Predict Y when X = 5.

### **Python Practice**

1. Implement SLR using NumPy.
2. Calculate slope and intercept.
3. Predict a new value.
4. Calculate residuals.
5. Visualize the regression line.

### **Mini Project**

**Student Study Hours vs Exam Marks Prediction**

- Input: Study Hours.
- Target: Exam Marks.
- Train a Simple Linear Regression model.
- Predict marks for new study hours.
- Visualize the regression line.
- Evaluate the predictions.

## **18. Quick Revision – Important Formulas**

| Formula                                                         | Purpose               |
| --------------------------------------------------------------- | --------------------- |
| \\(\hat Y=mX+c\\)                                               | Regression equation   |
| \\(m=\frac{\sum(X_i-\bar X)(Y_i-\bar Y)}{\sum(X_i-\bar X)^2}\\) | Slope                 |
| \\(c=\bar Y-m\bar X\\)                                          | Intercept             |
| \\(e=Y-\hat Y\\)                                                | Residual              |
| \\(MSE=\frac{\sum(Y-\hat Y)^2}{n}\\)                            | Average squared error |

### **⭐ Top 10 Points to Remember**

1. **SLR uses only one independent variable.**
2. **It is a Supervised Learning algorithm.**
3. **It predicts continuous numerical values.**
4. **X represents the input.**
5. **Y represents the actual output.**
6. **Slope represents the rate of change.**
7. **Intercept is the predicted Y when X = 0.**
8. **OLS finds the best-fit line.**
9. **Residual measures prediction error.**
10. **The equation is Ŷ = mX + c.**

## **19. Three Understanding Questions**

Try answering these before moving to the next chapter.

**Q1.** What is the main difference between Simple Linear Regression and Multiple Linear Regression?

**Q2.** If the slope is 5, what does it mean when X increases by one unit?

**Q3.** Given the equation Ŷ = 100X + 500, calculate the predicted output when X = 10.

## **🎯 Final Memory Trick**

**Simple Linear Regression = ONE Input + ONE Output + STRAIGHT LINE**

తెలుగు సారాంశం:

**Simple Linear Regression లో ఒకే Input Feature ఆధారంగా ఒక Numerical Output ను Straight Line ద్వారా Predict చేస్తాము.**

**Next Chapter: Chapter 04 – Multiple Linear Regression.**

**Study instruction:** First practise the manual calculation, then run the NumPy code, and finally run the Scikit-learn implementation. Move to the next chapter when you are comfortable with all three.