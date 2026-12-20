# 📘 అధ్యాయం 04: MULTIPLE LINEAR REGRESSION

## 📌 1. Multiple Linear Regression అంటే ఏమిటి?

### నిర్వచనం

**Multiple Linear Regression అనేది రెండు లేదా అంతకంటే ఎక్కువ Independent Variables ఉపయోగించి ఒక Continuous Numerical Output ను Predict చేసే Supervised Machine Learning Algorithm.**

### ఉదాహరణ: ఇంటి ధర అంచనా

ఒక ఇంటి ధర ఈ అంశాలపై ఆధారపడి ఉండవచ్చు:

- ఇంటి విస్తీర్ణం
- బెడ్‌రూమ్‌ల సంఖ్య
- ఇంటి వయస్సు
- నగరానికి దూరం

| విస్తీర్ణం | బెడ్‌రూమ్‌లు | వయస్సు | ధర |
|---:|---:|---:|---:|
| 800 | 2 | 10 | 35 లక్షలు |
| 1000 | 2 | 8 | 45 లక్షలు |
| 1200 | 3 | 5 | 60 లక్షలు |
| 1500 | 3 | 4 | 75 లక్షలు |
| 1800 | 4 | 2 | 95 లక్షలు |

**ముఖ్యమైన విషయం:** ఒకటి కంటే ఎక్కువ Input Features ఉపయోగించి ఒక Target Variable ను Predict చేయడమే Multiple Linear Regression.

## 📌 2. Simple vs Multiple Linear Regression

| Simple Linear Regression | Multiple Linear Regression |
|---|---|
| ఒక Input Feature | రెండు లేదా అంతకంటే ఎక్కువ Input Features |
| ఒక Independent Variable | అనేక Independent Variables |
| Ŷ = mX + c | Ŷ = b₀ + b₁X₁ + b₂X₂ + ... |
| Experience → Salary | Experience + Skills → Salary |

**గుర్తుంచుకోండి:** Multiple Linear Regression అనేది Simple Linear Regression యొక్క విస్తరించిన రూపం.

## 📌 3. ముఖ్యమైన Formula

$$
\boxed{\hat Y=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n}
$$

| Symbol | అర్థం |
|---|---|
| Ŷ | Predict చేసిన Output |
| b₀ | Intercept |
| b₁, b₂ | Regression Coefficients |
| X₁, X₂ | Input Features |
| n | Input Variables సంఖ్య |

**ముఖ్యమైన వాక్యం:** మిగతా Features విలువలను స్థిరంగా ఉంచినప్పుడు, ఒక Feature ఒక యూనిట్ పెరిగితే Predicted Output ఎంత మారుతుందో దాని Coefficient తెలియజేస్తుంది.

## 📌 4. Coefficients అర్థం చేసుకోవడం

ఉదాహరణ:

$$
\hat Y=10+5X_1+3X_2
$$

- Intercept = 10
- X₁ Coefficient = 5
- X₂ Coefficient = 3

**వివరణ:**
- X₁ ఒక యూనిట్ పెరిగితే Predicted Y విలువ 5 పెరుగుతుంది. X₂ స్థిరంగా ఉండాలి.
- X₂ ఒక యూనిట్ పెరిగితే Predicted Y విలువ 3 పెరుగుతుంది. X₁ స్థిరంగా ఉండాలి.

**Intercept:** అన్ని Input Variables సున్నా అయినప్పుడు Predict చేసే Y విలువ.

## 📌 5. Prediction Example

ఇచ్చినవి:

- X₁ = 4
- X₂ = 10

$$
\hat Y=10+5X_1+3X_2
$$

$$
=10+5(4)+3(10)
$$

$$
=10+20+30
$$

$$
\boxed{\hat Y=60}
$$

**Final Prediction = 60**

## 📌 6. OLS అంటే ఏమిటి?

### నిర్వచనం

**Ordinary Least Squares (OLS) అనేది Actual Values మరియు Predicted Values మధ్య Squared Errors మొత్తాన్ని కనిష్టం చేసే పద్ధతి.**

### Matrix Formula

$$
\boxed{\hat{\beta}=(X^TX)^{-1}X^TY}
$$

ఇక్కడ:

- X = Input Features Matrix
- Y = Target Values
- Xᵀ = Transpose
- β̂ = అంచనా వేసిన Coefficients

**గమనిక:** ఈ Formula కు అవసరమైన Matrix Inverse ఉన్నప్పుడు ఈ విధంగా నేరుగా పరిష్కరించవచ్చు. లేకపోతే Pseudoinverse వంటి పద్ధతులు ఉపయోగించవచ్చు.

## 📌 7. Manual Calculation

ఇచ్చిన Dataset:

| X₁ | X₂ | Y |
|---:|---:|---:|
| 0 | 0 | 5 |
| 1 | 0 | 8 |
| 0 | 1 | 9 |
| 1 | 1 | 12 |

మనకు కావలసిన Equation:

$$
\hat Y=b_0+b_1X_1+b_2X_2
$$

### Step 1: మొదటి Record

$$
5=b_0+b_1(0)+b_2(0)
$$

$$
b_0=5
$$

### Step 2: రెండవ Record

$$
8=5+b_1
$$

$$
b_1=3
$$

### Step 3: మూడవ Record

$$
9=5+b_2
$$

$$
b_2=4
$$

### Step 4: Final Equation

$$
\boxed{\hat Y=5+3X_1+4X_2}
$$

### Step 5: Prediction

X₁ = 1, X₂ = 1 అయినప్పుడు:

$$
\hat Y=5+3(1)+4(1)
$$

$$
\boxed{\hat Y=12}
$$

**Final Answer = 12**

ఈ ఉదాహరణలో Actual మరియు Predicted Values సమానంగా ఉన్నాయి.

## 📌 8. Residual, SSE, MSE

### Residual

$$
\boxed{e=Y-\hat Y}
$$

**Residual = Actual Value − Predicted Value**

### SSE

$$
\boxed{SSE=\sum(Y_i-\hat Y_i)^2}
$$

**SSE అనేది అన్ని Squared Errors మొత్తం.**

### MSE

$$
\boxed{MSE=\frac{1}{n}\sum(Y_i-\hat Y_i)^2}
$$

**MSE అనేది Squared Errors యొక్క Average.**

**గుర్తుంచుకోండి:** ఒకే Evaluation Dataset పై సాధారణంగా తక్కువ MSE అంటే తక్కువ Squared Prediction Errors.

## 📌 9. R² Score

### నిర్వచనం

**R² అనేది Target Variable లోని Variation లో మోడల్ ఎంత భాగాన్ని వివరించగలిగిందో తెలియజేసే Metric.**

$$
\boxed{R^2=1-\frac{SSE}{SST}}
$$

- R² = 1: Perfect Fit.
- R² = 0: Target Mean ను Predict చేయడంకంటే మెరుగైన ఫలితం లేదు.
- R² Negative: ఆ Evaluation Dataset పై Mean Prediction కంటే మోడల్ పనితీరు తక్కువగా ఉంది.

**ముఖ్యమైన విషయం:** R² ఎక్కువగా ఉన్నంత మాత్రాన మోడల్ తప్పకుండా మంచిదని లేదా Features వల్ల Target మారుతుందని నిరూపించబడదు.

## 📌 10. Python Implementation

```python
import numpy as np

# Input features
X = np.array([
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1]
])

# Target
Y = np.array([5, 8, 9, 12])

# Add intercept column
X_b = np.c_[np.ones(X.shape[0]), X]

# Calculate coefficients
beta = np.linalg.pinv(X_b) @ Y

print("Intercept:", beta[0])
print("Coefficients:", beta[1:])

# Prediction
new_data = np.array([1, 1])
new_data_b = np.r_[1, new_data]

prediction = new_data_b @ beta

print("Prediction:", prediction)
```

### Expected Output

```text
Intercept: 5.0
Coefficients: [3. 4.]
Prediction: 12.0
```

**ముఖ్యమైన విషయం:** NumPy ఉపయోగించి మనమే Multiple Linear Regression Coefficients ను లెక్కించాము.

## 📌 11. Scikit-learn Implementation

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

X = np.array([
    [0, 0], [1, 0], [0, 1], [1, 1],
    [2, 1], [1, 2], [2, 2], [3, 2],
    [2, 3], [3, 3]
])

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

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# New prediction
print("Prediction:", model.predict(np.array([[4, 3]])))
```

### ముఖ్యమైన Methods

| Method | ఉపయోగం |
|---|---|
| `LinearRegression()` | Model సృష్టించడం |
| `fit()` | Model Training |
| `predict()` | Prediction |
| `coef_` | Coefficients పొందడం |
| `intercept_` | Intercept పొందడం |
| `mean_squared_error()` | MSE లెక్కించడం |
| `mean_absolute_error()` | MAE లెక్కించడం |
| `r2_score()` | R² లెక్కించడం |

## 📌 12. Multicollinearity

### నిర్వచనం

**రెండు లేదా అంతకంటే ఎక్కువ Independent Variables మధ్య బలమైన Linear Relationship ఉన్నప్పుడు దానిని Multicollinearity అంటారు.**

ఉదాహరణ:

- X₁ = ఇంటి విస్తీర్ణం Square Feet లో.
- X₂ = అదే ఇంటి విస్తీర్ణం Square Metres లో.

ఈ రెండు Features దాదాపు ఒకే సమాచారాన్ని అందిస్తాయి.

### సమస్యలు

- Coefficients స్థిరంగా ఉండకపోవచ్చు.
- Features యొక్క ప్రత్యేక ప్రభావాన్ని అర్థం చేసుకోవడం కష్టమవుతుంది.
- Standard Errors పెరగవచ్చు.
- Coefficients అర్థం చేసుకోవడం కష్టమవుతుంది.

### గుర్తించే పద్ధతులు

- Correlation Matrix
- Variance Inflation Factor (VIF)
- Redundant Features పరిశీలించడం

**గుర్తుంచుకోండి:** Multicollinearity ప్రధానంగా Coefficients యొక్క Stability మరియు Interpretation పై ప్రభావం చూపుతుంది.

## 📌 13. Assumptions

| Assumption | అర్థం |
|---|---|
| Linearity | Features మరియు Target మధ్య Linear Relationship |
| Independence | Errors స్వతంత్రంగా ఉండాలి |
| Homoscedasticity | Residual Variance స్థిరంగా ఉండాలి |
| Normality of Residuals | Statistical Inference కోసం Residuals సుమారు Normal Distribution లో ఉండాలి |
| No Perfect Multicollinearity | Features మధ్య Perfect Linear Dependency ఉండకూడదు |

**ముఖ్యమైన విషయం:** Model ను ఉపయోగించే ముందు Data మరియు Residuals ను పరిశీలించాలి.

## 📌 14. Advantages and Disadvantages

### Advantages

- Multiple Input Features ఉపయోగించవచ్చు.
- సులభంగా అమలు చేయవచ్చు.
- Coefficients అర్థం చేసుకోవచ్చు.
- Training వేగంగా జరుగుతుంది.
- Baseline Model గా ఉపయోగపడుతుంది.

### Disadvantages

- Outliers వల్ల ప్రభావితమవుతుంది.
- Multicollinearity సమస్యలు రావచ్చు.
- Nonlinear Relationships ను సహజంగా నేర్చుకోలేదు.
- Data Quality పై ఆధారపడి ఉంటుంది.

## 📌 15. Interview Questions

### Beginner Level

**Q1. Multiple Linear Regression అంటే ఏమిటి?**

Answer: రెండు లేదా అంతకంటే ఎక్కువ Independent Variables ఉపయోగించి ఒక Continuous Output ను Predict చేసే Supervised Learning Algorithm.

**Q2. Equation ఏమిటి?**

$$
\hat Y=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n
$$

**Q3. Independent Variable అంటే ఏమిటి?**

Answer: Prediction కోసం ఉపయోగించే Input Feature.

**Q4. Dependent Variable అంటే ఏమిటి?**

Answer: మనం Predict చేయాలనుకునే Target.

**Q5. Coefficient అంటే ఏమిటి?**

Answer: మిగతా Features స్థిరంగా ఉన్నప్పుడు ఒక Feature ఒక యూనిట్ మారితే Predicted Output ఎంత మారుతుందో తెలియజేస్తుంది.

### Intermediate Level

**Q6. Multicollinearity అంటే ఏమిటి?**

Answer: రెండు లేదా అంతకంటే ఎక్కువ Independent Variables మధ్య బలమైన Linear Relationship ఉండటం.

**Q7. SLR మరియు MLR మధ్య తేడా ఏమిటి?**

Answer: SLR ఒక Input Feature ఉపయోగిస్తుంది. MLR రెండు లేదా అంతకంటే ఎక్కువ Input Features ఉపయోగిస్తుంది.

**Q8. OLS అంటే ఏమిటి?**

Answer: Squared Residuals మొత్తాన్ని కనిష్టం చేస్తూ Coefficients ను లెక్కించే పద్ధతి.

### Scenario-Based

**Q9. House Area, Bedrooms, Age వంటి Features ఉంటే ఏ Algorithm ఉపయోగిస్తారు?**

Answer: Linear Relationship సరిపోతే Multiple Linear Regression ఉపయోగించవచ్చు.

**Q10. R² ఎక్కువగా ఉన్నా Coefficients అస్థిరంగా ఉంటే కారణం ఏమిటి?**

Answer: Multicollinearity ఉండవచ్చు. Correlation మరియు VIF పరిశీలించాలి.

## 📌 16. Practice Questions

### Conceptual Questions

1. Multiple Linear Regression నిర్వచించండి.
2. SLR మరియు MLR మధ్య తేడా వివరించండి.
3. Intercept అంటే ఏమిటి?
4. Regression Coefficient అంటే ఏమిటి?
5. Multicollinearity అంటే ఏమిటి?

### Manual Calculation

ఇచ్చిన Dataset:

| X₁ | X₂ | Y |
|---:|---:|---:|
| 0 | 0 | 4 |
| 1 | 0 | 7 |
| 0 | 1 | 8 |
| 1 | 1 | 11 |

లెక్కించండి:

1. Intercept.
2. X₁ Coefficient.
3. X₂ Coefficient.
4. Regression Equation.
5. X₁ = 2, X₂ = 3 అయినప్పుడు Prediction.

### Python Practice

1. మూడు Independent Variables తో Dataset సృష్టించండి.
2. NumPy ఉపయోగించి MLR అమలు చేయండి.
3. Scikit-learn Model Train చేయండి.
4. Intercept మరియు Coefficients ప్రింట్ చేయండి.
5. MSE, MAE, R² లెక్కించండి.
6. కొత్త Record ను Predict చేయండి.

## 📌 17. Quick Revision

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Multiple Linear Regression | అనేక Input Features |
| X₁, X₂, X₃ | Independent Variables |
| Y | Dependent Variable |
| b₀ | Intercept |
| b₁, b₂ | Coefficients |
| OLS | Squared Errors తగ్గిస్తుంది |
| Residual | Actual − Predicted |
| MSE | Average Squared Error |
| R² | Explained Variation |
| Multicollinearity | Predictors మధ్య Linear Relationship |

### ⭐ ముఖ్యమైన 10 పాయింట్లు

1. **MLR లో రెండు లేదా అంతకంటే ఎక్కువ Input Features ఉంటాయి.**
2. **ఒక Continuous Target ను Predict చేస్తుంది.**
3. **ఇది Supervised Learning Algorithm.**
4. **b₀ అనేది Intercept.**
5. **b₁, b₂ అనేవి Coefficients.**
6. **OLS Coefficients ను లెక్కిస్తుంది.**
7. **Residual = Actual − Predicted.**
8. **MSE Average Squared Error ను కొలుస్తుంది.**
9. **R² Model వివరించే Variation ను తెలియజేస్తుంది.**
10. **Multicollinearity ను తప్పనిసరిగా పరిశీలించాలి.**

## 🎯 FINAL MEMORY TRICK

**Multiple Linear Regression = MULTIPLE INPUTS + ONE OUTPUT + LINEAR EQUATION**

- **X₁, X₂, X₃:** Inputs.
- **Y:** Actual Output.
- **b₀:** Intercept.
- **b₁, b₂:** Coefficients.
- **OLS:** Errors తగ్గించే పద్ధతి.
- **MSE:** Average Squared Error.
- **R²:** Model వివరించే Variation.

### ఒక వాక్యంలో సారాంశం

**Multiple Linear Regression అనేది రెండు లేదా అంతకంటే ఎక్కువ Input Features ఉపయోగించి ఒక Numerical Output ను Predict చేసే Supervised Machine Learning Algorithm.**

### తదుపరి అధ్యాయం

**CHAPTER 05 – REGULARIZATION: L1 (LASSO) AND L2 (RIDGE)**