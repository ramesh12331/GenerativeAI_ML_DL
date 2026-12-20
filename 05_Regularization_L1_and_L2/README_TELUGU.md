# 📘 అధ్యాయం 05: REGULARIZATION – L1 (LASSO) AND L2 (RIDGE)

## 📌 1. Regularization అంటే ఏమిటి?

### నిర్వచనం

**Regularization అనేది Machine Learning లో Overfitting ను తగ్గించడానికి Model Loss Function కు Penalty ను జోడించే Technique.**

### ఎందుకు ఉపయోగిస్తాము?

కొన్నిసార్లు Model Training Data లోని అసలు Patterns తో పాటు Noise ను కూడా ఎక్కువగా నేర్చుకుంటుంది.

దీనివల్ల కొత్త Data పై Model సరిగ్గా పనిచేయకపోవచ్చు.

**Regularization Model Coefficients పై Penalty విధించి Model Complexity ను నియంత్రించడంలో సహాయపడుతుంది.**

## 📌 2. Overfitting అంటే ఏమిటి?

### నిర్వచనం

**Model Training Data ను చాలా ఎక్కువగా నేర్చుకొని, కొత్త Data పై సరిగ్గా పనిచేయలేకపోవడాన్ని Overfitting అంటారు.**

ఉదాహరణ:

| Dataset | Accuracy |
|---|---:|
| Training Data | 99% |
| Testing Data | 65% |

**వివరణ:** Training Data పై మంచి ఫలితం వస్తున్నా Testing Data పై తక్కువ ఫలితం వస్తోంది. ఇది Overfitting కు సంకేతం కావచ్చు.

### Underfitting vs Overfitting

| Underfitting | Good Fit | Overfitting |
|---|---|---|
| Model చాలా Simple | సరైన Patterns నేర్చుకుంటుంది | Noise ను కూడా నేర్చుకుంటుంది |
| Training Error ఎక్కువ | Training Error తక్కువ | Training Error చాలా తక్కువ |
| Testing Error ఎక్కువ | Testing Error తక్కువ | Testing Error ఎక్కువ |
| High Bias | Balanced | High Variance |

**ముఖ్యమైన విషయం:** Regularization Overfitting ను నియంత్రించడంలో సహాయపడుతుంది. కానీ Overfitting పూర్తిగా తొలగిపోతుందని హామీ ఇవ్వదు.

## 📌 3. Model Coefficients అంటే ఏమిటి?

Linear Regression Equation:

$$
\hat Y=b_0+b_1X_1+b_2X_2+b_3X_3
$$

ఇక్కడ:

- b₀ = Intercept
- b₁, b₂, b₃ = Model Coefficients

**ముఖ్యమైన విషయం:** Regularization సాధారణంగా Intercept ను మినహాయించి Model Coefficients పై Penalty విధిస్తుంది.

## 📌 4. L1 Regularization (LASSO)

### నిర్వచనం

**L1 Regularization ను LASSO (Least Absolute Shrinkage and Selection Operator) అని అంటారు. ఇది Coefficients యొక్క Absolute Values మొత్తాన్ని Penalty గా ఉపయోగిస్తుంది.**

### ⭐ Formula

$$
\boxed{
J(\beta)=MSE+\lambda\sum_{j=1}^{p}|\beta_j|
}
$$

ఇక్కడ:

| Symbol | అర్థం |
|---|---|
| MSE | Mean Squared Error |
| λ | Regularization Strength |
| βⱼ | Model Coefficient |
| p | Features సంఖ్య |
| \|βⱼ\| | Coefficient Absolute Value |

**ముఖ్యమైన విషయం:** L1 Regularization కొన్ని Coefficients ను ఖచ్చితంగా Zero చేయగలదు.

దీనివల్ల Feature Selection కు ఉపయోగపడుతుంది.

### ఉదాహరణ

Original Coefficients:

$$
[5,\ 3,\ 2,\ 1]
$$

L1 తరువాత ఇలా మారవచ్చు:

$$
[4.2,\ 2.1,\ 0,\ 0]
$$

**వివరణ:** Zero అయిన Features Prediction లో ఉపయోగించబడవు.

*ఈ సంఖ్యలు కేవలం ఉదాహరణ కోసం మాత్రమే.*

## 📌 5. L2 Regularization (RIDGE)

### నిర్వచనం

**L2 Regularization ను Ridge Regression అని అంటారు. ఇది Coefficients యొక్క Squared Values మొత్తాన్ని Penalty గా ఉపయోగిస్తుంది.**

### ⭐ Formula

$$
\boxed{
J(\beta)=MSE+\lambda\sum_{j=1}^{p}\beta_j^2
}
$$

**ముఖ్యమైన విషయం:** L2 Coefficients ను Zero వైపు తగ్గిస్తుంది. కానీ సాధారణంగా ఖచ్చితంగా Zero చేయదు.

### ఉదాహరణ

Original Coefficients:

$$
[5,\ 3,\ 2,\ 1]
$$

L2 తరువాత ఇలా మారవచ్చు:

$$
[4.1,\ 2.4,\ 1.5,\ 0.7]
$$

**వివరణ:** Coefficients చిన్నవిగా మారుతాయి. కానీ సాధారణంగా Zero కావు.

*ఈ సంఖ్యలు కేవలం ఉదాహరణ కోసం మాత్రమే.*

## 📌 6. L1 vs L2

| Feature | L1 (LASSO) | L2 (RIDGE) |
|---|---|---|
| Penalty | Absolute Values | Squared Values |
| Formula | λΣ\|βⱼ\| | λΣβⱼ² |
| Coefficients | Zero కావచ్చు | సాధారణంగా Zero కావు |
| Feature Selection | చేయగలదు | సాధారణంగా చేయదు |
| Model | Lasso | Ridge |
| ఉపయోగం | అవసరం లేని Features తొలగించడానికి | Coefficients తగ్గించడానికి |

### ⭐ గుర్తుంచుకునే Trick

- **L1 = Absolute = Feature Selection**
- **L2 = Square = Coefficient Shrinkage**

## 📌 7. Lambda (λ) అంటే ఏమిటి?

### నిర్వచనం

**Lambda అనేది Regularization Penalty ఎంత బలంగా ఉండాలో నిర్ణయించే Parameter.**

| Lambda | ప్రభావం |
|---|---|
| λ = 0 | Regularization Penalty ఉండదు |
| Small λ | Penalty తక్కువ |
| Large λ | Penalty ఎక్కువ |

**ముఖ్యమైన విషయం:**

- Lambda తక్కువగా ఉంటే Model కు ఎక్కువ స్వేచ్ఛ ఉంటుంది.
- Lambda పెరిగితే Coefficients పై Penalty పెరుగుతుంది.
- Lambda చాలా ఎక్కువైతే Underfitting రావచ్చు.

**గుర్తుంచుకోండి:** సరైన Lambda ను Validation లేదా Cross-Validation ద్వారా ఎంచుకోవాలి.

## 📌 8. Feature Scaling ఎందుకు అవసరం?

**L1 మరియు L2 Regularization లో Feature Scaling ముఖ్యమైనది.**

ఎందుకంటే Penalty Coefficients పరిమాణంపై ఆధారపడి ఉంటుంది.

ఉదాహరణ:

| Feature | విలువల పరిధి |
|---|---:|
| House Area | 1000–3000 |
| Bedrooms | 1–5 |
| Age | 1–30 |

Features వేర్వేరు Scales లో ఉన్నప్పుడు Regularization వాటి Coefficients పై వేర్వేరు ప్రభావం చూపవచ్చు.

**ముఖ్యమైన విషయం:** StandardScaler ను Training Data పై మాత్రమే Fit చేయాలి. Pipeline ఉపయోగించడం ద్వారా Data Leakage నివారించవచ్చు.

## 📌 9. Python Implementation – L1 (LASSO)

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score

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

# Pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", Lasso(alpha=0.1))
])

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

print("Coefficients:", model.named_steps["lasso"].coef_)
```

**ముఖ్యమైన Methods:**

| Method | ఉపయోగం |
|---|---|
| `Lasso()` | L1 Model సృష్టిస్తుంది |
| `alpha` | Penalty Strength నిర్ణయిస్తుంది |
| `fit()` | Training |
| `predict()` | Prediction |
| `coef_` | Coefficients |

## 📌 10. Python Implementation – L2 (RIDGE)

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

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

# Pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0))
])

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

print("Coefficients:", model.named_steps["ridge"].coef_)
```

**ముఖ్యమైన Methods:**

| Method | ఉపయోగం |
|---|---|
| `Ridge()` | L2 Model సృష్టిస్తుంది |
| `alpha` | Penalty Strength నిర్ణయిస్తుంది |
| `fit()` | Training |
| `predict()` | Prediction |
| `coef_` | Coefficients |

## 📌 11. Formula-to-Code Mapping

| Concept | Formula | Python |
|---|---|---|
| L1 | λΣ\|βⱼ\| | `Lasso(alpha=...)` |
| L2 | λΣβⱼ² | `Ridge(alpha=...)` |
| Lambda | Penalty Strength | `alpha` |
| Feature Scaling | Standardization | `StandardScaler()` |
| Training | Model Fit | `model.fit()` |
| Prediction | Output Estimate | `model.predict()` |

**గుర్తుంచుకోండి:** Scikit-learn లో Regularization Strength ను `alpha` అనే Parameter ద్వారా ఇస్తాము.

## 📌 12. Advantages and Disadvantages

### L1 – LASSO

**Advantages**
- Automatic Feature Selection చేయగలదు.
- Sparse Model ను తయారు చేయగలదు.
- అవసరం లేని Features ను తొలగించడంలో సహాయపడుతుంది.

**Disadvantages**
- Highly Correlated Features లో ఒకదాన్ని మాత్రమే ఎంచుకోవచ్చు.
- Feature Selection స్థిరంగా ఉండకపోవచ్చు.
- Alpha ను సరిగ్గా ఎంచుకోవాలి.

### L2 – RIDGE

**Advantages**
- పెద్ద Coefficients ను తగ్గిస్తుంది.
- Correlated Features ఉన్నప్పుడు ఉపయోగపడుతుంది.
- Coefficients స్థిరంగా ఉండటానికి సహాయపడుతుంది.

**Disadvantages**
- సాధారణంగా Features ను పూర్తిగా తొలగించదు.
- Sparse Model ను సాధారణంగా తయారు చేయదు.
- Alpha ను Tune చేయాలి.

## 📌 13. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| L1 మరియు L2 కలపడం | L1 = Absolute; L2 = Square |
| Feature Scaling చేయకపోవడం | Regularized Models కు Scaling ముఖ్యం |
| Alpha చాలా ఎక్కువగా పెట్టడం | Underfitting రావచ్చు |
| Test Data తో Alpha ఎంచుకోవడం | Validation లేదా Cross-Validation ఉపయోగించాలి |
| Split కు ముందు Scaling | Training Data పై మాత్రమే Fit చేయాలి |
| L2 Coefficients Zero చేస్తుందని అనుకోవడం | సాధారణంగా Zero చేయదు |
| L1 తప్పనిసరిగా Accuracy పెంచుతుందని అనుకోవడం | Unseen Data పై పరీక్షించాలి |

## 📌 14. Interview Questions

### Beginner Level

**Q1. Regularization అంటే ఏమిటి?**

Answer: Model Complexity ను నియంత్రించడానికి Loss Function కు Penalty జోడించే Technique.

**Q2. L1 Regularization అంటే ఏమిటి?**

Answer: Coefficients Absolute Values మొత్తాన్ని Penalty గా ఉపయోగిస్తుంది.

**Q3. L2 Regularization అంటే ఏమిటి?**

Answer: Coefficients Squared Values మొత్తాన్ని Penalty గా ఉపయోగిస్తుంది.

**Q4. LASSO అంటే ఏమిటి?**

Answer: L1 Regularization ఉపయోగించే Least Absolute Shrinkage and Selection Operator.

**Q5. Ridge Regression అంటే ఏమిటి?**

Answer: L2 Penalty ఉపయోగించే Linear Regression Model.

### Intermediate Level

**Q6. L1 మరియు L2 మధ్య తేడా ఏమిటి?**

Answer: L1 కొన్ని Coefficients ను Zero చేయగలదు. L2 సాధారణంగా Coefficients ను Zero వైపు తగ్గిస్తుంది.

**Q7. Lambda అంటే ఏమిటి?**

Answer: Regularization Strength ను నిర్ణయించే Parameter.

**Q8. Feature Scaling ఎందుకు అవసరం?**

Answer: Features వేర్వేరు Scales లో ఉన్నప్పుడు Penalty Coefficients పై అసమాన ప్రభావం చూపకుండా ఉండటానికి.

### Scenario-Based

**Q9. మీ Dataset లో 100 Features ఉన్నాయి. చాలా Features అవసరం లేకపోవచ్చు. ఏది ఉపయోగిస్తారు?**

Answer: LASSO ఉపయోగపడవచ్చు. ఇది కొన్ని Coefficients ను Zero చేయగలదు.

**Q10. Dataset లో Highly Correlated Features ఉంటే ఏది ఉపయోగపడవచ్చు?**

Answer: Ridge ఉపయోగపడవచ్చు. ఇది Coefficients ను తగ్గించి Stability ను మెరుగుపరచవచ్చు.

## 📌 15. Practice Questions

### Conceptual Questions

1. Regularization నిర్వచించండి.
2. Overfitting అంటే ఏమిటి?
3. L1 Regularization వివరించండి.
4. L2 Regularization వివరించండి.
5. Lambda అంటే ఏమిటి?
6. Feature Scaling ఎందుకు అవసరం?
7. LASSO మరియు Ridge మధ్య తేడా ఏమిటి?

### Formula Practice

1. L1 Formula వ్రాయండి.
2. L2 Formula వ్రాయండి.
3. Regularized Cost Function వ్రాయండి.
4. Lambda యొక్క ఉపయోగం వివరించండి.

### Python Practice

1. Scikit-learn ఉపయోగించి LASSO అమలు చేయండి.
2. Ridge అమలు చేయండి.
3. రెండు Models Coefficients పోల్చండి.
4. వివిధ Alpha Values ప్రయత్నించండి.
5. MSE మరియు R² లెక్కించండి.
6. Cross-Validation తో Alpha ఎంచుకోండి.

### Mini Project

**House Price Prediction with Regularization**

1. House Price Dataset తీసుకోండి.
2. Multiple Input Features ఎంచుకోండి.
3. Training మరియు Testing Data గా విభజించండి.
4. StandardScaler + LASSO Pipeline తయారు చేయండి.
5. StandardScaler + Ridge Pipeline తయారు చేయండి.
6. Cross-Validation ఉపయోగించి Alpha ఎంచుకోండి.
7. Coefficients పోల్చండి.
8. Test MSE మరియు R² పోల్చండి.
9. ఏ Model బాగా పనిచేసిందో వివరించండి.

## 📌 16. Quick Revision

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Regularization | Model Complexity నియంత్రణ |
| Overfitting | Training Data ను ఎక్కువగా నేర్చుకోవడం |
| L1 | Absolute Coefficient Penalty |
| LASSO | Coefficients Zero చేయగలదు |
| L2 | Squared Coefficient Penalty |
| Ridge | Coefficients తగ్గిస్తుంది |
| Lambda | Penalty Strength |
| Alpha | Scikit-learn Parameter |
| StandardScaler | Feature Scaling |
| Cross-Validation | Alpha ఎంచుకోవడం |

### ⭐ ముఖ్యమైన 10 పాయింట్లు

1. **Regularization Overfitting తగ్గించడంలో సహాయపడుతుంది.**
2. **L1 ను LASSO అంటారు.**
3. **L2 ను Ridge అంటారు.**
4. **L1 Absolute Values ఉపయోగిస్తుంది.**
5. **L2 Squared Values ఉపయోగిస్తుంది.**
6. **L1 కొన్ని Coefficients ను Zero చేయగలదు.**
7. **L2 Coefficients ను Zero వైపు తగ్గిస్తుంది.**
8. **Lambda Penalty Strength ను నియంత్రిస్తుంది.**
9. **Feature Scaling ముఖ్యం.**
10. **Alpha ఎంచుకోవడానికి Cross-Validation ఉపయోగించాలి.**

## 📌 17. Important Formulas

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

## 🎯 FINAL MEMORY TRICK

**L1 = LASSO = ABSOLUTE = FEATURE SELECTION**

**L2 = RIDGE = SQUARE = COEFFICIENT SHRINKAGE**

**Regularization = Penalty + Loss Function = Controlled Model Complexity**

### ఒక వాక్యంలో సారాంశం

**Regularization అనేది Loss Function కు Penalty జోడించి Model Complexity ను నియంత్రిస్తుంది. L1 కొన్ని Coefficients ను Zero చేయగలదు. L2 Coefficients ను Zero వైపు తగ్గిస్తుంది.**

### తదుపరి అధ్యాయం

**CHAPTER 06 – LOGISTIC REGRESSION**