
# 📘 అధ్యాయం 18: Boosting Algorithms – AdaBoost and Gradient Boosting

## 🎯 ఈ అధ్యాయంలో మీరు నేర్చుకునేవి

ఈ అధ్యాయం పూర్తయ్యేసరికి మీరు:

- Ensemble Learning అంటే ఏమిటో తెలుసుకుంటారు.
- Bagging మరియు Boosting మధ్య తేడా తెలుసుకుంటారు.
- Weak Learner మరియు Strong Learner అర్థం చేసుకుంటారు.
- AdaBoost ఎలా పనిచేస్తుందో నేర్చుకుంటారు.
- AdaBoost లో Sample Weights ఎలా మారతాయో తెలుసుకుంటారు.
- Gradient Boosting ఎలా పనిచేస్తుందో అర్థం చేసుకుంటారు.
- Residuals మరియు Errors ఉపయోగం తెలుసుకుంటారు.
- Learning Rate అంటే ఏమిటో నేర్చుకుంటారు.
- Scikit-learn ఉపయోగించి AdaBoost, Gradient Boosting అమలు చేస్తారు.
- Boosting Models కు Hyperparameter Tuning చేస్తారు.

---

## 1. 🤖 Ensemble Learning అంటే ఏమిటి?

**Ensemble Learning** అనేది అనేక Machine Learning Models ను కలిపి ఒక మెరుగైన Predictive Model తయారు చేసే పద్ధతి.

ఒకే Model పై ఆధారపడకుండా అనేక Models Predictions ను కలిపి ఉపయోగిస్తారు.

### సులభమైన ఉదాహరణ

ఒక ప్రశ్నకు ముగ్గురు వ్యక్తులను సమాధానం చెప్పమని అడిగారని అనుకుందాం.

- మొదటి వ్యక్తి ఒక సమాధానం చెబుతాడు.
- రెండవ వ్యక్తి మరో సమాధానం చెబుతాడు.
- మూడవ వ్యక్తి ఇంకొక సమాధానం చెబుతాడు.

ఈ సమాధానాలను కలిపి ఒక మంచి నిర్ణయం తీసుకుంటారు.

Ensemble Learning కూడా ఇలాంటి ఆలోచనతో పనిచేస్తుంది.

### Ensemble Learning ప్రధాన రకాలు

| పద్ధతి | అర్థం |
|---|---|
| Bagging | అనేక Models ను స్వతంత్రంగా Train చేస్తుంది |
| Boosting | Errors ను మెరుగుపరచడానికి వరుసగా Models ను Train చేస్తుంది |
| Stacking | మరో Model ఉపయోగించి Predictions ను కలుపుతుంది |

---

## 2. 📊 Bagging vs Boosting

### 2.1 Bagging అంటే ఏమిటి?

Bagging అంటే **Bootstrap Aggregating**.

ఇందులో ఒకే Training Dataset నుండి వేర్వేరు Bootstrap Samples తయారు చేస్తారు.

ప్రతి Model ను స్వతంత్రంగా Train చేస్తారు.

చివరగా వాటి Predictions ను కలుపుతారు.

ఉదాహరణ: Random Forest.

**ముఖ్యమైన అంశాలు:**

- Models స్వతంత్రంగా Train అవుతాయి.
- Bootstrap Samples ఉపయోగిస్తారు.
- Classification లో Majority Voting ఉపయోగిస్తారు.
- Regression లో Average ఉపయోగిస్తారు.
- Variance తగ్గించడంలో సహాయపడుతుంది.

### 2.2 Boosting అంటే ఏమిటి?

Boosting అనేది Weak Learners ను వరుసగా కలిపే పద్ధతి.

ప్రతి కొత్త Learner ఇప్పటికే ఉన్న Ensemble పనితీరును మెరుగుపరచడానికి ప్రయత్నిస్తుంది.

అనేక Boosting Algorithms లో తరువాత వచ్చే Learners, ముందున్న Learners చేసిన Errors పై ఎక్కువ దృష్టి పెడతాయి.

**ముఖ్యమైన అంశాలు:**

- Models వరుసగా Train అవుతాయి.
- తరువాతి Learners ముందున్న Predictions ను మెరుగుపరుస్తాయి.
- Weak Learners ను కలుపుతారు.
- Bias తగ్గించి Prediction Performance ను మెరుగుపరచవచ్చు.
- Overfitting రాకుండా Parameters ను జాగ్రత్తగా ఎంచుకోవాలి.

### పోలిక

| అంశం | Bagging | Boosting |
|---|---|---|
| Training | స్వతంత్రంగా | వరుసగా |
| ప్రధాన లక్ష్యం | Variance తగ్గించడం | Weak Learners ను మెరుగుపరచడం |
| Data | Bootstrap Samples | Algorithm పై ఆధారపడి ఉంటుంది |
| Model Dependency | Models స్వతంత్రం | ముందున్న Learners పై ఆధారపడతాయి |
| ఉదాహరణ | Random Forest | AdaBoost, Gradient Boosting |
| Parallel Training | సాధారణంగా సాధ్యం | సాధారణంగా వరుసగా జరుగుతుంది |

**గుర్తుంచుకునే చిట్కా:**

- Bagging = విడివిడిగా Train చేసి కలపడం.
- Boosting = వరుసగా నేర్చుకుంటూ మెరుగుపరచడం.

---

## 3. 🧠 Weak Learner vs Strong Learner

### Weak Learner అంటే ఏమిటి?

Classification సమస్యలో Random Guessing కంటే కొంచెం మెరుగ్గా పనిచేసే Model ను Weak Learner అంటారు.

ఉదాహరణ: తక్కువ Depth ఉన్న Decision Tree.

### Strong Learner అంటే ఏమిటి?

అనేక Learners ను కలిపి మెరుగైన Prediction Performance ఇచ్చే Model ను Strong Learner అంటారు.

### ఉదాహరణ

మూడు Weak Learners ఉన్నాయని అనుకుందాం.

- Model 1 కొన్ని Patterns ను గుర్తిస్తుంది.
- Model 2 మొదటి Model గుర్తించలేని Patterns పై దృష్టి పెడుతుంది.
- Model 3 మిగిలిన Errors ను మెరుగుపరచడానికి ప్రయత్నిస్తుంది.

వాటి Predictions ను కలపడం వల్ల బలమైన Model ఏర్పడుతుంది.

**గుర్తుంచుకోండి:**

Weak Learners + Boosting = Stronger Ensemble.

---

## 4. 🚀 AdaBoost అంటే ఏమిటి?

AdaBoost అంటే **Adaptive Boosting**.

ఇది అనేక Weak Learners ను కలిపి ఒక బలమైన Model తయారు చేసే Ensemble Learning Algorithm.

AdaBoost లో తప్పుగా వర్గీకరించిన Training Samples కు ఎక్కువ ప్రాధాన్యత ఇస్తారు.

దీని వల్ల తరువాతి Learners ఆ కష్టమైన Samples పై ఎక్కువ దృష్టి పెడతాయి.

సాధారణంగా ఉపయోగించే Base Learner ఒక Level ఉన్న Decision Tree. దీనిని Decision Stump అంటారు.

### AdaBoost ఎలా పనిచేస్తుంది?

1. మొదట అన్ని Training Samples కు సమాన Weights ఇస్తారు.
2. మొదటి Weak Learner ను Train చేస్తారు.
3. తప్పుగా వర్గీకరించిన Samples ను గుర్తిస్తారు.
4. తప్పుగా వర్గీకరించిన Samples Weights పెంచుతారు.
5. సరిగ్గా వర్గీకరించిన Samples యొక్క Relative Weights తగ్గుతాయి.
6. కొత్త Weights తో తరువాతి Weak Learner ను Train చేస్తారు.
7. చివరగా అన్ని Learners Predictions ను Weighted Voting ద్వారా కలుపుతారు.
8. అవసరమైన సంఖ్యలో Learners Train అయ్యే వరకు ఈ ప్రక్రియ కొనసాగుతుంది.

### AdaBoost Workflow

```text
Training Dataset
       |
       v
Assign Equal Sample Weights
       |
       v
Train Weak Learner
       |
       v
Calculate Weighted Error
       |
       v
Update Learner Weight
       |
       v
Update Sample Weights
       |
       v
Train Next Weak Learner
       |
       v
Combine Predictions
       |
       v
Final Prediction
```

---

## 5. 📐 AdaBoost గణిత పునాదులు

Binary Classification కోసం సాధారణ AdaBoost పద్ధతిలో Labels ఇలా ఉంటాయి:

$$y_i \in \{-1,+1\}$$

### 5.1 Initial Sample Weights

Training Samples మొత్తం సంఖ్య `N` అయితే ప్రతి Sample కు ప్రారంభంలో సమాన Weight ఇస్తారు.

$$w_i=\frac{1}{N}$$

ఉదాహరణ:

మొత్తం 5 Samples ఉంటే:

$$w_i=\frac{1}{5}=0.2$$

ప్రతి Sample ప్రారంభ Weight 0.2 అవుతుంది.

### 5.2 Weighted Classification Error

ఒక Weak Learner చేసిన Weighted Error:

$$
\epsilon_t=
\frac{\sum_{i=1}^{N}w_i I(y_i\neq h_t(x_i))}
{\sum_{i=1}^{N}w_i}
$$

ఇక్కడ:

- `ε` = Weighted Error.
- `wᵢ` = Sample Weight.
- `I` = Indicator Function.
- `hₜ(xᵢ)` = ప్రస్తుత Weak Learner Prediction.

Indicator Function:

- Prediction తప్పైతే 1.
- Prediction సరైతే 0.

### 5.3 Learner Weight

ప్రతి Weak Learner యొక్క ప్రాధాన్యతను ఈ సూత్రంతో లెక్కిస్తారు:

$$
\alpha_t=\frac{1}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)
$$

ఇక్కడ:

- `α` = Learner Weight.
- `ε` = Weighted Classification Error.
- `ln` = Natural Logarithm.

Weighted Error తక్కువగా ఉన్న Learner కు ఎక్కువ ప్రాధాన్యత లభిస్తుంది.

### 5.4 Sample Weight Update

AdaBoost లో ఉపయోగించే ఒక సాధారణ Weight Update సూత్రం:

$$
w_i^{new}=w_i^{old}\exp(-\alpha_t y_i h_t(x_i))
$$

తర్వాత అన్ని Sample Weights ను Normalize చేస్తారు. అంటే వాటి మొత్తం 1 అయ్యేలా మారుస్తారు.

తప్పుగా వర్గీకరించిన Sample Weight, సరిగ్గా వర్గీకరించిన Samples తో పోలిస్తే పెరుగుతుంది.

సరిగ్గా వర్గీకరించిన Samples యొక్క Relative Weights తగ్గుతాయి.

### 5.5 Final Prediction

AdaBoost అన్ని Weak Learners Predictions ను Weighted Voting ద్వారా కలుపుతుంది.

$$H(x)=sign\left(\sum_{t=1}^{T}\alpha_t h_t(x)\right)$$

ఇక్కడ:

- `T` = Weak Learners సంఖ్య.
- `αₜ` = ప్రతి Learner యొక్క ప్రాధాన్యత.
- `hₜ(x)` = ప్రతి Learner Prediction.

---

## 6. 🧮 AdaBoost Manual Calculation

ఐదు Training Samples ఉన్నాయని అనుకుందాం.

ప్రారంభ Weights:

| Sample | Initial Weight |
|---|---:|
| A | 0.20 |
| B | 0.20 |
| C | 0.20 |
| D | 0.20 |
| E | 0.20 |

మొదటి Weak Learner, E అనే Sample ను తప్పుగా వర్గీకరించిందని అనుకుందాం.

Weighted Error:

$$\epsilon=0.20$$

Learner Weight లెక్కిద్దాం:

$$
\alpha=\frac{1}{2}\ln\left(\frac{1-0.20}{0.20}\right)
$$

$$
\alpha=\frac{1}{2}\ln(4)
$$

$$
\alpha\approx0.6931
$$

ఇప్పుడు Sample Weights Update చేద్దాం.

సరిగ్గా వర్గీకరించిన Samples కోసం:

$$0.20\times e^{-0.6931}\approx0.10$$

తప్పుగా వర్గీకరించిన Sample కోసం:

$$0.20\times e^{0.6931}\approx0.40$$

Normalization కు ముందు:

| Sample | Updated Weight |
|---|---:|
| A | 0.10 |
| B | 0.10 |
| C | 0.10 |
| D | 0.10 |
| E | 0.40 |

మొత్తం Weight:

$$0.10+0.10+0.10+0.10+0.40=0.80$$

ఇప్పుడు Normalize చేద్దాం:

| Sample | Normalized Weight |
|---|---:|
| A | 0.125 |
| B | 0.125 |
| C | 0.125 |
| D | 0.125 |
| E | 0.500 |

**ముఖ్యమైన విషయం:** E అనే Sample ను తప్పుగా వర్గీకరించారు కాబట్టి తరువాతి Weak Learner దానిపై ఎక్కువ దృష్టి పెడుతుంది.

---

## 7. 💻 AdaBoost Classification Implementation

ఈ ఉదాహరణలో Scikit-learn లో ఉన్న Breast Cancer Dataset ఉపయోగిస్తాము.

### Step 1: Libraries Import చేయడం

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
```

### Step 2: Dataset Load చేయడం

```python
data = load_breast_cancer()

X = data.data
y = data.target

print("Features:", X.shape)
print("Target:", y.shape)
```

Expected Output:

```text
Features: (569, 30)
Target: (569,)
```

### Step 3: Dataset Split చేయడం

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Base Learner తయారు చేయడం

```python
base_model = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)
```

`max_depth=1` ఉన్న Decision Tree ను Decision Stump అంటారు.

### Step 5: AdaBoost Model తయారు చేయడం

```python
ada_model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)
```

గమనిక: పాత Scikit-learn Versions లో `estimator` బదులుగా `base_estimator` అనే Parameter ఉండవచ్చు.

### Step 6: Model Training

```python
ada_model.fit(X_train, y_train)
```

### Step 7: Predictions చేయడం

```python
y_pred = ada_model.predict(X_test)
```

### Step 8: Model Evaluation

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names
    )
)
```

వాస్తవ Evaluation Metrics అనేవి Dataset Split మరియు Model Configuration పై ఆధారపడి మారుతాయి.

---

## 8. 🎛️ AdaBoost ముఖ్యమైన Parameters

| Parameter | అర్థం |
|---|---|
| `estimator` | Base Learner |
| `n_estimators` | Weak Learners సంఖ్య |
| `learning_rate` | ప్రతి Learner Contribution ను నియంత్రిస్తుంది |
| `random_state` | ఫలితాలను పునరావృతం చేయడానికి ఉపయోగపడుతుంది |

### n_estimators

ఎన్ని Weak Learners ఉపయోగించాలో నిర్ణయిస్తుంది.

ఉదాహరణ:

```python
AdaBoostClassifier(n_estimators=100)
```

Learners సంఖ్య పెంచితే Performance మెరుగుపడవచ్చు. కానీ Training Time మరియు Overfitting Risk కూడా పెరగవచ్చు.

### learning_rate

ప్రతి Learner Contribution ఎంత ఉండాలో నిర్ణయిస్తుంది.

- Learning Rate తక్కువగా ఉంటే ప్రతి Learner Contribution తక్కువగా ఉంటుంది.
- Learning Rate ఎక్కువగా ఉంటే ప్రతి Learner Contribution ఎక్కువగా ఉంటుంది.

Learning Rate తక్కువగా ఉన్నప్పుడు ఎక్కువ Estimators అవసరం కావచ్చు.

---

## 9. 🌱 Gradient Boosting అంటే ఏమిటి?

Gradient Boosting అనేది ఒక Ensemble Learning Algorithm.

ఇది Models ను వరుసగా Train చేస్తుంది.

ప్రతి కొత్త Model ప్రస్తుతం ఉన్న Ensemble చేసిన Errors ను తగ్గించడానికి ప్రయత్నిస్తుంది.

ఇందుకోసం ఎంచుకున్న Loss Function యొక్క Negative Gradients పై కొత్త Learners ను Fit చేస్తుంది.

Squared Error Regression లో ఈ ప్రక్రియ Residuals పై Model Train చేయడాన్ని పోలి ఉంటుంది.

### సులభమైన ఉదాహరణ

ఇళ్ల ధరలు ఇలా ఉన్నాయని అనుకుందాం:

| House | Actual Price |
|---|---:|
| A | 100 |
| B | 150 |
| C | 200 |

మొదటి Model Prediction:

| House | Actual | Predicted |
|---|---:|---:|
| A | 100 | 120 |
| B | 150 | 120 |
| C | 200 | 120 |

ఇప్పుడు Residuals లెక్కిద్దాం:

$$Residual=Actual-Predicted$$

| House | Actual | Predicted | Residual |
|---|---:|---:|---:|
| A | 100 | 120 | -20 |
| B | 150 | 120 | 30 |
| C | 200 | 120 | 80 |

తరువాతి Learner ఈ Residuals ను అంచనా వేయడానికి ప్రయత్నిస్తుంది.

కొత్త Learner సహాయంతో Ensemble Predictions Update అవుతాయి.

ఈ ప్రక్రియ Loss తగ్గేలా కొనసాగుతుంది.

---

## 10. 📐 Gradient Boosting గణిత పునాదులు

### 10.1 Initial Prediction

Squared Error Regression లో ప్రారంభ Prediction సాధారణంగా Target Values యొక్క Mean అవుతుంది.

$$F_0(x)=\frac{1}{N}\sum_{i=1}^{N}y_i$$

ఉదాహరణ:

Actual Values:

```text
100, 150, 200
```

Initial Prediction:

$$F_0(x)=\frac{100+150+200}{3}=150$$

### 10.2 Residual Calculation

Squared Error Regression కోసం:

$$r_i=y_i-F_{m-1}(x_i)$$

ఇక్కడ:

- `yᵢ` = Actual Value.
- `Fₘ₋₁(xᵢ)` = ప్రస్తుత Prediction.
- `rᵢ` = Residual.

### 10.3 Model Update

తరువాతి Learner ను Residuals పై లేదా సాధారణంగా Loss Function యొక్క Negative Gradients పై Train చేస్తారు.

Squared Error Regression కోసం సరళీకరించిన Update:

$$F_m(x)=F_{m-1}(x)+\eta h_m(x)$$

ఇక్కడ:

- `Fₘ(x)` = Updated Prediction.
- `Fₘ₋₁(x)` = Previous Prediction.
- `η` = Learning Rate.
- `hₘ(x)` = కొత్త Learner Prediction.

### 10.4 Final Model

అనేక Boosting Stages తరువాత:

$$F_M(x)=F_0(x)+\eta\sum_{m=1}^{M}h_m(x)$$

ఇది Squared Error Regression కోసం ఉపయోగించే సరళీకరించిన రూపం. నిజమైన Gradient Boosting లో ప్రతి Tree Leaf Values ను Loss Function ఆధారంగా విడిగా Optimize చేయవచ్చు.

---

## 11. 🧮 Gradient Boosting Manual Calculation

ఇంటి అసలు ధరలు:

```text
100, 150, 200
```

### Step 1: Initial Prediction లెక్కించడం

$$F_0=\frac{100+150+200}{3}=150$$

### Step 2: Residuals లెక్కించడం

| Actual | Initial Prediction | Residual |
|---:|---:|---:|
| 100 | 150 | -50 |
| 150 | 150 | 0 |
| 200 | 150 | 50 |

### Step 3: కొత్త Learner Train చేయడం

కొత్త Learner ఈ Residual Predictions ఇస్తుందని అనుకుందాం:

| House | Residual Prediction |
|---|---:|
| A | -40 |
| B | 0 |
| C | 40 |

### Step 4: Learning Rate ఉపయోగించడం

అనుకుందాం:

$$\eta=0.1$$

Updated Prediction:

$$F_1(x)=F_0(x)+0.1h_1(x)$$

| House | Previous Prediction | New Learner | Updated Prediction |
|---|---:|---:|---:|
| A | 150 | -40 | 146 |
| B | 150 | 0 | 150 |
| C | 150 | 40 | 154 |

కొత్త Predictions అసలు Values వైపు కదులుతున్నాయి.

ఇది ఒక సరళీకరించిన ఉదాహరణ. నిజమైన Gradient Boosting లో Decision Trees ఉపయోగించి Loss Function ఆధారంగా Leaf Values Optimize చేస్తారు.

---

## 12. 💻 Gradient Boosting Regression Implementation

ఈ ఉదాహరణలో Synthetic Regression Dataset ఉపయోగిస్తాము.

### Step 1: Libraries Import చేయడం

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_squared_error, r2_score
```

### Step 2: Dataset తయారు చేయడం

```python
X, y = make_regression(
    n_samples=500,
    n_features=5,
    noise=20,
    random_state=42
)
```

### Step 3: Dataset Split చేయడం

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Step 4: Model తయారు చేయడం

```python
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
```

### Step 5: Model Training

```python
gb_model.fit(X_train, y_train)
```

### Step 6: Prediction

```python
y_pred = gb_model.predict(X_test)
```

### Step 7: Evaluation

```python
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

---

## 13. 🎛️ Gradient Boosting ముఖ్యమైన Parameters

| Parameter | అర్థం |
|---|---|
| `n_estimators` | Boosting Stages సంఖ్య |
| `learning_rate` | ప్రతి Stage Contribution |
| `max_depth` | ప్రతి Tree గరిష్ఠ Depth |
| `min_samples_split` | Split చేయడానికి కావాల్సిన కనీస Samples |
| `min_samples_leaf` | Leaf లో ఉండాల్సిన కనీస Samples |
| `subsample` | ప్రతి Stage కు ఉపయోగించే Training Samples శాతం |
| `loss` | Loss Function |

### n_estimators

ఎన్ని Boosting Stages ఉండాలో నిర్ణయిస్తుంది.

Stages పెరిగితే Performance మెరుగుపడవచ్చు. కానీ Training Time మరియు Overfitting Risk కూడా పెరగవచ్చు.

### learning_rate

ప్రతి కొత్త Learner Contribution ను నియంత్రిస్తుంది.

Learning Rate తక్కువగా ఉంటే ఎక్కువ Boosting Stages అవసరం కావచ్చు.

### max_depth

ప్రతి Tree యొక్క Depth ను నియంత్రిస్తుంది.

- తక్కువ Depth = సరళమైన Learners.
- ఎక్కువ Depth = క్లిష్టమైన Learners.

### subsample

ప్రతి Learner Train చేయడానికి ఉపయోగించే Training Samples శాతాన్ని నిర్ణయిస్తుంది.

`subsample < 1.0` ఉన్నప్పుడు Stochastic Gradient Boosting ఉపయోగించబడుతుంది.

---

## 14. ⚖️ AdaBoost vs Gradient Boosting

| అంశం | AdaBoost | Gradient Boosting |
|---|---|---|
| ప్రధాన ఆలోచన | తప్పుగా వర్గీకరించిన Samples పై ఎక్కువ దృష్టి | Loss యొక్క Negative Gradients పై Learners ను Fit చేయడం |
| Learning | వరుసగా | వరుసగా |
| సాధారణ Base Learner | Decision Stump | Decision Tree |
| Error Handling | Sample Weights Update | Residuals లేదా Negative Gradients |
| Loss | సంప్రదాయ విధానంలో Exponential Loss | వివిధ Loss Functions |
| ఉపయోగం | Classification మరియు Regression Variants | Classification మరియు Regression |
| Parameters | C, n_estimators, learning_rate | n_estimators, learning_rate, max_depth, loss |

---

## 15. 🧪 AdaBoost మరియు Gradient Boosting పోలిక

సరైన పోలిక కోసం:

1. ఒకే Training మరియు Testing Split ఉపయోగించాలి.
2. ఒకే Evaluation Metric ఉపయోగించాలి.
3. ప్రతి Model కు విడిగా Hyperparameters Tune చేయాలి.
4. Cross Validation ఉపయోగించాలి.
5. Test Performance పోల్చాలి.

Regression ఉదాహరణ:

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(
    n_samples=500,
    n_features=5,
    noise=20,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "AdaBoost": AdaBoostRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(name)
    print("MSE:", mse)
    print("R2 Score:", r2)
    print("-------------------")
```

Output Values Model Settings మరియు Dataset పై ఆధారపడి మారుతాయి.

Gradient Boosting లేదా AdaBoost ఎప్పుడూ ఉత్తమమని అనుకోకూడదు. Validation మరియు Test Performance ఆధారంగా నిర్ణయించాలి.

---

## 16. 🔧 GridSearchCV ద్వారా Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "n_estimators": [50, 100, 150],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.8, 1.0]
}

grid_search = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

print("Test MSE:", mean_squared_error(y_test, predictions))
print("Test R2:", r2_score(y_test, predictions))
```

**ముఖ్యమైన విషయం:** Scikit-learn లో ఎక్కువ Score మంచిదిగా ఉండే విధానం అనుసరిస్తారు. అందుకే `neg_mean_squared_error` ఉపయోగిస్తారు. ఇది MSE యొక్క Negative Value.

---

## 17. ⚠️ సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన విధానం |
|---|---|
| Bagging, Boosting ఒకటే అనుకోవడం | Independent మరియు Sequential Learning తేడా తెలుసుకోవాలి |
| చాలా ఎక్కువ Estimators ఉపయోగించడం | Validation Performance పరిశీలించాలి |
| Learning Rate చాలా ఎక్కువగా పెట్టడం | తక్కువ విలువలను కూడా పరీక్షించాలి |
| Overfitting పట్టించుకోకపోవడం | Validation మరియు Regularization ఉపయోగించాలి |
| Training Data మాత్రమే Evaluate చేయడం | Unseen Test Dataset ఉపయోగించాలి |
| వేర్వేరు Splits తో Models పోల్చడం | ఒకే Split ఉపయోగించాలి |
| అన్ని Boosting Algorithms Sample Weights ఉపయోగిస్తాయని అనుకోవడం | ప్రతి Algorithm పని విధానం తెలుసుకోవాలి |
| Test Set పై Tuning చేయడం | Training Data పై Cross Validation ఉపయోగించాలి |

---

## 18. 🧠 Boosting ప్రయోజనాలు

1. అనేక Weak Learners ను కలుపుతుంది.
2. Prediction Accuracy మెరుగుపరచవచ్చు.
3. Complex Relationships ను గుర్తించగలదు.
4. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
5. Bias తగ్గించడంలో సహాయపడుతుంది.
6. Tree-based Implementations లో Feature Importance లభించవచ్చు.

## 19. ❌ Boosting లోపాలు

1. Models వరుసగా Train అవుతాయి కాబట్టి Training నెమ్మదిగా ఉండవచ్చు.
2. Hyperparameter Tuning కష్టంగా ఉండవచ్చు.
3. సరైన Configuration లేకపోతే Overfitting రావచ్చు.
4. కొన్ని సందర్భాల్లో Noisy Labels ప్రభావం ఎక్కువగా ఉంటుంది.
5. జాగ్రత్తగా Model Validation చేయాలి.
6. సాధారణ Decision Tree కంటే అర్థం చేసుకోవడం కష్టం.

---

## 20. 🎤 Interview Questions and Answers

**Q1. Ensemble Learning అంటే ఏమిటి?**

అనేక Machine Learning Models ను కలిపి ఒక మెరుగైన Predictive Model తయారు చేసే పద్ధతి.

**Q2. Bagging అంటే ఏమిటి?**

Bootstrap Samples ఉపయోగించి Models ను స్వతంత్రంగా Train చేసి వాటి Predictions ను కలపడం.

**Q3. Boosting అంటే ఏమిటి?**

ముందున్న Ensemble ను మెరుగుపరచడానికి Learners ను వరుసగా Train చేయడం.

**Q4. AdaBoost అంటే ఏమిటి?**

తప్పుగా వర్గీకరించిన Training Samples కు ఎక్కువ ప్రాధాన్యత ఇచ్చే Adaptive Boosting Algorithm.

**Q5. Decision Stump అంటే ఏమిటి?**

Maximum Depth ఒకటి ఉన్న Decision Tree.

**Q6. Weak Learner అంటే ఏమిటి?**

Classification లో Random Guessing కంటే కొంచెం మెరుగ్గా పనిచేసే Model.

**Q7. Learning Rate అంటే ఏమిటి?**

ప్రతి కొత్త Learner Ensemble కు ఎంత Contribution ఇవ్వాలో నియంత్రించే Parameter.

**Q8. Gradient Boosting అంటే ఏమిటి?**

Loss Function యొక్క Negative Gradients పై Learners ను వరుసగా Fit చేసే Algorithm.

**Q9. Residuals అంటే ఏమిటి?**

Regression లో Actual Values మరియు Predicted Values మధ్య తేడా.

**Q10. AdaBoost మరియు Gradient Boosting మధ్య తేడా ఏమిటి?**

AdaBoost సంప్రదాయంగా Classification Errors ఆధారంగా Sample Weights ను Update చేస్తుంది. Gradient Boosting Loss Function యొక్క Negative Gradients పై కొత్త Learners ను Fit చేస్తుంది.

**Q11. Boosting ను Regression కోసం ఉపయోగించవచ్చా?**

అవును. AdaBoost మరియు Gradient Boosting రెండింటికీ Regression Implementations ఉన్నాయి.

**Q12. n_estimators అంటే ఏమిటి?**

Boosting లో ఎన్ని Learners లేదా Stages ఉపయోగించాలో నిర్ణయిస్తుంది.

---

## 21. 📝 Practice Questions

### Beginner Level

1. Ensemble Learning నిర్వచించండి.
2. Bagging అంటే ఏమిటి?
3. Boosting అంటే ఏమిటి?
4. Weak Learner అంటే ఏమిటి?
5. AdaBoost అంటే ఏమిటి?
6. Gradient Boosting అంటే ఏమిటి?

### Intermediate Level

1. AdaBoost Workflow వివరించండి.
2. Sample Weight Updates వివరించండి.
3. Decision Stump అంటే ఏమిటి?
4. Gradient Boosting లో Residuals ఉపయోగం ఏమిటి?
5. Learning Rate పాత్ర ఏమిటి?
6. Bagging మరియు Boosting పోల్చండి.

### Advanced Level

1. AdaBoost Learner Weight Formula ను వివరించండి.
2. AdaBoost Sample Weight Update Formula ను వివరించండి.
3. Negative Gradients ఉపయోగించి Gradient Boosting ఎలా పనిచేస్తుందో వివరించండి.
4. AdaBoost మరియు Gradient Boosting ను గణితపరంగా పోల్చండి.
5. `n_estimators`, `learning_rate`, `max_depth` ప్రభావం ఏమిటి?
6. Boosting Models లో Overfitting ను ఎలా తగ్గించవచ్చు?

---

## 22. 🚀 Mini Project: House Price Prediction Using Gradient Boosting

### Project లక్ష్యం

Gradient Boosting ఉపయోగించి ఇంటి ధరలను అంచనా వేసే Regression Model తయారు చేయాలి.

### Dataset

House Price Dataset లేదా Practice కోసం Synthetic Dataset ఉపయోగించవచ్చు.

### Project Workflow

```text
Load Dataset
     |
     v
Explore Data
     |
     v
Handle Missing Values
     |
     v
Encode Categorical Features
     |
     v
Split Training and Testing Data
     |
     v
Train Gradient Boosting Model
     |
     v
Predict House Prices
     |
     v
Evaluate MSE and R2
     |
     v
Tune Hyperparameters
     |
     v
Compare with AdaBoost
     |
     v
Final Conclusion
```

### Project Requirements

- Pandas మరియు NumPy ఉపయోగించాలి.
- Exploratory Data Analysis చేయాలి.
- Missing Values నిర్వహించాలి.
- అవసరమైన చోట Categorical Variables Encode చేయాలి.
- Training మరియు Testing Data విడగొట్టాలి.
- AdaBoost మరియు Gradient Boosting Train చేయాలి.
- MSE మరియు R2-score ఉపయోగించి Evaluate చేయాలి.
- GridSearchCV ద్వారా Parameters Tune చేయాలి.
- రెండు Models ను పోల్చాలి.
- README లో మీ Conclusion రాయాలి.

---

## 23. ⚡ Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Ensemble Learning | అనేక Models ను కలపడం |
| Bagging | స్వతంత్ర Training |
| Boosting | వరుసగా Training |
| Weak Learner | సరళమైన Learner |
| Strong Learner | అనేక Learners కలిసిన Model |
| AdaBoost | తప్పుగా వర్గీకరించిన Samples పై దృష్టి |
| Decision Stump | Depth 1 ఉన్న Tree |
| Sample Weight | Training Sample ప్రాధాన్యత |
| Learner Weight | Weak Learner ప్రాధాన్యత |
| Gradient Boosting | Negative Gradients ఆధారంగా Learning |
| Residual | Actual minus Predicted |
| Learning Rate | ప్రతి Learner Contribution |
| n_estimators | Learners లేదా Stages సంఖ్య |
| max_depth | Tree Complexity |
| subsample | ఉపయోగించే Samples శాతం |

### ముఖ్యమైన సూత్రాలు

**Initial Sample Weight:**

$$w_i=\frac{1}{N}$$

**AdaBoost Weighted Error:**

$$
\epsilon_t=
\frac{\sum_i w_i I(y_i\neq h_t(x_i))}
{\sum_i w_i}
$$

**Learner Weight:**

$$
\alpha_t=\frac{1}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)
$$

**Sample Weight Update:**

$$
w_i^{new}=w_i^{old}\exp(-\alpha_t y_i h_t(x_i))
$$

**Residual:**

$$r_i=y_i-F_{m-1}(x_i)$$

**Gradient Boosting Update:**

$$F_m(x)=F_{m-1}(x)+\eta h_m(x)$$

---

## 24. 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **Ensemble** = అనేక Models కలిసి పనిచేయడం.
- **Bagging** = Models విడివిడిగా పనిచేయడం.
- **Boosting** = Models వరుసగా నేర్చుకోవడం.
- **AdaBoost** = తప్పుగా వర్గీకరించిన Samples పై ఎక్కువ దృష్టి.
- **Decision Stump** = ఒక Level ఉన్న Decision Tree.
- **Gradient Boosting** = Negative Gradients ఆధారంగా నేర్చుకోవడం.
- **Residual** = Actual minus Predicted.
- **Learning Rate** = Update పరిమాణాన్ని నియంత్రిస్తుంది.
- **n_estimators** = Learners సంఖ్య.

### ఒక్క వాక్యంలో Boosting

**Boosting అనేది Weak Learners ను వరుసగా కలిపి ప్రతి కొత్త Learner ద్వారా ముందున్న Ensemble ను మెరుగుపరిచే పద్ధతి. AdaBoost Sample Weights ను Update చేస్తుంది. Gradient Boosting Loss Function యొక్క Negative Gradients పై Learners ను Fit చేస్తుంది.**

---

## 25. 📚 Official Learning Resources

1. [Scikit-learn: Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html)
2. [Scikit-learn: AdaBoostClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)
3. [Scikit-learn: AdaBoostRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostRegressor.html)
4. [Scikit-learn: GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)
5. [Scikit-learn: GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
6. [Scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

---

## 26. 🎯 Self-Assessment Checklist

- [ ] Ensemble Learning అర్థమైంది.
- [ ] Bagging మరియు Boosting మధ్య తేడా తెలుసు.
- [ ] Weak Learners మరియు Strong Learners అర్థమయ్యాయి.
- [ ] AdaBoost అర్థమైంది.
- [ ] Weighted Error లెక్కించగలను.
- [ ] Learner Weight లెక్కించగలను.
- [ ] Sample Weight Update అర్థమైంది.
- [ ] Gradient Boosting అర్థమైంది.
- [ ] Residuals లెక్కించగలను.
- [ ] Learning Rate అర్థమైంది.
- [ ] AdaBoost అమలు చేయగలను.
- [ ] Gradient Boosting అమలు చేయగలను.
- [ ] Boosting Models ను Tune చేయగలను.
- [ ] Interview లో Boosting గురించి వివరించగలను.

---

## ➡️ తదుపరి అధ్యాయం

**అధ్యాయం 19: Gradient Descent**

ఈ అధ్యాయంలో నేర్చుకునేవి:

- Gradient Descent అంటే ఏమిటి?
- Cost Function.
- Derivatives మరియు Slopes.
- Learning Rate.
- Batch Gradient Descent.
- Stochastic Gradient Descent.
- Mini-Batch Gradient Descent.
- గణిత లెక్కలు.
- Python Implementation.

అధ్యాయం 19 ప్రారంభించడానికి `NEXT README` అని టైప్ చేయండి.
