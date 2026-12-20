

# 📘 అధ్యాయం 10: Polynomial Regression మరియు Naive Bayes Theorem

## 🎯 ఈ అధ్యాయంలో నేర్చుకునేవి

### Polynomial Regression

- Polynomial Regression అంటే ఏమిటి?
- Linear Regression వక్రరేఖల Data పై ఎందుకు సరిగ్గా పనిచేయకపోవచ్చు?
- Polynomial Degree అంటే ఏమిటి?
- Polynomial Features ఎలా తయారవుతాయి?
- Mathematical Formulas.
- చేతితో Polynomial Calculation.
- NumPy మరియు Scikit-learn ఉపయోగించి Implementation.
- Overfitting మరియు Underfitting.

### Naive Bayes

- Bayes' Theorem అంటే ఏమిటి?
- Prior, Likelihood, Evidence, Posterior Probability.
- Naive Bayes Classification ఎలా పనిచేస్తుంది?
- Conditional Independence Assumption.
- చేతితో Probability లెక్కించడం.
- Naive Bayes రకాలు.
- Laplace Smoothing.
- Scikit-learn ఉపయోగించి Implementation.

---

# PART A: POLYNOMIAL REGRESSION

## 1. Polynomial Regression అంటే ఏమిటి?

**నిర్వచనం:** Polynomial Regression అనేది Input Feature మరియు Target Variable మధ్య సంబంధాన్ని \(X^2\), \(X^3\) వంటి Polynomial Terms ఉపయోగించి అంచనా వేసే Regression విధానం.

సులభంగా చెప్పాలంటే:

**Input మరియు Output మధ్య సంబంధం Straight Line లాగా కాకుండా వక్రరేఖలాగా ఉన్నప్పుడు Polynomial Regression ఉపయోగపడుతుంది.**

### నిజ జీవిత ఉదాహరణ: Salary మరియు Experience

ఒక ఉద్యోగి Experience పెరిగేకొద్దీ Salary పెరుగుతుందని అనుకుందాం.

- మొదట్లో Salary నెమ్మదిగా పెరగవచ్చు.
- కొంత Experience వచ్చిన తర్వాత వేగంగా పెరగవచ్చు.
- Senior స్థాయిలో పెరుగుదల విధానం మళ్లీ మారవచ్చు.

ఇలాంటి సంబంధాన్ని ఒక Straight Line తో ఖచ్చితంగా చూపించడం కష్టం కావచ్చు.

ఇక్కడ Polynomial Regression ఉపయోగపడుతుంది.

### Linear Regression vs Polynomial Regression

| Linear Regression | Polynomial Regression |
|---|---|
| Straight Line సంబంధాన్ని అంచనా వేస్తుంది | వక్రరేఖ సంబంధాన్ని అంచనా వేస్తుంది |
| X వంటి Features ఉపయోగిస్తుంది | X, X², X³ వంటి Features ఉపయోగిస్తుంది |
| \(Y=mX+c\) | \(Y=b_0+b_1X+b_2X^2+\cdots\) |
| Degree 1 | Degree 2 లేదా అంతకంటే ఎక్కువ |
| Linear Pattern కు ఉపయోగపడుతుంది | కొన్ని Nonlinear Patterns కు ఉపయోగపడుతుంది |

**ముఖ్యమైన విషయం:** Polynomial Regression అనేది Coefficients పరంగా ఇప్పటికీ Linear Model. కానీ Original Input Feature పై Polynomial Powers ఉపయోగించడం వల్ల వక్రరేఖ సంబంధాన్ని నేర్చుకోగలదు.

---

## 2. Polynomial Regression ఎందుకు అవసరం?

ఈ Dataset ను పరిశీలించండి:

| X | Y |
|---:|---:|
| 1 | 3 |
| 2 | 6 |
| 3 | 11 |
| 4 | 18 |
| 5 | 27 |

ఈ Values ఈ సంబంధాన్ని అనుసరిస్తున్నాయి:

$$
Y=X^2+2
$$

ఇక్కడ Straight Line ఉపయోగిస్తే వక్రరేఖ సంబంధాన్ని సరిగ్గా చూపించలేకపోవచ్చు.

Polynomial Regression కొత్త Features తయారు చేస్తుంది:

- X
- X²

దీంతో Model ఈ వక్రరేఖ సంబంధాన్ని నేర్చుకోగలదు.

### Graphical Understanding

- Linear Regression: సరళ రేఖ.
- Polynomial Regression: వక్రరేఖ.
- సరైన Polynomial Degree ఎంచుకుంటే Data లోని Pattern ను బాగా అంచనా వేయవచ్చు.

---

## 3. Polynomial Regression Formula

Degree 2 కోసం:

$$
Y=b_0+b_1X+b_2X^2
$$

Degree 3 కోసం:

$$
Y=b_0+b_1X+b_2X^2+b_3X^3
$$

General Formula:

$$
Y=b_0+b_1X+b_2X^2+\cdots+b_nX^n
$$

### Formula లోని Symbols

| Symbol | అర్థం |
|---|---|
| Y | అంచనా వేసే Target Value |
| X | Input Feature |
| \(b_0\) | Intercept |
| \(b_1\) | X యొక్క Coefficient |
| \(b_2\) | X² యొక్క Coefficient |
| \(b_3\) | X³ యొక్క Coefficient |
| n | Polynomial Degree |

### Polynomial Degree అంటే ఏమిటి?

Model ఉపయోగించే Input Feature యొక్క అత్యధిక Power ను Polynomial Degree అంటారు.

| Degree | Equation | ఆకారం |
|---:|---|---|
| 1 | \(Y=b_0+b_1X\) | సరళ రేఖ |
| 2 | \(Y=b_0+b_1X+b_2X^2\) | Quadratic Curve |
| 3 | \(Y=b_0+b_1X+b_2X^2+b_3X^3\) | Cubic Curve |
| 4 | X⁴ కూడా ఉంటుంది | మరింత Flexible Curve |

**Degree ఎక్కువగా ఉంటే Model ఎప్పుడూ మెరుగ్గా ఉంటుందని అర్థం కాదు.**

---

## 4. Polynomial Features అంటే ఏమిటి?

Polynomial Regression లో Original Features ను Polynomial Features గా మారుస్తాము.

ఉదాహరణకు:

```python
X = 2
```

Degree 2 లో:

```text
1, X, X²
1, 2, 4
```

Degree 3 లో:

```text
1, X, X², X³
1, 2, 4, 8
```

రెండు Input Features X1 మరియు X2 ఉంటే Degree 2 లో ఈ Features రావచ్చు:

$$
1,\ X_1,\ X_2,\ X_1^2,\ X_1X_2,\ X_2^2
$$

ఇందులో \(X_1X_2\) ను Interaction Term అంటారు. ఇది రెండు Features కలిసి Target పై చూపించే సంబంధాన్ని Model చేయడానికి ఉపయోగపడుతుంది.

**Scikit-learn లో `PolynomialFeatures` ద్వారా Polynomial మరియు Interaction Features తయారు చేయవచ్చు.**

---

## 5. Manual Polynomial Regression Calculation

ఈ Dataset ను తీసుకుందాం:

| X | Y |
|---:|---:|
| 1 | 3 |
| 2 | 6 |
| 3 | 11 |
| 4 | 18 |

ఈ Pattern ను గమనించండి:

$$
Y=X^2+2
$$

Degree 2 Model:

$$
\hat{Y}=b_0+b_1X+b_2X^2
$$

### Step 1: Values Substitute చేయండి

X = 1 అయినప్పుడు:

$$
3=b_0+b_1+b_2
$$

X = 2 అయినప్పుడు:

$$
6=b_0+2b_1+4b_2
$$

X = 3 అయినప్పుడు:

$$
11=b_0+3b_1+9b_2
$$

X = 4 అయినప్పుడు:

$$
18=b_0+4b_1+16b_2
$$

### Step 2: Coefficients గుర్తించండి

ఈ Dataset లో:

$$
b_0=2
$$

$$
b_1=0
$$

$$
b_2=1
$$

### Step 3: Final Equation రాయండి

$$
\hat{Y}=2+0X+1X^2
$$

అందువల్ల:

$$
\boxed{\hat{Y}=X^2+2}
$$

### Step 4: X = 5 కోసం Prediction

$$
\hat{Y}=5^2+2
$$

$$
\hat{Y}=25+2
$$

$$
\boxed{\hat{Y}=27}
$$

**ముగింపు:** ఈ చిన్న ఉదాహరణలో Degree 2 Polynomial Model అన్ని Values ను సరిగ్గా అంచనా వేస్తుంది.

ఇది గణితపరమైన సరళ ఉదాహరణ మాత్రమే. నిజ జీవిత Dataset లన్నీ ఇలాంటి Perfect Polynomial Pattern ను అనుసరించవు.

---

## 6. NumPy ఉపయోగించి Polynomial Regression

`np.polyfit()` ద్వారా Polynomial Coefficients ను అంచనా వేయవచ్చు.

```python
import numpy as np

# Input feature
X = np.array([1, 2, 3, 4])

# Target values
y = np.array([3, 6, 11, 18])

# Fit a degree-2 polynomial
coefficients = np.polyfit(X, y, 2)

print("Coefficients:", coefficients)

# Predict values
y_pred = np.polyval(coefficients, X)

print("Predictions:", y_pred)

# Predict for X = 5
new_prediction = np.polyval(coefficients, 5)

print("Prediction for X=5:", new_prediction)
```

### Expected Output

```text
Coefficients: [1. 0. 2.]
Predictions: [ 3.  6. 11. 18.]
Prediction for X=5: 27.0
```

### Output అర్థం

`np.polyfit(X, y, 2)` Coefficients ను ఎక్కువ Power నుంచి తక్కువ Power క్రమంలో ఇస్తుంది.

```text
[X² Coefficient, X Coefficient, Intercept]
```

అందువల్ల `[1, 0, 2]` అంటే:

$$
Y=1X^2+0X+2
$$

---

## 7. Scikit-learn ఉపయోగించి Polynomial Regression

### Step 1: Libraries Import చేయండి

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
```

### Step 2: Dataset తయారు చేయండి

```python
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

y = np.array([3, 6, 11, 18, 27])
```

### Step 3: Polynomial Regression Model తయారు చేయండి

```python
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
```

### Step 4: Model Train చేయండి

```python
model.fit(X, y)
```

### Step 5: Predictions తీసుకోండి

```python
y_pred = model.predict(X)

print("Predictions:", y_pred)
```

### Step 6: కొత్త Value కోసం Prediction

```python
new_value = np.array([[6]])

prediction = model.predict(new_value)

print("Prediction for X=6:", prediction)
```

Expected Prediction:

```text
Prediction for X=6: [38.]
```

ఎందుకంటే:

$$
Y=6^2+2=38
$$

### Step 7: Graph గీయండి

```python
X_curve = np.linspace(1, 6, 100).reshape(-1, 1)

y_curve = model.predict(X_curve)

plt.scatter(X, y, label="Actual Data")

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

---

## 8. Polynomial Degree ఎలా ఎంచుకోవాలి?

| Degree | Model పనితీరు |
|---:|---|
| 1 | Straight Line సంబంధం |
| 2 | సాధారణ వక్రరేఖ |
| 3 | మరింత క్లిష్టమైన వక్రరేఖ |
| 5 | మరింత Flexible |
| 10 | చాలా క్లిష్టమైన వక్రరేఖ కావచ్చు |

### Underfitting అంటే ఏమిటి?

**నిర్వచనం:** Model చాలా సరళంగా ఉండి Data లోని ముఖ్యమైన Pattern ను నేర్చుకోలేకపోవడాన్ని Underfitting అంటారు.

ఉదాహరణ:

Quadratic Pattern ఉన్న Dataset కు Degree 1 ఉపయోగించడం.

### Overfitting అంటే ఏమిటి?

**నిర్వచనం:** Model Training Data ను చాలా ఎక్కువగా నేర్చుకొని, అందులోని Noise ను కూడా అనుసరించి, కొత్త Data పై సరిగ్గా పనిచేయకపోవడాన్ని Overfitting అంటారు.

ఉదాహరణ:

చిన్న Dataset కు చాలా ఎక్కువ Polynomial Degree ఉపయోగించడం.

### సరైన Degree ఎలా ఎంచుకోవాలి?

1. Dataset ను Training మరియు Testing గా Split చేయండి.
2. వేర్వేరు Polynomial Degrees ప్రయత్నించండి.
3. ప్రతి Model ను Training Data పై Train చేయండి.
4. Validation Data లేదా Cross Validation తో పనితీరును అంచనా వేయండి.
5. కొత్త Data పై బాగా పనిచేసే Degree ను ఎంచుకోండి.
6. చివరగా ఉపయోగించని Test Data పై Model ను Evaluate చేయండి.

**Test Data ఫలితాలను పదే పదే చూసి Polynomial Degree ఎంచుకోకూడదు.**

---

## 9. Advantages మరియు Disadvantages

### Advantages

1. వక్రరేఖ సంబంధాలను అంచనా వేయగలదు.
2. Linear Regression కు సులభమైన విస్తరణ.
3. Polynomial Features ద్వారా క్లిష్టమైన Patterns ను Model చేయవచ్చు.
4. Scikit-learn ద్వారా సులభంగా అమలు చేయవచ్చు.
5. Nonlinear Regression కోసం ఒక మంచి Baseline Model.

### Disadvantages

1. Degree ఎక్కువైతే Overfitting రావచ్చు.
2. పెద్ద Powers వల్ల Numerical Problems రావచ్చు.
3. Training Data పరిధికి బయట Prediction నమ్మదగినది కాకపోవచ్చు.
4. Polynomial Features వల్ల Feature సంఖ్య పెరుగుతుంది.
5. ఎక్కువ Degree లేదా Regularization ఉన్నప్పుడు Feature Scaling ఉపయోగపడవచ్చు.

---

# PART B: NAIVE BAYES THEOREM

## 10. Bayes' Theorem అంటే ఏమిటి?

**నిర్వచనం:** కొత్త Evidence ఆధారంగా ఒక సంఘటన జరిగే Probability ను లెక్కించడానికి ఉపయోగించే Mathematical Formula ను Bayes' Theorem అంటారు.

Naive Bayes Classification కు ఇది ప్రధాన గణిత ఆధారం.

### నిజ జీవిత ఉదాహరణ: Spam Email Detection

ఒక Email లో "free" అనే పదం ఉందని అనుకుందాం.

మనకు తెలుసుకోవాల్సిన విషయం:

**"free" అనే పదం ఉన్నప్పుడు ఆ Email Spam అయ్యే Probability ఎంత?**

ఈ Probability ను Bayes' Theorem ద్వారా లెక్కించవచ్చు.

---

## 11. Bayes' Theorem Formula

$$
P(A|B)=\frac{P(B|A)\times P(A)}{P(B)}
$$

### ప్రతి Term యొక్క అర్థం

| Term | పేరు | అర్థం |
|---|---|---|
| \(P(A)\) | Prior Probability | కొత్త Evidence చూడకముందు A జరిగే Probability |
| \(P(B|A)\) | Likelihood | A నిజమైనప్పుడు B కనిపించే Probability |
| \(P(B)\) | Evidence | B కనిపించే మొత్తం Probability |
| \(P(A|B)\) | Posterior Probability | B అనే Evidence చూసిన తర్వాత A యొక్క Probability |

### గుర్తుంచుకునే చిట్కా

- **Prior:** Evidence కు ముందు తెలిసిన Probability.
- **Likelihood:** ఒక Class నిజమైనప్పుడు Evidence వచ్చే అవకాశం.
- **Evidence:** గమనించిన Evidence యొక్క మొత్తం Probability.
- **Posterior:** Evidence చూసిన తర్వాత Update అయిన Probability.

---

## 12. Manual Bayes' Theorem Calculation

మన దగ్గర 10 Emails ఉన్నాయని అనుకుందాం.

- Spam Emails = 4
- Normal Emails = 6

"free" అనే పదం కనిపించిన Emails:

- 4 Spam Emails లో 3 Emails.
- 6 Normal Emails లో 1 Email.

మనకు కావాల్సింది:

$$
P(Spam|Free)
$$

### Step 1: Prior Probabilities లెక్కించండి

Spam Probability:

$$
P(Spam)=\frac{4}{10}=0.4
$$

Normal Probability:

$$
P(Normal)=\frac{6}{10}=0.6
$$

### Step 2: Likelihood లెక్కించండి

Spam లో Free కనిపించే Probability:

$$
P(Free|Spam)=\frac{3}{4}=0.75
$$

Normal లో Free కనిపించే Probability:

$$
P(Free|Normal)=\frac{1}{6}\approx0.1667
$$

### Step 3: Evidence లెక్కించండి

Law of Total Probability ఉపయోగించి:

$$
P(Free)=P(Free|Spam)P(Spam)
$$

$$
+P(Free|Normal)P(Normal)
$$

Values Substitute చేయండి:

$$
P(Free)=(0.75\times0.4)+(0.1667\times0.6)
$$

$$
P(Free)=0.30+0.10=0.40
$$

### Step 4: Bayes' Theorem Apply చేయండి

$$
P(Spam|Free)=
\frac{P(Free|Spam)\times P(Spam)}
{P(Free)}
$$

$$
=\frac{0.75\times0.4}{0.40}
$$

$$
=\frac{0.30}{0.40}
$$

$$
\boxed{P(Spam|Free)=0.75}
$$

<badge color="success">Final Probability = 75%</badge>

**ముగింపు:** ఈ చిన్న ఉదాహరణ ప్రకారం "free" అనే పదం ఉన్న Email Spam అయ్యే Probability 75%.

ఇది నేర్చుకోవడానికి ఇచ్చిన సరళమైన ఉదాహరణ మాత్రమే. నిజమైన Spam Filters అనేక పదాలు మరియు ఇతర Features ను ఉపయోగిస్తాయి.

---

## 13. Naive Bayes అంటే ఏమిటి?

**నిర్వచనం:** Naive Bayes అనేది Bayes' Theorem ఆధారంగా పనిచేసే Supervised Classification Algorithms సమూహం. ఇది Class తెలిసినప్పుడు Features ఒకదానికొకటి Conditional Independence కలిగి ఉంటాయని భావిస్తుంది.

సులభంగా చెప్పాలంటే:

**ఇచ్చిన Features ఆధారంగా ప్రతి Class కు Probability లెక్కించి, అత్యధిక Posterior Probability ఉన్న Class ను Model ఎంచుకుంటుంది.**

### దీనికి Naive Bayes అని పేరు ఎందుకు వచ్చింది?

ఎందుకంటే ఇది ఒక ముఖ్యమైన Simplifying Assumption ఉపయోగిస్తుంది:

**Class తెలిసినప్పుడు Features ఒకదానిపై మరొకటి ఆధారపడవని భావిస్తుంది.**

ఉదాహరణకు Email Classification:

- Word: free
- Word: offer
- Word: prize

Email Spam లేదా Normal అని తెలిసినప్పుడు ఈ పదాలు ఒకదానికొకటి Conditional Independence కలిగి ఉన్నాయని Naive Bayes భావిస్తుంది.

నిజ జీవితంలో పదాల మధ్య సంబంధం ఉండవచ్చు. కాబట్టి ఈ Assumption ఎల్లప్పుడూ నిజం కాదు.

---

## 14. Naive Bayes Mathematical Formula

అనేక Features ఉన్నప్పుడు:

$$
P(C|X_1,X_2,\ldots,X_n)
$$

Bayes' Theorem మరియు Conditional Independence Assumption ఉపయోగిస్తే:

$$
P(C|X_1,\ldots,X_n)
\propto
P(C)\prod_{i=1}^{n}P(X_i|C)
$$

### Symbols అర్థం

| Symbol | అర్థం |
|---|---|
| C | Class |
| \(X_i\) | Input Feature |
| \(P(C)\) | Class యొక్క Prior Probability |
| \(P(X_i|C)\) | Class ఇచ్చినప్పుడు Feature వచ్చే Probability |
| \(P(C|X_1,\ldots,X_n)\) | Posterior Probability |

### Classification Rule

$$
\hat{C}=
\arg\max_C
P(C)\prod_{i=1}^{n}P(X_i|C)
$$

**అత్యధిక Posterior Score ఉన్న Class ను Model Prediction గా ఎంచుకుంటుంది.**

ఒకే Input కోసం Denominator అన్ని Candidate Classes కు ఒకటే ఉంటుంది. అందువల్ల Class Scores పోల్చేటప్పుడు దానిని వదిలివేయవచ్చు.

---

## 15. Naive Bayes రకాలు

Features ఏ విధంగా ఉన్నాయో దాని ఆధారంగా Naive Bayes Algorithm ను ఎంచుకోవాలి.

| Algorithm | ఉపయోగించే Data | ఉదాహరణ |
|---|---|---|
| Gaussian Naive Bayes | ప్రతి Class లో Gaussian Distribution అనుసరిస్తాయని భావించే Numerical Features | Iris Classification |
| Multinomial Naive Bayes | Feature Counts లేదా Frequencies | Spam Classification |
| Bernoulli Naive Bayes | Binary Features | Word ఉందా లేదా |
| Categorical Naive Bayes | Categorical Features | Weather Categories |
| Complement Naive Bayes | Imbalanced Text Classification లో ఉపయోగపడవచ్చు | Text Categorization |

### 15.1 Gaussian Naive Bayes

ప్రతి Class లో Numerical Features Gaussian లేదా Normal Distribution ను అనుసరిస్తాయని భావించినప్పుడు ఉపయోగిస్తారు.

ఉదాహరణలు:

- Height
- Weight
- Petal Length
- Petal Width

### 15.2 Multinomial Naive Bayes

Discrete Feature Counts కోసం, ముఖ్యంగా Text Classification లో Word Counts కోసం ఉపయోగిస్తారు.

ఉదాహరణ:

```text
Email: "free offer free prize"

free = 2
offer = 1
prize = 1
```

Multinomial Naive Bayes Word Counts తో పనిచేస్తుంది. TF-IDF Features తో కూడా సాధారణంగా ఉపయోగిస్తారు.

### 15.3 Bernoulli Naive Bayes

Features Binary Values రూపంలో ఉన్నప్పుడు ఉపయోగిస్తారు.

ఉదాహరణ:

| Word | Present |
|---|---:|
| Free | 1 |
| Offer | 1 |
| Prize | 0 |

### 15.4 Categorical Naive Bayes

Categorical Features ఉన్నప్పుడు ఉపయోగిస్తారు.

ఉదాహరణ:

| Weather | Value |
|---|---|
| Sunny | Category |
| Rainy | Category |
| Cloudy | Category |

**ముఖ్యమైన విషయం:** Features ఏ విధంగా ఉన్నాయో, వాటి Distribution ఎలా ఉందో దాని ఆధారంగా Naive Bayes రకాన్ని ఎంచుకోవాలి.

---

## 16. Laplace Smoothing

### Zero Probability Problem అంటే ఏమిటి?

Training Dataset లో Spam Emails లో ఒక పదం ఒక్కసారి కూడా కనిపించలేదని అనుకుందాం.

అప్పుడు:

$$
P(Word|Spam)=0
$$

Naive Bayes లో Probabilities ను గుణిస్తాము.

ఒక Likelihood Zero అయితే మొత్తం Product కూడా Zero అవుతుంది.

దీనిని **Zero Probability Problem** అంటారు.

### పరిష్కారం: Laplace Smoothing

Zero Probability రాకుండా చిన్న Count ను అదనంగా కలుపుతాము.

Categorical Feature కోసం:

$$
P(x_i|C)=
\frac{Count(x_i,C)+1}
{Count(C)+K}
$$

ఇక్కడ:

- \(Count(x_i,C)\) = Class C లో Feature Value Count.
- \(Count(C)\) = Class C లో మొత్తం Observations.
- K = సాధ్యమైన Categories సంఖ్య.

Multinomial Naive Bayes కోసం:

$$
P(w|C)=
\frac{Count(w,C)+\alpha}
{TotalWords(C)+\alpha V}
$$

ఇక్కడ:

- \(\alpha\) = Smoothing Parameter.
- V = Vocabulary Size.

\(\alpha=1\) అయినప్పుడు దీనిని Laplace Smoothing అంటారు.

**గుర్తుంచుకునే చిట్కా:** Zero Probability రాకుండా Count కు 1 కలపడం.

---

## 17. Python From Scratch: Naive Bayes

అదే చిన్న Spam Dataset ఉపయోగించి Probability లెక్కిద్దాం.

```python
# Email counts
total_emails = 10

spam_emails = 4
normal_emails = 6

# Emails containing the word "free"
spam_with_free = 3
normal_with_free = 1

# Calculate prior probabilities
p_spam = spam_emails / total_emails
p_normal = normal_emails / total_emails

# Calculate likelihood
p_free_given_spam = spam_with_free / spam_emails
p_free_given_normal = normal_with_free / normal_emails

# Calculate evidence
p_free = (
    p_free_given_spam * p_spam
    +
    p_free_given_normal * p_normal
)

# Apply Bayes' Theorem
p_spam_given_free = (
    p_free_given_spam * p_spam
) / p_free

print("P(Spam):", p_spam)
print("P(Normal):", p_normal)

print("P(Free|Spam):", p_free_given_spam)
print("P(Free|Normal):", p_free_given_normal)

print("P(Free):", p_free)

print("P(Spam|Free):", p_spam_given_free)
```

### Expected Output

```text
P(Spam): 0.4
P(Normal): 0.6

P(Free|Spam): 0.75
P(Free|Normal): 0.16666666666666666

P(Free): 0.4

P(Spam|Free): 0.75
```

---

## 18. Scikit-learn తో Gaussian Naive Bayes

Iris Flowers Classification కోసం Gaussian Naive Bayes ఉపయోగిద్దాం.

### Step 1: Libraries Import చేయండి

```python
from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
```

### Step 2: Dataset Load చేయండి

```python
iris = load_iris()

X = iris.data
y = iris.target
```

### Step 3: Dataset Split చేయండి

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Model తయారు చేయండి

```python
model = GaussianNB()
```

### Step 5: Model Train చేయండి

```python
model.fit(X_train, y_train)
```

### Step 6: Predictions తీసుకోండి

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
```

### Step 7: Model Evaluate చేయండి

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

### Step 8: Class Probabilities

```python
y_prob = model.predict_proba(X_test)

print("Class Probabilities:")
print(y_prob)
```

**గమనిక:** KNN వంటి Distance-Based Algorithms లాగా GaussianNB కు Feature Scaling తప్పనిసరి కాదు. ఇది ప్రతి Class మరియు Feature కోసం Mean, Variance లను అంచనా వేస్తుంది.

---

## 19. Text Classification కోసం Multinomial Naive Bayes

Word Counts ఉపయోగించి Spam Detection చేద్దాం.

```python
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

# Training emails
emails = [
    "free offer now",
    "win free prize",
    "free money offer",
    "meeting at office",
    "project meeting today",
    "office work today"
]

# Labels: 1 = Spam, 0 = Normal
y = [1, 1, 1, 0, 0, 0]

# Convert text into word-count features
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(emails)

# Create and train model
model = MultinomialNB()

model.fit(X, y)

# New email
new_email = ["free prize offer"]

new_email_vector = vectorizer.transform(new_email)

# Predict class
prediction = model.predict(new_email_vector)

# Predict probabilities
probability = model.predict_proba(new_email_vector)

print("Prediction:", prediction)
print("Probabilities:", probability)
```

### Expected Interpretation

```text
Prediction: [1]
```

ఈ ఉదాహరణలో Model Email ను Spam గా అంచనా వేస్తుంది.

**ముఖ్యమైన విషయం:** ఈ చిన్న Dataset నేర్చుకోవడానికి మాత్రమే. నిజ జీవిత Spam Filter గా ఉపయోగించడానికి ఇది సరిపోదు.

నిజమైన Project కోసం పెద్ద Dataset, Train/Test Split మరియు సరైన Validation ఉపయోగించాలి.

---

## 20. Polynomial Regression vs Naive Bayes

| Feature | Polynomial Regression | Naive Bayes |
|---|---|---|
| Learning Type | Supervised | Supervised |
| ప్రధాన పని | Regression | Classification |
| Output | నిరంతర Numerical Value | Class Label / Class Probabilities |
| Mathematical Foundation | Polynomial Features మరియు Regression | Bayes' Theorem |
| సాధారణ ఉపయోగం | వక్రరేఖ Numerical Prediction | Spam మరియు Text Classification |
| ఉదాహరణ | Growth Pattern అంచనా | Spam లేదా Normal గుర్తించడం |

**గుర్తుంచుకోండి:** Polynomial Regression సంఖ్యలను Predict చేస్తుంది. Naive Bayes Classes ను Predict చేస్తుంది.

---

## 21. Naive Bayes Advantages మరియు Disadvantages

### Advantages

1. సులభమైన మరియు వేగవంతమైన Algorithm.
2. Baseline Classifier గా ఉపయోగపడుతుంది.
3. Text Classification కు ఉపయోగపడుతుంది.
4. తక్కువ Training Data తో కూడా ఉపయోగకరమైన ఫలితాలు ఇవ్వవచ్చు.
5. వేర్వేరు Feature Distributions కోసం వేర్వేరు రకాలు ఉన్నాయి.
6. Multinomial Naive Bayes Word Counts తో సహజంగా పనిచేస్తుంది.

### Disadvantages

1. Features మధ్య Conditional Independence Assumption ఉంటుంది.
2. Correlated Features పనితీరును ప్రభావితం చేయవచ్చు.
3. Probability Estimates సరైన Calibration కలిగి ఉండకపోవచ్చు.
4. Gaussian Naive Bayes తన Distribution Assumption పై ఆధారపడుతుంది.
5. Smoothing లేకపోతే Zero Probability సమస్య రావచ్చు.

**ముఖ్యమైన విషయం:** Naive Bayes మంచి Predictions ఇవ్వగలిగినా, దాని Probability Estimates ఎల్లప్పుడూ ఖచ్చితంగా Calibrated గా ఉండకపోవచ్చు.

---

## 22. Common Mistakes

| తప్పు | సరైన అవగాహన |
|---|---|
| Polynomial Regression Coefficients పరంగా పూర్తిగా Nonlinear | Coefficients పరంగా Linear |
| Degree పెరిగితే Model ఎప్పుడూ మెరుగవుతుంది | Overfitting రావచ్చు |
| Polynomial Regression ఒక Feature కే పరిమితం | అనేక Features కు Interaction Features తయారు చేయవచ్చు |
| Naive Bayes Regression Algorithm | ఇది Classification Algorithm |
| Prior మరియు Posterior ఒకటే | Evidence ఆధారంగా Posterior Update అవుతుంది |
| Features ఎల్లప్పుడూ Independent అని Naive Bayes భావిస్తుంది | Class ఇచ్చినప్పుడు Conditional Independence అని భావిస్తుంది |
| Zero Probability సమస్య కాదు | Likelihood Product మొత్తం Zero కావచ్చు |
| Laplace Smoothing Dataset ను మార్చేస్తుంది | Probability Estimation ను సర్దుబాటు చేస్తుంది |
| GaussianNB మరియు MultinomialNB ఒకటే | వాటి Feature Assumptions వేర్వేరు |

---

## 23. Interview Questions

### Beginner

1. Polynomial Regression అంటే ఏమిటి?
2. Polynomial Regression ఎందుకు ఉపయోగిస్తాము?
3. Polynomial Degree అంటే ఏమిటి?
4. Bayes' Theorem అంటే ఏమిటి?
5. Naive Bayes అంటే ఏమిటి?
6. దీనికి Naive Bayes అని పేరు ఎందుకు వచ్చింది?

### Intermediate

7. Polynomial Regression Coefficients పరంగా Linear అని ఎందుకు అంటారు?
8. Degree 2 మరియు Degree 3 మధ్య తేడా ఏమిటి?
9. Prior, Likelihood, Evidence, Posterior వివరించండి.
10. Conditional Independence అంటే ఏమిటి?
11. Laplace Smoothing అంటే ఏమిటి?
12. GaussianNB మరియు MultinomialNB మధ్య తేడా ఏమిటి?

### Scenario-based

13. మీ Linear Regression Model వక్రరేఖ Data పై సరిగ్గా పనిచేయడం లేదు. మీరు ఏ పద్ధతి ప్రయత్నిస్తారు?
14. Naive Bayes Model లో కొత్త Word కు Zero Probability వస్తోంది. దాన్ని ఎలా పరిష్కరిస్తారు?
15. Word Counts ఉపయోగించి Spam Classifier తయారు చేస్తున్నారు. ఏ Naive Bayes Variant ఉపయోగపడుతుంది?

---

## 24. Practice Questions

### Conceptual

1. Polynomial Regression ను నిర్వచించండి.
2. Polynomial Features ఎందుకు తయారు చేస్తాము?
3. Bayes' Theorem వివరించండి.
4. Independence Assumption ను Naive అని ఎందుకు అంటారు?

### Manual Calculations

5. \(Y=2+3X+X^2\) అయితే X = 2 వద్ద Y ఎంత?
6. \(P(A)=0.4\), \(P(B|A)=0.5\), \(P(B)=0.2\) అయితే \(P(A|B)\) లెక్కించండి.
7. చిన్న ఉదాహరణతో Laplace Smoothing వివరించండి.

### Python Coding

8. NumPy ఉపయోగించి Degree 2 Polynomial Regression అమలు చేయండి.
9. Scikit-learn ఉపయోగించి Polynomial Regression అమలు చేయండి.
10. Python ఉపయోగించి Bayes' Theorem లెక్కించండి.
11. Iris Dataset తో GaussianNB Train చేయండి.
12. Word Counts ఉపయోగించి MultinomialNB Train చేయండి.

### Mini Project 1: Polynomial Regression

**Project: వక్రరేఖ Growth Pattern Prediction**

చేయాల్సిన పనులు:

1. వక్రరేఖ Pattern ఉన్న Numerical Dataset తయారు చేయండి.
2. Graph గీయండి.
3. Linear Regression Train చేయండి.
4. Degree 2 Polynomial Regression Train చేయండి.
5. Degree 3 Polynomial Regression Train చేయండి.
6. Models Errors పోల్చండి.
7. Overfitting మరియు Underfitting వివరించండి.

### Mini Project 2: Spam Email Classification

చేయాల్సిన పనులు:

1. Email Text Dataset తయారు చేయండి.
2. Text ను Word Counts గా మార్చండి.
3. Multinomial Naive Bayes Train చేయండి.
4. Spam లేదా Normal గా Predict చేయండి.
5. Class Probabilities చూపించండి.
6. Confusion Matrix మరియు Classification Report తో Evaluate చేయండి.
7. Laplace Smoothing ఉపయోగాన్ని వివరించండి.

---

## 25. Quick Revision Cheat Sheet

### Polynomial Regression

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Polynomial Regression | వక్రరేఖ సంబంధాలను అంచనా వేస్తుంది |
| Degree 1 | Linear |
| Degree 2 | Quadratic |
| Degree 3 | Cubic |
| Polynomial Features | X, X², X³ మొదలైనవి |
| Underfitting | Model చాలా సరళంగా ఉండటం |
| Overfitting | Noise ను కూడా నేర్చుకోవడం |
| `PolynomialFeatures()` | Polynomial Features తయారు చేస్తుంది |
| `np.polyfit()` | Polynomial Coefficients అంచనా వేస్తుంది |

ప్రధాన Formula:

$$
Y=b_0+b_1X+b_2X^2+\cdots+b_nX^n
$$

### Naive Bayes

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Bayes' Theorem | Evidence ఆధారంగా Probability Update |
| Prior | మొదట తెలిసిన Probability |
| Likelihood | Class ఆధారంగా Evidence Probability |
| Evidence | Evidence యొక్క మొత్తం Probability |
| Posterior | Evidence తర్వాత Update అయిన Probability |
| Naive Bayes | Bayes' Theorem + Conditional Independence |
| GaussianNB | Continuous Gaussian-like Features |
| MultinomialNB | Word Counts మరియు Frequencies |
| BernoulliNB | Binary Features |
| CategoricalNB | Categorical Features |
| Laplace Smoothing | Zero Probability నివారించడం |

ప్రధాన Formula:

$$
P(A|B)=\frac{P(B|A)P(A)}{P(B)}
$$

Naive Bayes Formula:

$$
P(C|X_1,\ldots,X_n)
\propto P(C)\prod_{i=1}^{n}P(X_i|C)
$$

### 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **Polynomial = వక్రరేఖ సంబంధం.**
- **Degree = అత్యధిక Power.**
- **Degree 2 = X².**
- **Degree 3 = X³.**
- **Underfitting = చాలా సరళమైన Model.**
- **Overfitting = Noise ను కూడా నేర్చుకోవడం.**
- **Prior = Evidence కు ముందు.**
- **Likelihood = ఒక Class లో Evidence వచ్చే అవకాశం.**
- **Posterior = Evidence తర్వాత.**
- **Naive = Conditional Independence Assumption.**
- **Laplace = Zero Probability నివారించడానికి Smoothing.**
- **MultinomialNB = Word Counts.**
- **GaussianNB = Continuous Numerical Features.**

### ఐదు ముఖ్యమైన విషయాలు

1. **Input మరియు Output మధ్య వక్రరేఖ సంబంధం ఉన్నప్పుడు Polynomial Regression ఉపయోగపడుతుంది.**
2. **Polynomial Regression Coefficients పరంగా Linear Model.**
3. **Polynomial Degree ఎక్కువైతే Overfitting వచ్చే అవకాశం ఉంది.**
4. **Naive Bayes అనేది Conditional Independence Assumption ఉపయోగించే Bayes' Theorem ఆధారిత Classifier.**
5. **Laplace Smoothing Zero Probability సమస్యను తగ్గిస్తుంది.**

---

## 26. Learning Resources

### Polynomial Regression

- [Scikit-learn – PolynomialFeatures](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
- [Scikit-learn – Generating Polynomial Features](https://scikit-learn.org/stable/modules/preprocessing.html#generating-polynomial-features)

### Naive Bayes

- [Scikit-learn – Naive Bayes Guide](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Scikit-learn – GaussianNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)
- [Scikit-learn – MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)

---

## 27. Self-Assessment

Chapter 11 కి వెళ్లే ముందు ఈ అంశాలు వచ్చాయో లేదో పరీక్షించుకోండి:

- [ ] Polynomial Regression వివరించగలను.
- [ ] Polynomial Degree వివరించగలను.
- [ ] Linear మరియు Polynomial Regression మధ్య తేడా చెప్పగలను.
- [ ] Polynomial Prediction చేతితో లెక్కించగలను.
- [ ] NumPy తో Polynomial Regression అమలు చేయగలను.
- [ ] Scikit-learn తో Polynomial Regression అమలు చేయగలను.
- [ ] Overfitting మరియు Underfitting వివరించగలను.
- [ ] Bayes' Theorem వివరించగలను.
- [ ] Prior, Likelihood, Evidence, Posterior గుర్తించగలను.
- [ ] Posterior Probability లెక్కించగలను.
- [ ] Naive Bayes Conditional Independence వివరించగలను.
- [ ] GaussianNB మరియు MultinomialNB మధ్య తేడా చెప్పగలను.
- [ ] Laplace Smoothing వివరించగలను.
- [ ] Scikit-learn తో Naive Bayes అమలు చేయగలను.

### 🎯 మీ అవగాహనను పరీక్షించుకోండి

1. \(Y=2+3X+X^2\) అయితే X = 3 వద్ద Y ఎంత?
2. Prior Probability మరియు Posterior Probability మధ్య తేడా ఏమిటి?
3. Word Counts ఆధారంగా Text Classification చేయడానికి సాధారణంగా ఏ Naive Bayes Algorithm ఉపయోగిస్తారు?

**తదుపరి అధ్యాయం: Chapter 11 – Logistic Regression and Polynomial Regression Practical Implementation.**

