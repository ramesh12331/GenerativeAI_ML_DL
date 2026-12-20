# 📘 అధ్యాయం 06: LOGISTIC REGRESSION

## 📌 1. Logistic Regression అంటే ఏమిటి?

### నిర్వచనం

**Logistic Regression అనేది ఒక Supervised Machine Learning Algorithm. ఇది Categorical Output కోసం Probability ను Predict చేసి Classification చేస్తుంది.**

ఇందులో Regression అనే పదం ఉన్నప్పటికీ, దీనిని ప్రధానంగా **Classification Problems** కోసం ఉపయోగిస్తాము.

### ఉదాహరణలు

| Input | Output |
|---|---|
| Student Marks | Pass / Fail |
| Email | Spam / Not Spam |
| Customer Details | Buy / Not Buy |
| Medical Test | Positive / Negative |
| Transaction | Fraud / Not Fraud |

**ముఖ్యమైన విషయం:** Linear Regression Numerical Values ను Predict చేస్తుంది. Logistic Regression Class Probabilities ను Predict చేస్తుంది.

## 📌 2. Logistic Regression ఎందుకు ఉపయోగిస్తాము?

- Target Variable Categorical గా ఉన్నప్పుడు.
- Class Probability తెలుసుకోవాలనుకున్నప్పుడు.
- Classification చేయాలనుకున్నప్పుడు.
- Features మరియు Log-Odds మధ్య Linear Relationship ఉన్నప్పుడు.

**గుర్తుంచుకోండి:** Logistic Regression ను సాధారణంగా Binary Classification కోసం ఉపయోగిస్తాము. Multiclass Classification కోసం కూడా విస్తరించిన పద్ధతులు ఉన్నాయి.

## 📌 3. Linear Regression vs Logistic Regression

| Linear Regression | Logistic Regression |
|---|---|
| Continuous Values Predict చేస్తుంది | Class Probabilities Predict చేస్తుంది |
| Regression Task | Classification Task |
| ఏ Real Number అయినా Output రావచ్చు | Probability 0 మరియు 1 మధ్య ఉంటుంది |
| Linear Equation | Linear Score + Sigmoid |
| House Price Prediction | Spam Detection |

**Memory Trick:**
- Linear Regression = Numerical Prediction.
- Logistic Regression = Classification.

## 📌 4. Binary Classification

### నిర్వచనం

**కేవలం రెండు Classes ఉన్న Classification Problem ను Binary Classification అంటారు.**

ఉదాహరణలు:

| Class 0 | Class 1 |
|---|---|
| No | Yes |
| Fail | Pass |
| Not Spam | Spam |
| Not Fraud | Fraud |
| Not Purchased | Purchased |

**ముఖ్యమైన విషయం:** 0 మరియు 1 అనేవి రెండు Classes ను సూచించే Labels.

## 📌 5. Logistic Regression Equation

మొదట Linear Score లెక్కిస్తాము.

$$
\boxed{z=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n}
$$

ఇక్కడ:

- z = Linear Score
- b₀ = Intercept
- b₁, b₂ = Coefficients
- X₁, X₂ = Input Features

**ముఖ్యమైన విషయం:** Linear Score నేరుగా Probability కాదు. దానిని Probability గా మార్చడానికి Sigmoid Function ఉపయోగిస్తాము.

## 📌 6. Sigmoid Function

### నిర్వచనం

**Sigmoid Function అనేది ఏ Real Number ను అయినా 0 మరియు 1 మధ్య విలువగా మారుస్తుంది.**

### ⭐ ముఖ్యమైన Formula

$$
\boxed{\sigma(z)=\frac{1}{1+e^{-z}}}
$$

ఇక్కడ:

- σ = Sigmoid Function
- z = Linear Score
- e = Euler's Number (సుమారు 2.71828)

### ముఖ్యమైన Values

| z | Sigmoid Output |
|---:|---:|
| -3 | 0.047 |
| -2 | 0.119 |
| -1 | 0.269 |
| 0 | 0.500 |
| 1 | 0.731 |
| 2 | 0.881 |
| 3 | 0.953 |

**గుర్తుంచుకోండి:**

- z Negative అయితే Probability 0 వైపు వెళ్తుంది.
- z = 0 అయితే Probability 0.5.
- z Positive అయితే Probability 1 వైపు వెళ్తుంది.

## 📌 7. Sigmoid Curve

Sigmoid Function ఒక **S-Shape Curve** ను రూపొందిస్తుంది.

ముఖ్యమైన లక్షణాలు:

- Output 0 మరియు 1 మధ్య ఉంటుంది.
- Input పెరిగితే Output తగ్గదు.
- Linear Score ను Probability గా మారుస్తుంది.
- Binary Logistic Regression లో ఉపయోగిస్తారు.

## 📌 8. Decision Threshold

### నిర్వచనం

**Probability ఆధారంగా Class ను నిర్ణయించే Cutoff Value ను Decision Threshold అంటారు.**

సాధారణంగా Default Threshold = 0.5.

### Rules

$$
\boxed{
P(Y=1|X)\geq0.5 \Rightarrow Class=1
}
$$

$$
\boxed{
P(Y=1|X)<0.5 \Rightarrow Class=0
}
$$

### ఉదాహరణ

| Probability | Predicted Class |
|---:|---|
| 0.20 | 0 |
| 0.40 | 0 |
| 0.50 | 1 |
| 0.70 | 1 |
| 0.90 | 1 |

**ముఖ్యమైన విషయం:** Problem అవసరాన్ని బట్టి Threshold ను మార్చవచ్చు.

## 📌 9. Odds మరియు Log-Odds

### Odds

**ఒక సంఘటన జరిగే Probability మరియు జరగని Probability మధ్య నిష్పత్తిని Odds అంటారు.**

$$
\boxed{Odds=\frac{p}{1-p}}
$$

### Log-Odds

$$
\boxed{LogOdds=\ln\left(\frac{p}{1-p}\right)}
$$

Logistic Regression లో **Log-Odds ను Input Features యొక్క Linear Function గా Model చేస్తాము.**

$$
\boxed{
\ln\left(\frac{p}{1-p}\right)
=b_0+b_1X_1+\cdots+b_nX_n
}
$$

## 📌 10. Manual Calculation – Sigmoid

ఇచ్చినది:

$$
z=2
$$

Formula:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Substitute:

$$
\sigma(2)=\frac{1}{1+e^{-2}}
$$

$$
e^{-2}\approx0.1353
$$

$$
\sigma(2)=\frac{1}{1+0.1353}
$$

$$
=\frac{1}{1.1353}
$$

$$
\boxed{\sigma(2)\approx0.881}
$$

**Final Answer = 0.881 లేదా 88.1% Probability.**

Threshold 0.5 అయితే:

$$
0.881\geq0.5
$$

**Predicted Class = 1.**

## 📌 11. Log Loss

### నిర్వచనం

**Predicted Probabilities మరియు Actual Class Labels మధ్య తేడాను కొలిచే Loss Function ను Log Loss అంటారు.**

దీనిని Binary Cross-Entropy అని కూడా అంటారు.

### ⭐ Formula

$$
\boxed{
J=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
}
$$

ఇక్కడ:

- n = Records సంఖ్య
- yᵢ = Actual Class
- pᵢ = Predicted Probability

**ముఖ్యమైన విషయం:**

- సరైన Probability Prediction కు Loss తక్కువగా ఉంటుంది.
- తప్పు మరియు ఎక్కువ Confidence ఉన్న Prediction కు Loss ఎక్కువగా ఉంటుంది.
- Model Training లో Log Loss ను తగ్గించడం లక్ష్యం.

## 📌 12. Python Implementation – Sigmoid

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.array([-3, -2, -1, 0, 1, 2, 3])

probabilities = sigmoid(z)

print("Sigmoid Values:")
print(probabilities)
```

### Expected Output

```text
Sigmoid Values:
[0.0474 0.1192 0.2689 0.5 0.7311 0.8808 0.9526]
```

**గుర్తుంచుకోండి:** `np.exp()` Exponential Function ను లెక్కిస్తుంది.

## 📌 13. Scikit-learn Implementation

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    log_loss
)

# Input feature
X = np.array([
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10]
])

# Target
Y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# Create model
model = LogisticRegression()

# Train
model.fit(X_train, y_train)

# Class prediction
y_pred = model.predict(X_test)

# Probability prediction
y_prob = model.predict_proba(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Log Loss:", log_loss(y_test, y_prob))

# New prediction
new_student = np.array([[7]])

print("Predicted Class:", model.predict(new_student))
print("Predicted Probability:", model.predict_proba(new_student))
```

**గమనిక:** ఇది నేర్చుకోవడానికి ఉపయోగించే చిన్న Dataset మాత్రమే. దీనితో వచ్చే Evaluation Results ను Real-World Performance గా భావించకూడదు.

## 📌 14. ముఖ్యమైన Scikit-learn Methods

| Method | ఉపయోగం |
|---|---|
| `LogisticRegression()` | Model సృష్టించడం |
| `fit()` | Training |
| `predict()` | Class Prediction |
| `predict_proba()` | Probability Prediction |
| `coef_` | Coefficients |
| `intercept_` | Intercept |
| `accuracy_score()` | Accuracy |
| `confusion_matrix()` | Classification Results |
| `classification_report()` | Precision, Recall, F1 |
| `log_loss()` | Log Loss |

**గుర్తుంచుకోండి:**
- `predict()` = Class Label.
- `predict_proba()` = Probability.

## 📌 15. Evaluation Metrics

### Accuracy

**మొత్తం Predictions లో సరైన Predictions శాతం.**

$$
\boxed{
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
}
$$

### Precision

**Positive గా Predict చేసిన వాటిలో నిజంగా Positive అయినవి ఎన్ని?**

$$
\boxed{Precision=\frac{TP}{TP+FP}}
$$

### Recall

**నిజంగా Positive అయిన వాటిలో సరిగ్గా గుర్తించినవి ఎన్ని?**

$$
\boxed{Recall=\frac{TP}{TP+FN}}
$$

### F1 Score

**Precision మరియు Recall యొక్క Harmonic Mean.**

$$
\boxed{
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
}
$$

### Confusion Matrix

| Term | Meaning |
|---|---|
| TP | True Positive |
| TN | True Negative |
| FP | False Positive |
| FN | False Negative |

**ముఖ్యమైన విషయం:** Classes అసమానంగా ఉన్నప్పుడు Accuracy ఒక్కటే ఉపయోగించి Model ను అంచనా వేయకూడదు.

## 📌 16. Advantages and Disadvantages

### Advantages

- సులభంగా అర్థం చేసుకోవచ్చు.
- Class Probabilities ఇస్తుంది.
- Coefficients అర్థం చేసుకోవచ్చు.
- Training వేగంగా ఉంటుంది.
- Classification కు మంచి Baseline Model.
- Regularization కు మద్దతు ఉంది.

### Disadvantages

- Features మరియు Log-Odds మధ్య Linear Relationship ను ఊహిస్తుంది.
- Complex Nonlinear Patterns ను నేర్చుకోవడంలో పరిమితులు ఉన్నాయి.
- Multicollinearity వల్ల ప్రభావం ఉండవచ్చు.
- Outliers ప్రభావితం చేయవచ్చు.
- Feature Engineering అవసరం కావచ్చు.

## 📌 17. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Regression అని మాత్రమే భావించడం | ప్రధానంగా Classification కోసం ఉపయోగిస్తారు |
| Probability మరియు Class కలపడం | Probability వేరు, Class Label వేరు |
| Threshold ఎప్పుడూ 0.5 అనుకోవడం | అవసరాన్ని బట్టి మార్చవచ్చు |
| MSE నే Standard Loss అనుకోవడం | Log Loss సాధారణంగా ఉపయోగిస్తారు |
| Class Imbalance పట్టించుకోకపోవడం | Precision, Recall, F1 చూడాలి |
| Training Data పై మాత్రమే Evaluation | Test Data ఉపయోగించాలి |
| Scaling పట్టించుకోకపోవడం | అవసరమైనప్పుడు Features Scale చేయాలి |

## 📌 18. Interview Questions

### Beginner Level

**Q1. Logistic Regression అంటే ఏమిటి?**

Answer: Categorical Output యొక్క Probability ను Predict చేసే Supervised Classification Algorithm.

**Q2. Logistic Regression అని ఎందుకు అంటారు?**

Answer: ఇది Features యొక్క Linear Function గా Log-Odds ను Model చేసి Logistic Function ద్వారా Probability ను లెక్కిస్తుంది.

**Q3. Sigmoid Function అంటే ఏమిటి?**

Answer: Real Number ను 0 మరియు 1 మధ్య Probability Value గా మారుస్తుంది.

**Q4. Decision Threshold అంటే ఏమిటి?**

Answer: Probability ను Class Label గా మార్చే Cutoff Value.

**Q5. Binary Classification అంటే ఏమిటి?**

Answer: రెండు Classes మాత్రమే ఉన్న Classification Problem.

### Intermediate Level

**Q6. Linear మరియు Logistic Regression మధ్య తేడా ఏమిటి?**

Answer: Linear Regression Continuous Values ను Predict చేస్తుంది. Logistic Regression Class Probabilities ను Predict చేస్తుంది.

**Q7. Log Loss అంటే ఏమిటి?**

Answer: Predicted Probabilities యొక్క నాణ్యతను కొలిచే Loss Function.

**Q8. `predict()` మరియు `predict_proba()` మధ్య తేడా ఏమిటి?**

Answer: `predict()` Class Labels ఇస్తుంది. `predict_proba()` Class Probabilities ఇస్తుంది.

### Scenario-Based

**Q9. Fraud Transactions గుర్తించేటప్పుడు Fraud Cases మిస్ కాకూడదు. ఏ Metric ముఖ్యమైనది?**

Answer: Recall ముఖ్యమైనది. అలాగే False Positives మరియు False Negatives ఖర్చులను బట్టి Threshold ఎంచుకోవాలి.

**Q10. Dataset లో 95% Negative Cases, 5% Positive Cases ఉన్నాయి. Accuracy ఒక్కటే సరిపోతుందా?**

Answer: సరిపోదు. Precision, Recall, F1, Confusion Matrix మరియు అవసరమైతే PR-AUC కూడా చూడాలి.

## 📌 19. Practice Questions

### Conceptual Questions

1. Logistic Regression నిర్వచించండి.
2. Classification కోసం ఎందుకు ఉపయోగిస్తారు?
3. Sigmoid Function అంటే ఏమిటి?
4. Decision Threshold అంటే ఏమిటి?
5. Odds మరియు Log-Odds వివరించండి.
6. Log Loss అంటే ఏమిటి?
7. `predict()` మరియు `predict_proba()` మధ్య తేడా ఏమిటి?

### Formula Practice

1. Linear Score Formula.
2. Sigmoid Formula.
3. Odds Formula.
4. Log-Odds Formula.
5. Binary Cross-Entropy Formula.
6. Accuracy, Precision, Recall, F1 Formulas.

### Python Practice

1. NumPy తో Sigmoid రాయండి.
2. Scikit-learn తో Logistic Regression Train చేయండి.
3. Class Probabilities లెక్కించండి.
4. Classification Threshold మార్చండి.
5. Confusion Matrix రూపొందించండి.
6. Precision, Recall, F1 లెక్కించండి.

### Mini Project

**Student Pass/Fail Prediction Using Logistic Regression**

Features:
- Study Hours
- Attendance
- Assignment Score

Target:
- Pass = 1
- Fail = 0

Tasks:

1. Dataset తయారు చేయండి.
2. Data ను పరిశీలించండి.
3. Training మరియు Testing Data గా విభజించండి.
4. Logistic Regression Train చేయండి.
5. Probabilities Predict చేయండి.
6. Class Labels Predict చేయండి.
7. Confusion Matrix తయారు చేయండి.
8. Precision, Recall, F1 లెక్కించండి.
9. Threshold మార్చినప్పుడు వచ్చే మార్పును వివరించండి.

## 📌 20. Quick Revision

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| Logistic Regression | Classification Algorithm |
| Binary Classification | రెండు Classes |
| Linear Score | z = b₀ + b₁X₁ + ... |
| Sigmoid | Probability గా మారుస్తుంది |
| Probability | 0 మరియు 1 మధ్య |
| Threshold | Class ను నిర్ణయిస్తుంది |
| Odds | p / (1 − p) |
| Log-Odds | ln(p / (1 − p)) |
| Log Loss | Probability Prediction Error |
| `predict()` | Class Label |
| `predict_proba()` | Probability |

### ⭐ ముఖ్యమైన 10 పాయింట్లు

1. **Logistic Regression ప్రధానంగా Classification Algorithm.**
2. **ఇది Class Probability ను Predict చేస్తుంది.**
3. **Sigmoid Function Score ను Probability గా మారుస్తుంది.**
4. **Sigmoid Output 0 మరియు 1 మధ్య ఉంటుంది.**
5. **సాధారణ Default Threshold 0.5.**
6. **Odds = p / (1 − p).**
7. **Log-Odds ను Linear Function గా Model చేస్తుంది.**
8. **Log Loss సాధారణ Training Loss.**
9. **`predict()` Class Label ఇస్తుంది.**
10. **`predict_proba()` Probability ఇస్తుంది.**

## 📌 21. Important Formulas

### Linear Score

$$
\boxed{z=b_0+b_1X_1+\cdots+b_nX_n}
$$

### Sigmoid Function

$$
\boxed{\sigma(z)=\frac{1}{1+e^{-z}}}
$$

### Odds

$$
\boxed{Odds=\frac{p}{1-p}}
$$

### Log-Odds

$$
\boxed{\ln\left(\frac{p}{1-p}\right)=z}
$$

### Binary Cross-Entropy

$$
\boxed{
J=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
}
$$

### Accuracy

$$
\boxed{Accuracy=\frac{TP+TN}{TP+TN+FP+FN}}
$$

### Precision

$$
\boxed{Precision=\frac{TP}{TP+FP}}
$$

### Recall

$$
\boxed{Recall=\frac{TP}{TP+FN}}
$$

### F1 Score

$$
\boxed{F1=2\times\frac{Precision\times Recall}{Precision+Recall}}
$$

## 🎯 FINAL MEMORY TRICK

**LOGISTIC REGRESSION = LINEAR SCORE + SIGMOID + PROBABILITY + CLASSIFICATION**

- **z:** Linear Score.
- **Sigmoid:** Probability గా మారుస్తుంది.
- **Probability:** 0 మరియు 1 మధ్య ఉంటుంది.
- **Threshold:** Class ను నిర్ణయిస్తుంది.
- **Log Loss:** Probability Prediction Error ను కొలుస్తుంది.

### ఒక వాక్యంలో సారాంశం

**Logistic Regression అనేది Linear Score మరియు Sigmoid Function ఉపయోగించి Class Probability ను Predict చేసి Classification చేసే Supervised Machine Learning Algorithm.**

### తదుపరి అధ్యాయం

**CHAPTER 07 – EVALUATION METRICS**