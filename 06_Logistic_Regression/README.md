# 📘 CHAPTER 06: LOGISTIC REGRESSION

> 🎯 **Main Goal:** Understand how Logistic Regression predicts class probabilities and performs classification.

---

## 📌 1. What is Logistic Regression?

### Definition

**Logistic Regression is a Supervised Machine Learning algorithm used to predict the probability of a categorical outcome, commonly for classification problems.**

Although its name contains "Regression", **it is mainly used for Classification tasks**.

### Examples

| Input | Predicted Output |
|---|---|
| Student marks | Pass / Fail |
| Email content | Spam / Not Spam |
| Customer information | Will Buy / Will Not Buy |
| Medical test information | Positive / Negative |
| Transaction details | Fraud / Not Fraud |

**Important:** Linear Regression predicts continuous numerical values, while Logistic Regression predicts class probabilities.

### తెలుగు వివరణ

Logistic Regression అనేది ఒక **Supervised Machine Learning Algorithm**. ఇది ఇచ్చిన Input ఆధారంగా ఒక సంఘటన జరిగే Probability ను అంచనా వేస్తుంది.

ఆ Probability ఆధారంగా ఒక Class ను నిర్ణయిస్తుంది.

ఉదాహరణకు:
- Email Spam లేదా Not Spam.
- Student Pass లేదా Fail.
- Customer Product కొనుగోలు చేస్తాడా లేదా.

---

## 📌 2. Why Do We Use Logistic Regression?

We use Logistic Regression when:

- The target variable is categorical.
- We want to predict class probabilities.
- We need a classification model with interpretable coefficients.
- The relationship between features and log-odds can be represented linearly.

**Important sentence:** Logistic Regression is commonly used for binary classification, but extensions are available for multiclass classification.

---

## 📌 3. Linear Regression vs Logistic Regression

| Linear Regression | Logistic Regression |
|---|---|
| Predicts continuous values | Predicts class probabilities |
| Regression task | Classification task |
| Output can be any real number | Probability is between 0 and 1 |
| Uses a linear equation | Uses a linear score followed by a sigmoid function for binary classification |
| Example: House Price | Example: Spam Detection |

**Remember:**
- Linear Regression → Numerical Prediction.
- Logistic Regression → Classification.

---

## 📌 4. Understanding Binary Classification

### Definition

**Binary Classification is a classification problem with exactly two possible classes.**

Examples:

| Class 0 | Class 1 |
|---|---|
| No | Yes |
| Fail | Pass |
| Not Spam | Spam |
| Not Fraud | Fraud |
| Not Purchased | Purchased |

**Important:** The values 0 and 1 are labels representing two classes.

---

## 📌 5. Logistic Regression Equation

Logistic Regression first calculates a linear score:

$$
\boxed{z=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n}
$$

Where:

| Symbol | Meaning |
|---|---|
| z | Linear score |
| b₀ | Intercept |
| b₁, b₂ | Model coefficients |
| X₁, X₂ | Input features |

**Important:** The linear score can be any real number. It is not itself a probability.

To convert this score into a probability, Logistic Regression uses the **Sigmoid Function**.

---

## 📌 6. What is the Sigmoid Function?

### Definition

**The Sigmoid Function converts any real-valued input into a value between 0 and 1.**

### ⭐ Most Important Formula

$$
\boxed{\sigma(z)=\frac{1}{1+e^{-z}}}
$$

Where:

- σ = Sigmoid function.
- z = Linear score.
- e = Euler's number, approximately 2.71828.

### Important Values

| z | Sigmoid Output |
|---:|---:|
| -3 | 0.047 |
| -2 | 0.119 |
| -1 | 0.269 |
| 0 | 0.500 |
| 1 | 0.731 |
| 2 | 0.881 |
| 3 | 0.953 |

**Remember:**
- When z is very negative, probability approaches 0.
- When z = 0, probability is 0.5.
- When z is very positive, probability approaches 1.

### తెలుగు వివరణ

Sigmoid Function అనేది Linear Score ను 0 మరియు 1 మధ్య Probability గా మారుస్తుంది.

- z Negative గా ఉంటే Probability తక్కువగా ఉంటుంది.
- z = 0 అయితే Probability 0.5.
- z Positive గా పెరిగితే Probability 1 వైపు వెళ్తుంది.

---

## 📌 7. Understanding the Sigmoid Curve

The Sigmoid Function creates an **S-shaped curve**.

**Important properties:**
- Output is always greater than 0 and less than 1 for finite inputs.
- It is increasing.
- It converts linear scores into probabilities.
- It is used in binary Logistic Regression.

### Probability Interpretation

| Probability | Interpretation |
|---:|---|
| 0.10 | 10% probability |
| 0.30 | 30% probability |
| 0.50 | 50% probability |
| 0.70 | 70% probability |
| 0.90 | 90% probability |

---

## 📌 8. Decision Threshold

### Definition

**A Decision Threshold is the probability cutoff used to convert predicted probabilities into class labels.**

The common default threshold is 0.5.

### Rule

$$
\boxed{
\text{If }P(Y=1|X)\geq0.5,\quad \hat Y=1
}
$$

$$
\boxed{
\text{If }P(Y=1|X)<0.5,\quad \hat Y=0
}
$$

### Example

| Predicted Probability | Predicted Class |
|---:|---|
| 0.20 | 0 |
| 0.40 | 0 |
| 0.50 | 1 |
| 0.70 | 1 |
| 0.90 | 1 |

**Important:** The threshold can be changed depending on the problem and the cost of false positives and false negatives.

### తెలుగు వివరణ

Decision Threshold అనేది Probability ఆధారంగా Class ను నిర్ణయించే Cutoff Value.

సాధారణంగా 0.5 ఉపయోగిస్తారు.

- Probability 0.5 లేదా అంతకంటే ఎక్కువ ఉంటే Class 1.
- Probability 0.5 కంటే తక్కువ ఉంటే Class 0.

---

## 📌 9. Odds and Log-Odds

### Odds

**Odds represent the ratio of the probability that an event happens to the probability that it does not happen.**

$$
\boxed{\text{Odds}=\frac{p}{1-p}}
$$

Where p is the probability of Class 1.

### Log-Odds

$$
\boxed{\text{Log-Odds}=\ln\left(\frac{p}{1-p}\right)}
$$

Logistic Regression models the **log-odds as a linear function of the input features**.

$$
\boxed{
\ln\left(\frac{p}{1-p}\right)
=b_0+b_1X_1+\cdots+b_nX_n
}
$$

**Important:** This is the mathematical foundation of Logistic Regression.

---

## 📌 10. Manual Calculation – Sigmoid

Given:

$$
z=2
$$

Sigmoid formula:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Substitute:

$$
\sigma(2)=\frac{1}{1+e^{-2}}
$$

Since:

$$
e^{-2}\approx0.1353
$$

Therefore:

$$
\sigma(2)=\frac{1}{1+0.1353}
$$

$$
\sigma(2)=\frac{1}{1.1353}
$$

$$
\boxed{\sigma(2)\approx0.881}
$$

**Final Answer: 0.881 or 88.1% probability.**

If the decision threshold is 0.5:

$$
0.881\geq0.5
$$

**Predicted Class = 1.**

---

## 📌 11. Cost Function – Log Loss

### Definition

**Log Loss measures how well predicted probabilities match the actual binary class labels.**

Logistic Regression commonly uses Binary Cross-Entropy (Log Loss).

### ⭐ Formula

$$
\boxed{
J=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
}
$$

Where:

| Symbol | Meaning |
|---|---|
| n | Number of observations |
| yᵢ | Actual class |
| pᵢ | Predicted probability |
| log | Natural logarithm |

### Understanding

- A correct and confident prediction gives a small loss.
- A wrong and confident prediction gives a large loss.
- The training objective is to minimize Log Loss.

**Important:** Logistic Regression does not normally use ordinary squared error as its standard classification loss.

---

## 📌 12. Python Implementation – Sigmoid From Scratch

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Linear scores
z = np.array([-3, -2, -1, 0, 1, 2, 3])

# Calculate probabilities
probabilities = sigmoid(z)

print("Sigmoid Values:")
print(probabilities)
```

### Expected Output

```text
Sigmoid Values:
[0.0474 0.1192 0.2689 0.5 0.7311 0.8808 0.9526]
```

**Remember:** `np.exp()` calculates the exponential function.

---

## 📌 13. Logistic Regression Using Scikit-learn

### Binary Classification Example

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

# Input feature: Study Hours
X = np.array([
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10]
])

# Target: 0 = Fail, 1 = Pass
Y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict class labels
y_pred = model.predict(X_test)

# Predict probabilities
y_prob = model.predict_proba(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Log Loss:", log_loss(y_test, y_prob))

# Predict new student
new_student = np.array([[7]])

print("Predicted Class:", model.predict(new_student))
print("Predicted Probability:", model.predict_proba(new_student))
```

**Important:** This is a small educational dataset. Its test results are not reliable evidence of real-world performance.

---

## 📌 14. Important Scikit-learn Methods

| Method | Purpose |
|---|---|
| `LogisticRegression()` | Creates classification model |
| `fit()` | Trains model |
| `predict()` | Predicts class labels |
| `predict_proba()` | Predicts class probabilities |
| `coef_` | Returns coefficients |
| `intercept_` | Returns intercept |
| `accuracy_score()` | Calculates accuracy |
| `confusion_matrix()` | Shows classification results |
| `classification_report()` | Displays precision, recall and F1 |
| `log_loss()` | Calculates Log Loss |

**Remember:**
- `predict()` → Class label.
- `predict_proba()` → Probability.

---

## 📌 15. Evaluation Metrics

### Accuracy

**Accuracy measures the proportion of correct predictions.**

$$
\boxed{
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
}
$$

### Precision

**Precision measures how many predicted positive cases are actually positive.**

$$
\boxed{
Precision=\frac{TP}{TP+FP}
}
$$

### Recall

**Recall measures how many actual positive cases are correctly identified.**

$$
\boxed{
Recall=\frac{TP}{TP+FN}
}
$$

### F1 Score

**F1 Score is the harmonic mean of Precision and Recall.**

$$
\boxed{
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
}
$$

### Confusion Matrix Terms

| Term | Meaning |
|---|---|
| TP | True Positive |
| TN | True Negative |
| FP | False Positive |
| FN | False Negative |

**Important:** Accuracy alone may be misleading when classes are imbalanced.

---

## 📌 16. Advantages and Disadvantages

### Advantages

- Simple and easy to implement.
- Provides class probabilities.
- Coefficients are interpretable.
- Fast training on many small and medium datasets.
- Useful baseline for classification.
- Supports regularization.

### Disadvantages

- Assumes a linear relationship between features and log-odds.
- May struggle with complex nonlinear patterns.
- Sensitive to multicollinearity.
- Can be affected by outliers.
- Requires suitable feature engineering for complex relationships.

---

## 📌 17. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Calling it a regression prediction model | It is mainly used for classification |
| Confusing probability with class | Probability is not the final label |
| Assuming threshold is always 0.5 | Threshold can be tuned |
| Using MSE as standard classification loss | Log Loss is commonly used |
| Ignoring class imbalance | Examine Precision, Recall and F1 |
| Evaluating only on training data | Use unseen test data |
| Ignoring scaling | Scale features when appropriate |

---

## 📌 18. Interview Questions

### Beginner Level

**Q1. What is Logistic Regression?**

Answer: A supervised classification algorithm that estimates the probability of a categorical outcome.

**Q2. Why is it called Logistic Regression?**

Answer: It models the log-odds as a linear function of the features and uses a logistic (sigmoid) function to calculate probabilities.

**Q3. What is the Sigmoid Function?**

Answer: A function that converts a real-valued score into a value between 0 and 1.

**Q4. What is a Decision Threshold?**

Answer: A cutoff probability used to convert predicted probabilities into class labels.

**Q5. What is Binary Classification?**

Answer: A classification problem with two possible classes.

### Intermediate Level

**Q6. What is the difference between Linear and Logistic Regression?**

Answer: Linear Regression predicts continuous values, whereas Logistic Regression predicts class probabilities.

**Q7. What is Log Loss?**

Answer: A loss function that measures the quality of predicted class probabilities.

**Q8. What is the difference between `predict()` and `predict_proba()`?**

Answer: `predict()` returns class labels, while `predict_proba()` returns class probabilities.

### Scenario-Based

**Q9. Your model detects fraudulent transactions. Missing fraud cases is costly. What should you consider?**

Answer: Focus on Recall and choose a suitable classification threshold based on the cost of false negatives and false positives.

**Q10. Your dataset has 95% negative cases and 5% positive cases. Is accuracy enough?**

Answer: No. Also examine Precision, Recall, F1 Score, the confusion matrix and potentially PR-AUC.

---

## 📌 19. Practice Questions

### Conceptual Questions

1. Define Logistic Regression.
2. Why is Logistic Regression used for Classification?
3. What is a Sigmoid Function?
4. What is a Decision Threshold?
5. Explain Odds and Log-Odds.
6. What is Log Loss?
7. What is the difference between `predict()` and `predict_proba()`?

### Formula Practice

Write and explain:

1. Linear score equation.
2. Sigmoid formula.
3. Odds formula.
4. Log-Odds formula.
5. Binary Cross-Entropy formula.
6. Accuracy, Precision, Recall and F1 formulas.

### Python Practice

1. Implement Sigmoid using NumPy.
2. Train Logistic Regression using Scikit-learn.
3. Calculate class probabilities.
4. Change the classification threshold.
5. Generate a confusion matrix.
6. Calculate Precision, Recall and F1.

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
1. Create or load a dataset.
2. Inspect the data.
3. Split training and testing data.
4. Train Logistic Regression.
5. Predict probabilities.
6. Predict class labels.
7. Evaluate using a confusion matrix.
8. Calculate Precision, Recall and F1.
9. Explain the effect of changing the threshold.

---

## 📌 20. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Logistic Regression | Classification algorithm |
| Binary Classification | Two classes |
| Linear Score | z = b₀ + b₁X₁ + ... |
| Sigmoid | Converts score into probability |
| Probability | Value between 0 and 1 |
| Threshold | Converts probability into class |
| Odds | p / (1 − p) |
| Log-Odds | ln(p / (1 − p)) |
| Log Loss | Measures probability prediction error |
| `predict()` | Class label |
| `predict_proba()` | Class probability |

### ⭐ Top 10 Important Points

1. **Logistic Regression is mainly a Classification algorithm.**
2. **It predicts class probabilities.**
3. **The Sigmoid Function converts scores into probabilities.**
4. **The Sigmoid output is between 0 and 1.**
5. **The default classification threshold is commonly 0.5.**
6. **Odds = p / (1 − p).**
7. **Log-Odds are modeled as a linear function of features.**
8. **Log Loss is a common training loss.**
9. **`predict()` returns class labels.**
10. **`predict_proba()` returns probabilities.**

---

## 📌 21. Important Formulas – Final Revision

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

---

## 📌 22. Learning Resources

- [Scikit-learn Logistic Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Scikit-learn Linear Models Guide](https://scikit-learn.org/stable/modules/linear_model.html)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [StatQuest YouTube Channel](https://www.youtube.com/@statquest)

---

## 📌 23. Self-Assessment Checklist

- [ ] I understand Logistic Regression.
- [ ] I understand Binary Classification.
- [ ] I know the difference between Linear and Logistic Regression.
- [ ] I understand the Sigmoid Function.
- [ ] I can calculate Sigmoid manually.
- [ ] I understand Decision Threshold.
- [ ] I understand Odds and Log-Odds.
- [ ] I understand Log Loss.
- [ ] I can implement Logistic Regression using Scikit-learn.
- [ ] I can calculate Accuracy, Precision, Recall and F1.

---

## 🎯 FINAL MEMORY TRICK

**LOGISTIC REGRESSION = LINEAR SCORE + SIGMOID + PROBABILITY + CLASSIFICATION**

- **z:** Linear score.
- **Sigmoid:** Converts score into probability.
- **Probability:** Value between 0 and 1.
- **Threshold:** Converts probability into class.
- **Log Loss:** Measures probability prediction error.

### 🧠 One-Sentence Summary

**Logistic Regression is a supervised classification algorithm that uses a linear score and the sigmoid function to estimate class probabilities and assign class labels.**

### NEXT CHAPTER

**CHAPTER 07 – EVALUATION METRICS**