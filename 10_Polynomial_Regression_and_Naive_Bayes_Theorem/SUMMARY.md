# 📘 Chapter 10 – Final Revision Notes
## Polynomial Regression & Naive Bayes Theorem

---

# PART A: 📈 POLYNOMIAL REGRESSION

## 1. Quick Concept Revision

| Concept | Simple Meaning | Memory Trick |
|---|---|---|
| Polynomial Regression | Predicts numerical values using curved patterns | Curve = Polynomial |
| Linear Regression | Models a straight-line relationship | Straight line |
| Polynomial Features | Creates X², X³, etc. | Add powers |
| Polynomial Degree | Highest power of X | Degree = Highest power |
| Degree 1 | Straight line | X |
| Degree 2 | Quadratic curve | X² |
| Degree 3 | Cubic curve | X³ |
| Underfitting | Model is too simple | Less learning |
| Overfitting | Model learns noise | Memorizes data |
| Interaction Feature | Represents combined effects of features | X1 × X2 |

## 2. Important Formulas

**General Polynomial Regression:**

```text
Y = b0 + b1X + b2X² + ... + bnXⁿ
```

| Formula | Meaning |
|---|---|
| Y = b0 + b1X | Degree 1 |
| Y = b0 + b1X + b2X² | Degree 2 |
| Y = b0 + b1X + b2X² + b3X³ | Degree 3 |

**Symbols:**

| Symbol | Meaning |
|---|---|
| Y | Predicted output |
| X | Input feature |
| b0 | Intercept |
| b1 | Coefficient of X |
| b2 | Coefficient of X² |
| n | Polynomial degree |

## 3. Manual Calculation

Given:

```text
Y = X² + 2
X = 5
```

Calculation:

```text
Y = 5² + 2
Y = 25 + 2
Y = 27
```

**Answer: 27**

## 4. Important Python Functions

| Function | Purpose |
|---|---|
| `np.polyfit(X, y, 2)` | Estimates polynomial coefficients |
| `np.polyval(coefficients, X)` | Predicts using polynomial coefficients |
| `PolynomialFeatures(degree=2)` | Creates polynomial features |
| `LinearRegression()` | Fits the regression model |
| `make_pipeline()` | Combines feature transformation and model |
| `model.fit()` | Trains the model |
| `model.predict()` | Predicts output |
| `np.linspace()` | Generates evenly spaced values for plotting |

**Remember:**

```python
PolynomialFeatures(degree=2)
```

Creates features such as:

```text
X, X²
```

For two input features, degree 2 can also create:

```text
X1, X2, X1², X1*X2, X2²
```

## 5. Underfitting vs Overfitting

| Underfitting | Overfitting |
|---|---|
| Model is too simple | Model is too complex |
| Misses important patterns | Learns noise |
| Poor training performance | Very good training performance may occur |
| Poor generalization | Poor performance on unseen data |
| Example: Degree 1 for strongly curved data | Example: Very high degree for a small dataset |

**How to choose the degree?**

1. Try different polynomial degrees.
2. Train using training data.
3. Compare validation performance or cross-validation.
4. Select a suitable degree.
5. Evaluate once on untouched test data.

**Important:** Higher degree does not always mean better performance.

---

# PART B: 🧠 NAIVE BAYES THEOREM

## 6. Bayes' Theorem – Quick Revision

**Definition:** Bayes' Theorem calculates the probability of an event using prior knowledge and new evidence.

### Main Formula

```text
P(A|B) = [P(B|A) * P(A)] / P(B)
```

| Term | Name | Simple Meaning | Memory Trick |
|---|---|---|---|
| P(A) | Prior | Probability before evidence | Before |
| P(B\|A) | Likelihood | Probability of evidence when A is true | Given A |
| P(B) | Evidence | Overall probability of evidence | Total |
| P(A\|B) | Posterior | Updated probability after evidence | After |

**Easy memory trick:**

- Prior = Before evidence.
- Likelihood = Evidence under a hypothesis.
- Evidence = Overall probability.
- Posterior = After evidence.

## 7. Manual Bayes' Theorem Calculation

Given:

```text
P(Spam) = 0.4
P(Free|Spam) = 0.75
P(Free) = 0.40
```

Find:

```text
P(Spam|Free)
```

Calculation:

```text
P(Spam|Free)
= [P(Free|Spam) * P(Spam)] / P(Free)

= (0.75 * 0.4) / 0.40

= 0.30 / 0.40

= 0.75
```

**Answer: 75%**

## 8. What is Naive Bayes?

**Definition:** Naive Bayes is a supervised machine learning classification algorithm based on Bayes' Theorem.

It assumes that features are conditionally independent given the class.

### Main Formula

```text
P(C|X1, X2, ..., Xn)
∝ P(C) * P(X1|C) * P(X2|C) * ... * P(Xn|C)
```

| Symbol | Meaning |
|---|---|
| C | Class |
| Xi | Input feature |
| P(C) | Prior probability |
| P(Xi\|C) | Likelihood |
| P(C\|X1,...,Xn) | Posterior probability |

### Classification Rule

```text
Predicted Class = Class with the highest posterior probability
```

**Why is it called Naive?**

Because it assumes conditional independence between features given the class.

Example:

- Free
- Offer
- Prize

The model treats these words as conditionally independent given the Spam or Normal class.

## 9. Types of Naive Bayes

| Algorithm | Suitable Data | Example | Memory Trick |
|---|---|---|---|
| GaussianNB | Continuous numerical features modeled with Gaussian distributions | Height, Weight, Iris | Gaussian = Numerical |
| MultinomialNB | Counts and frequencies | Word counts | Multi = Counts |
| BernoulliNB | Binary features (0 or 1) | Word present or absent | Bernoulli = Binary |
| CategoricalNB | Categorical features | Sunny, Rainy, Cloudy | Category = Labels |
| ComplementNB | Often useful for imbalanced text data | Text classification | Complement = Text |

**Most Important:**

- GaussianNB = Continuous numerical features.
- MultinomialNB = Word counts.
- BernoulliNB = Binary features.
- CategoricalNB = Categorical values.

## 10. Laplace Smoothing

**Definition:** Laplace Smoothing adds a small count to avoid zero probabilities.

### Categorical Feature Formula

```text
P(xi|C) = [Count(xi,C) + 1] / [Count(C) + K]
```

### Multinomial Formula

```text
P(w|C) = [Count(w,C) + alpha] /
         [TotalWords(C) + alpha * V]
```

| Symbol | Meaning |
|---|---|
| Count(w,C) | Count of word in class |
| TotalWords(C) | Total word count in class |
| Alpha | Smoothing parameter |
| V | Vocabulary size |
| K | Number of possible categories |

**Important:**

```text
Alpha = 1 → Laplace Smoothing
```

**Memory Trick:** Add one to avoid zero probability.

---

# PART C: ⚖️ IMPORTANT COMPARISONS

## 11. Polynomial Regression vs Naive Bayes

| Feature | Polynomial Regression | Naive Bayes |
|---|---|---|
| Learning | Supervised | Supervised |
| Main task | Regression | Classification |
| Output | Numerical value | Class label / probabilities |
| Foundation | Polynomial features + Regression | Bayes' Theorem |
| Example | Predict salary | Spam detection |
| Main idea | Curved relationship | Class probability |

**Remember:**

- Polynomial Regression → Predicts numbers.
- Naive Bayes → Predicts classes.

## 12. Linear Regression vs Polynomial Regression

| Linear Regression | Polynomial Regression |
|---|---|
| Straight-line relationship | Can model curved relationships |
| Uses X | Uses X, X², X³, etc. |
| Degree 1 | Degree 2 or higher |
| Simpler model | More flexible model |

**Interview Point:** Polynomial Regression is still linear in its coefficients, even though it models a nonlinear relationship with the original input.

## 13. Important Advantages and Disadvantages

| Algorithm | Advantages | Disadvantages |
|---|---|---|
| Polynomial Regression | Captures curved patterns; easy to implement | High degree can overfit; extrapolation may be unreliable |
| Naive Bayes | Fast; simple; useful for text classification | Conditional independence assumption may not hold; probabilities may be poorly calibrated |

---

# PART D: 💻 PYTHON QUICK REVISION

## 14. Polynomial Regression

```python
import numpy as np

X = np.array([1, 2, 3, 4])
y = np.array([3, 6, 11, 18])

# Degree 2
coefficients = np.polyfit(X, y, 2)

# Predictions
y_pred = np.polyval(coefficients, X)

# New prediction
prediction = np.polyval(coefficients, 5)

print(coefficients)
print(y_pred)
print(prediction)
```

## 15. Polynomial Regression – Scikit-learn

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)

model.fit(X.reshape(-1, 1), y)

prediction = model.predict([[6]])

print(prediction)
```

## 16. Bayes' Theorem Using Python

```python
p_spam = 0.4
p_free_given_spam = 0.75
p_free = 0.40

p_spam_given_free = (
    p_free_given_spam * p_spam
) / p_free

print(p_spam_given_free)
```

Output:

```text
0.75
```

## 17. Naive Bayes – Scikit-learn

| Python Class | Purpose |
|---|---|
| `GaussianNB()` | Numerical classification |
| `MultinomialNB()` | Count-based text classification |
| `BernoulliNB()` | Binary features |
| `CategoricalNB()` | Categorical features |
| `ComplementNB()` | Text classification |

Important methods:

| Method | Purpose |
|---|---|
| `model.fit(X_train, y_train)` | Train |
| `model.predict(X_test)` | Predict classes |
| `model.predict_proba(X_test)` | Predict class probabilities |
| `accuracy_score()` | Calculate accuracy |
| `confusion_matrix()` | Evaluate predictions |
| `classification_report()` | Show classification metrics |

---

# PART E: 🎯 INTERVIEW QUICK REVISION

| Question | Short Answer |
|---|---|
| What is Polynomial Regression? | Regression using polynomial features to model curved patterns. |
| What is polynomial degree? | Highest power of the input feature. |
| Why use Polynomial Regression? | To capture curved relationships. |
| Can a higher degree cause overfitting? | Yes. |
| Is Polynomial Regression linear? | Linear in its coefficients. |
| What is Bayes' Theorem? | A formula to update probability using evidence. |
| What is Prior? | Initial probability. |
| What is Posterior? | Updated probability after evidence. |
| What is Naive Bayes? | A classification algorithm based on Bayes' Theorem. |
| Why is it called Naive? | It assumes conditional independence given the class. |
| What is Laplace Smoothing? | A method to prevent zero probabilities. |
| Which NB is used for word counts? | MultinomialNB. |
| Which NB is used for binary features? | BernoulliNB. |
| Which NB is used for continuous Gaussian-like data? | GaussianNB. |

---

# PART F: 🧠 LAST-MINUTE MEMORY TRICKS

| Remember This | Meaning |
|---|---|
| Polynomial = Curve | Models curved relationships |
| Degree = Highest Power | Maximum power of X |
| X² = Degree 2 | Quadratic |
| X³ = Degree 3 | Cubic |
| Underfitting = Too Simple | Misses patterns |
| Overfitting = Memorizes Noise | Poor generalization |
| Prior = Before | Initial probability |
| Likelihood = Given Class | Evidence under a class |
| Evidence = Total | Overall probability |
| Posterior = After | Updated probability |
| Naive = Independence | Conditional independence assumption |
| Laplace = Add One | Avoid zero probability |
| Multinomial = Counts | Word counts |
| Bernoulli = Binary | 0 or 1 |
| Gaussian = Normal | Continuous numerical features |

## ⭐ Five Most Important Takeaways

1. Polynomial Regression is useful for modeling curved numerical relationships.
2. Polynomial degree represents the highest power of the input feature.
3. A high polynomial degree can cause overfitting.
4. Naive Bayes uses Bayes' Theorem and assumes conditional independence given the class.
5. Laplace Smoothing prevents zero probabilities.

---

# ✅ SELF-ASSESSMENT CHECKLIST

- [ ] I can explain Polynomial Regression.
- [ ] I can identify polynomial degrees.
- [ ] I can calculate polynomial predictions manually.
- [ ] I can implement Polynomial Regression using NumPy.
- [ ] I can explain underfitting and overfitting.
- [ ] I can explain Bayes' Theorem.
- [ ] I can identify Prior, Likelihood, Evidence, and Posterior.
- [ ] I can solve a Bayes' Theorem numerical problem.
- [ ] I can explain Naive Bayes.
- [ ] I can differentiate GaussianNB, MultinomialNB, and BernoulliNB.
- [ ] I can explain Laplace Smoothing.
- [ ] I can implement Naive Bayes using Scikit-learn.

**🎓 Chapter 10 Complete – Ready for Chapter 11!**