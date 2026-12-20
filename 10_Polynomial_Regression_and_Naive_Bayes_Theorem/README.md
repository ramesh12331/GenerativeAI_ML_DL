

# 📘 Chapter 10: Polynomial Regression and Naive Bayes Theorem

## 🎯 Learning Objectives

After completing this chapter, you will understand:

### Polynomial Regression
- What Polynomial Regression is.
- Why Linear Regression may fail on curved data.
- Polynomial degree and polynomial features.
- Mathematical formulas.
- Manual polynomial calculations.
- How to implement Polynomial Regression using NumPy and Scikit-learn.
- Overfitting and underfitting in Polynomial Regression.

### Naive Bayes
- What Bayes' Theorem is.
- Prior, Likelihood, Evidence, and Posterior Probability.
- How Naive Bayes performs classification.
- Conditional independence assumption.
- Manual probability calculations.
- Types of Naive Bayes algorithms.
- Laplace Smoothing.
- Python implementation using Scikit-learn.

---

# PART A: POLYNOMIAL REGRESSION

## 1. What is Polynomial Regression?

**Definition:** Polynomial Regression is a Regression technique that models the relationship between an input feature and a target variable using polynomial terms such as \(X^2\), \(X^3\), and higher powers.

In simple words:

**Polynomial Regression is used when the relationship between input and output follows a curved pattern instead of a straight line.**

### Real-world example: Salary and Experience

Imagine a company where salary increases with experience, but the increase is not constant.

- At the beginning, salary increases slowly.
- After gaining experience, salary increases faster.
- At senior levels, the salary growth pattern may change again.

A straight-line model may not represent this relationship accurately.

Polynomial Regression can model curved relationships.

### Linear Regression vs Polynomial Regression

| Linear Regression | Polynomial Regression |
|---|---|
| Models a straight-line relationship | Models a curved relationship |
| Uses features such as X | Uses X, X², X³, etc. |
| Equation: \(Y=mX+c\) | Equation: \(Y=b_0+b_1X+b_2X^2+\cdots\) |
| Degree 1 | Degree 2 or higher |
| Suitable for approximately linear patterns | Suitable for certain nonlinear patterns |

**Important:** Polynomial Regression is still linear in its coefficients. It becomes nonlinear with respect to the original input feature because it includes polynomial powers.

---

## 2. Why Do We Need Polynomial Regression?

Consider the following dataset:

| X | Y |
|---:|---:|
| 1 | 3 |
| 2 | 6 |
| 3 | 11 |
| 4 | 18 |
| 5 | 27 |

The values follow this relationship:

$$
Y=X^2+2
$$

If we use a straight line, it may not capture the curved pattern accurately.

Polynomial Regression creates additional features such as:

- X
- X²

The model can then learn the curved relationship.

### Visual understanding

<image-placeholder />

- Linear Regression: Straight line.
- Polynomial Regression: Curved line.
- A suitable polynomial degree can capture the underlying pattern.

---

## 3. Polynomial Regression Formula

For a degree-2 polynomial:

$$
Y=b_0+b_1X+b_2X^2
$$

For a degree-3 polynomial:

$$
Y=b_0+b_1X+b_2X^2+b_3X^3
$$

General formula:

$$
Y=b_0+b_1X+b_2X^2+\cdots+b_nX^n
$$

### Meaning of symbols

| Symbol | Meaning |
|---|---|
| Y | Predicted target value |
| X | Input feature |
| \(b_0\) | Intercept |
| \(b_1\) | Coefficient of X |
| \(b_2\) | Coefficient of X² |
| \(b_3\) | Coefficient of X³ |
| n | Polynomial degree |

### What is Polynomial Degree?

Polynomial degree tells us the highest power of the input feature used by the model.

| Degree | Equation | Shape |
|---:|---|---|
| 1 | \(Y=b_0+b_1X\) | Straight line |
| 2 | \(Y=b_0+b_1X+b_2X^2\) | Quadratic curve |
| 3 | \(Y=b_0+b_1X+b_2X^2+b_3X^3\) | Cubic curve |
| 4 | Includes X⁴ | More flexible curve |

**Higher degree does not automatically mean a better model.**

---

## 4. Polynomial Features

Polynomial Regression works by transforming original features into polynomial features.

For example, if:

```python
X = 2
```

Degree 2 generates:

```text
1, X, X²
1, 2, 4
```

Degree 3 generates:

```text
1, X, X², X³
1, 2, 4, 8
```

For two input features X1 and X2, degree 2 can generate:

$$
1,\ X_1,\ X_2,\ X_1^2,\ X_1X_2,\ X_2^2
$$

The interaction term \(X_1X_2\) allows the model to represent relationships involving both features.

**Scikit-learn's `PolynomialFeatures` generates polynomial and interaction features.** <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html>

---

## 5. Manual Polynomial Regression Calculation

Consider:

| X | Y |
|---:|---:|
| 1 | 3 |
| 2 | 6 |
| 3 | 11 |
| 4 | 18 |

We observe:

$$
Y=X^2+2
$$

Assume the degree-2 model:

$$
\hat{Y}=b_0+b_1X+b_2X^2
$$

### Step 1: Substitute the values

For X = 1:

$$
3=b_0+b_1+b_2
$$

For X = 2:

$$
6=b_0+2b_1+4b_2
$$

For X = 3:

$$
11=b_0+3b_1+9b_2
$$

For X = 4:

$$
18=b_0+4b_1+16b_2
$$

### Step 2: Identify the coefficients

From the observed pattern:

$$
b_0=2
$$

$$
b_1=0
$$

$$
b_2=1
$$

### Step 3: Write the final equation

$$
\hat{Y}=2+0X+1X^2
$$

Therefore:

$$
\boxed{\hat{Y}=X^2+2}
$$

### Step 4: Predict for X = 5

$$
\hat{Y}=5^2+2
$$

$$
\hat{Y}=25+2
$$

$$
\boxed{\hat{Y}=27}
$$

**Conclusion:** The degree-2 polynomial model perfectly represents this small example.

This is an exact mathematical example, not a claim that real-world datasets always follow a perfect polynomial.

---

## 6. Polynomial Regression Using NumPy

We can use `np.polyfit()` to estimate polynomial coefficients.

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

### Expected output

```text
Coefficients: [1. 0. 2.]
Predictions: [ 3.  6. 11. 18.]
Prediction for X=5: 27.0
```

**Understanding the output:**

`np.polyfit(X, y, 2)` estimates the coefficients in descending power order:

```text
[coefficient of X², coefficient of X, intercept]
```

So `[1, 0, 2]` represents:

$$
Y=1X^2+0X+2
$$

---

## 7. Polynomial Regression Using Scikit-learn

### Step 1: Import libraries

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
```

### Step 2: Create dataset

```python
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

y = np.array([3, 6, 11, 18, 27])
```

### Step 3: Create Polynomial Regression model

```python
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
```

### Step 4: Train the model

```python
model.fit(X, y)
```

### Step 5: Predict

```python
y_pred = model.predict(X)

print("Predictions:", y_pred)
```

### Step 6: Predict a new value

```python
new_value = np.array([[6]])

prediction = model.predict(new_value)

print("Prediction for X=6:", prediction)
```

Expected prediction:

```text
Prediction for X=6: [38.]
```

Because:

$$
Y=6^2+2=38
$$

### Step 7: Visualize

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

## 8. Choosing Polynomial Degree

| Degree | Model behavior |
|---:|---|
| 1 | Straight-line relationship |
| 2 | Can model a simple curve |
| 3 | Can model more complex curves |
| 5 | More flexible |
| 10 | Can become highly complex |

### Underfitting

**Definition:** Underfitting happens when a model is too simple to capture the important pattern in the data.

Example:

Using degree 1 for data that follows a strong quadratic relationship.

### Overfitting

**Definition:** Overfitting happens when a model learns the training data too closely, including noise, and performs poorly on unseen data.

Example:

Using a very high polynomial degree for a small dataset.

### How to choose the degree?

1. Split data into training and testing sets.
2. Try multiple polynomial degrees.
3. Fit each model using training data.
4. Evaluate using validation data or cross-validation.
5. Choose a suitable degree based on generalization performance.
6. Evaluate the selected model on the untouched test set.

**Do not choose polynomial degree using test-set performance repeatedly.**

---

## 9. Advantages and Disadvantages

### Advantages

1. Captures certain curved relationships.
2. Simple extension of Linear Regression.
3. Can model more complex patterns using polynomial features.
4. Easy to implement using Scikit-learn.
5. Useful as a baseline for nonlinear regression.

### Disadvantages

1. High degrees can overfit.
2. Large powers can create numerical problems.
3. Extrapolation outside the training range can be unreliable.
4. Polynomial features increase the number of input features.
5. Feature scaling may be useful, especially with high degrees or regularization.

---

# PART B: NAIVE BAYES THEOREM

## 10. What is Bayes' Theorem?

**Definition:** Bayes' Theorem is a mathematical formula that calculates the probability of an event based on prior knowledge and new evidence.

It is widely used as the mathematical foundation of Naive Bayes classification.

### Real-world example: Spam Email Detection

Suppose an email contains the word "free".

We want to calculate:

**What is the probability that this email is Spam, given that it contains the word "free"?**

Bayes' Theorem helps calculate this probability.

---

## 11. Bayes' Theorem Formula

$$
P(A|B)=\frac{P(B|A)\times P(A)}{P(B)}
$$

### Meaning of each term

| Term | Name | Meaning |
|---|---|---|
| \(P(A)\) | Prior Probability | Probability of A before seeing new evidence |
| \(P(B|A)\) | Likelihood | Probability of B when A is true |
| \(P(B)\) | Evidence | Overall probability of B |
| \(P(A|B)\) | Posterior Probability | Probability of A after observing B |

### Memory trick

- **Prior:** What we know before evidence.
- **Likelihood:** How likely the evidence is under a hypothesis.
- **Evidence:** Overall probability of the observed evidence.
- **Posterior:** Updated probability after evidence.

---

## 12. Manual Bayes' Theorem Calculation

Suppose we have 10 emails:

- 4 Spam emails.
- 6 Normal emails.

The word "free" appears:

- In 3 out of 4 Spam emails.
- In 1 out of 6 Normal emails.

We want to find:

$$
P(Spam|Free)
$$

### Step 1: Calculate Prior Probabilities

Probability of Spam:

$$
P(Spam)=\frac{4}{10}=0.4
$$

Probability of Normal:

$$
P(Normal)=\frac{6}{10}=0.6
$$

### Step 2: Calculate Likelihood

Probability of Free given Spam:

$$
P(Free|Spam)=\frac{3}{4}=0.75
$$

Probability of Free given Normal:

$$
P(Free|Normal)=\frac{1}{6}\approx0.1667
$$

### Step 3: Calculate Evidence

Using the law of total probability:

$$
P(Free)=P(Free|Spam)P(Spam)
$$

$$
+P(Free|Normal)P(Normal)
$$

Substitute:

$$
P(Free)=(0.75\times0.4)+(0.1667\times0.6)
$$

$$
P(Free)=0.30+0.10=0.40
$$

### Step 4: Apply Bayes' Theorem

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

<badge color="success">Final probability = 75%</badge>

**Conclusion:** Based on this small example, an email containing the word "free" has a 75% probability of being Spam.

This is an educational example. Real spam filters use many words and other features, not just one word.

---

## 13. What is Naive Bayes?

**Definition:** Naive Bayes is a family of supervised classification algorithms based on Bayes' Theorem. It makes a simplifying assumption that features are conditionally independent given the class.

In simple words:

**Naive Bayes calculates the probability of each class using the observed features and predicts the class with the highest posterior probability.**

### Why is it called Naive?

Because it makes a strong simplifying assumption:

**Features are conditionally independent of each other when the class is known.**

For example, in an email classifier:

- Word: free
- Word: offer
- Word: prize

Naive Bayes treats these word features as conditionally independent given whether the email is Spam or Normal.

In real data, words may be related. Therefore, the assumption is not always true.

---

## 14. Naive Bayes Mathematical Formula

For multiple features:

$$
P(C|X_1,X_2,\ldots,X_n)
$$

Using Bayes' Theorem and the conditional independence assumption:

$$
P(C|X_1,\ldots,X_n)
\propto
P(C)\prod_{i=1}^{n}P(X_i|C)
$$

Where:

| Symbol | Meaning |
|---|---|
| C | Class |
| \(X_i\) | Input feature |
| \(P(C)\) | Prior probability of class |
| \(P(X_i|C)\) | Likelihood of feature given class |
| \(P(C|X_1,\ldots,X_n)\) | Posterior probability |

### Classification rule

$$
\hat{C}=
\arg\max_C
P(C)\prod_{i=1}^{n}P(X_i|C)
$$

**The predicted class is the class with the highest posterior score.**

The denominator is the same for every candidate class for a fixed input, so it can be omitted when comparing class scores.

---

## 15. Types of Naive Bayes

Different Naive Bayes algorithms are suitable for different types of input features.

| Algorithm | Suitable data | Example |
|---|---|---|
| Gaussian Naive Bayes | Continuous numerical features assumed Gaussian within each class | Iris flower classification |
| Multinomial Naive Bayes | Feature counts or frequencies | Text and spam classification |
| Bernoulli Naive Bayes | Binary features | Whether a word appears or not |
| Categorical Naive Bayes | Categorical features | Weather or product categories |
| Complement Naive Bayes | Often useful for imbalanced text classification | Text categorization |

### 15.1 Gaussian Naive Bayes

Used when numerical features are modeled using a Gaussian (Normal) distribution within each class.

Example:

- Height
- Weight
- Petal length
- Petal width

### 15.2 Multinomial Naive Bayes

Used for discrete feature counts, especially word counts in text classification.

Example:

```text
Email: "free offer free prize"

free = 2
offer = 1
prize = 1
```

Multinomial Naive Bayes can work with count features and is also commonly used with TF-IDF features.

### 15.3 Bernoulli Naive Bayes

Used when features represent binary outcomes.

Example:

| Word | Present |
|---|---:|
| Free | 1 |
| Offer | 1 |
| Prize | 0 |

### 15.4 Categorical Naive Bayes

Used for categorical features.

Example:

| Weather | Value |
|---|---|
| Sunny | Category |
| Rainy | Category |
| Cloudy | Category |

**Important:** Select the Naive Bayes variant according to the feature representation and its distribution assumptions.

---

## 16. Laplace Smoothing

### What is the Zero Probability Problem?

Suppose a word never appears in Spam emails in the training dataset.

Then:

$$
P(Word|Spam)=0
$$

In Naive Bayes, probabilities are multiplied.

If one likelihood is zero, the entire product can become zero.

This is called the **Zero Probability Problem**.

### Solution: Laplace Smoothing

Laplace Smoothing adds a small count to prevent zero probabilities.

For a categorical feature:

$$
P(x_i|C)=
\frac{Count(x_i,C)+1}
{Count(C)+K}
$$

Where:

- \(Count(x_i,C)\) = Count of feature value in class C.
- \(Count(C)\) = Total observations in class C.
- K = Number of possible categories.

For Multinomial Naive Bayes:

$$
P(w|C)=
\frac{Count(w,C)+\alpha}
{TotalWords(C)+\alpha V}
$$

Where:

- \(\alpha\) = Smoothing parameter.
- V = Vocabulary size.

When \(\alpha=1\), this is called Laplace smoothing.

**Memory trick:** Add one to avoid zero probability.

---

## 17. Python Implementation: Naive Bayes From Scratch

We will calculate a simple Spam classification score using the same small dataset.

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

### Expected output

```text
P(Spam): 0.4
P(Normal): 0.6

P(Free|Spam): 0.75
P(Free|Normal): 0.16666666666666666

P(Free): 0.4

P(Spam|Free): 0.75
```

---

## 18. Gaussian Naive Bayes Using Scikit-learn

Let's classify Iris flowers using Gaussian Naive Bayes.

### Step 1: Import libraries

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

### Step 2: Load dataset

```python
iris = load_iris()

X = iris.data
y = iris.target
```

### Step 3: Split dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Create model

```python
model = GaussianNB()
```

### Step 5: Train model

```python
model.fit(X_train, y_train)
```

### Step 6: Predict

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
```

### Step 7: Evaluate

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

### Step 8: Predict class probabilities

```python
y_prob = model.predict_proba(X_test)

print("Class Probabilities:")
print(y_prob)
```

**Note:** GaussianNB does not require feature scaling in the same way that distance-based algorithms such as KNN do. It estimates class-wise means and variances for each feature.

---

## 19. Multinomial Naive Bayes for Text Classification

This is a simple example of Spam Detection using word counts.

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

### Expected interpretation

```text
Prediction: [1]
```

The model predicts Spam for this example.

**Important:** This tiny dataset is only for learning. It is not a reliable real-world spam filter.

For a real project, use a sufficiently large dataset, a train/test split, and appropriate validation.

---

## 20. Polynomial Regression vs Naive Bayes

| Feature | Polynomial Regression | Naive Bayes |
|---|---|---|
| Learning type | Supervised | Supervised |
| Main task | Regression | Classification |
| Output | Continuous numerical value | Class label / class probabilities |
| Mathematical foundation | Polynomial feature expansion and regression | Bayes' Theorem |
| Common use | Curved numerical prediction | Spam and text classification |
| Example | Predicting a curved growth trend | Predicting Spam or Normal |

**Remember:** Polynomial Regression predicts numbers. Naive Bayes predicts classes.

---

## 21. Advantages and Disadvantages of Naive Bayes

### Advantages

1. Simple and fast.
2. Works well as a baseline classifier.
3. Useful for text classification.
4. Can work with relatively small training datasets.
5. Supports different feature distributions through different variants.
6. Multinomial Naive Bayes works naturally with word-count features.

### Disadvantages

1. Assumes conditional independence of features.
2. Correlated features can affect performance.
3. Probability estimates may be poorly calibrated.
4. Gaussian Naive Bayes depends on its distribution assumption.
5. Zero probabilities can be problematic without smoothing.

**Important:** A Naive Bayes classifier can make useful predictions even when its probability estimates are not perfectly calibrated.

---

## 22. Common Mistakes

| Mistake | Correct understanding |
|---|---|
| Polynomial Regression is completely nonlinear in its coefficients | It is linear in the coefficients |
| Higher polynomial degree always improves performance | Higher degree can cause overfitting |
| Polynomial Regression is only for one feature | It can generate interaction features for multiple inputs |
| Naive Bayes is a Regression algorithm | It is a Classification algorithm |
| Prior and Posterior are the same | Posterior is updated using evidence |
| Naive Bayes assumes features are always independent | It assumes conditional independence given the class |
| Zero probability is harmless | It can make a likelihood product zero |
| Laplace smoothing changes the observed dataset | It adjusts probability estimation |
| GaussianNB and MultinomialNB are interchangeable | They use different feature assumptions |

---

## 23. Interview Questions

### Beginner

1. What is Polynomial Regression?
2. Why do we use Polynomial Regression?
3. What is polynomial degree?
4. What is Bayes' Theorem?
5. What is Naive Bayes?
6. Why is it called Naive Bayes?

### Intermediate

7. Why is Polynomial Regression still considered linear in its coefficients?
8. What is the difference between degree 2 and degree 3?
9. Explain Prior, Likelihood, Evidence, and Posterior.
10. What is conditional independence?
11. What is Laplace Smoothing?
12. Explain GaussianNB and MultinomialNB.

### Scenario-based

13. Your Linear Regression model performs poorly on curved data. Which approach can you try?
14. Your Naive Bayes model gives zero probability for an unseen word. How can you handle it?
15. You are building a spam classifier using word counts. Which Naive Bayes variant is suitable?

---

## 24. Practice Questions

### Conceptual

1. Define Polynomial Regression.
2. Why do we generate polynomial features?
3. Explain Bayes' Theorem.
4. Why is the independence assumption called naive?

### Manual Calculations

5. Given \(Y=2+3X+X^2\), calculate Y when X = 2.
6. Given \(P(A)=0.4\), \(P(B|A)=0.5\), and \(P(B)=0.2\), calculate \(P(A|B)\).
7. Explain Laplace Smoothing with a small example.

### Python Coding

8. Implement degree-2 Polynomial Regression using NumPy.
9. Implement Polynomial Regression using Scikit-learn.
10. Implement Bayes' Theorem using Python.
11. Train GaussianNB using the Iris dataset.
12. Train MultinomialNB using word-count features.

### Mini Project 1: Polynomial Regression

**Project: Predicting a Curved Growth Pattern**

Tasks:

1. Create a numerical dataset with a curved pattern.
2. Visualize the data.
3. Train Linear Regression.
4. Train degree-2 Polynomial Regression.
5. Train degree-3 Polynomial Regression.
6. Compare model errors.
7. Explain overfitting and underfitting.

### Mini Project 2: Spam Email Classification

Tasks:

1. Prepare sample email text.
2. Convert text into word counts.
3. Train Multinomial Naive Bayes.
4. Predict Spam or Normal.
5. Display class probabilities.
6. Evaluate using a confusion matrix and classification report.
7. Explain the role of Laplace Smoothing.

---

## 25. Quick Revision Cheat Sheet

### Polynomial Regression

| Concept | Remember |
|---|---|
| Polynomial Regression | Models curved relationships |
| Degree 1 | Linear |
| Degree 2 | Quadratic |
| Degree 3 | Cubic |
| Polynomial Features | X, X², X³, etc. |
| Underfitting | Model too simple |
| Overfitting | Model learns noise |
| `PolynomialFeatures()` | Creates polynomial features |
| `np.polyfit()` | Estimates polynomial coefficients |

Main formula:

$$
Y=b_0+b_1X+b_2X^2+\cdots+b_nX^n
$$

### Naive Bayes

| Concept | Remember |
|---|---|
| Bayes' Theorem | Updates probability using evidence |
| Prior | Initial probability |
| Likelihood | Probability of evidence under a class |
| Evidence | Overall probability of evidence |
| Posterior | Updated probability |
| Naive Bayes | Bayes' Theorem + conditional independence assumption |
| GaussianNB | Continuous Gaussian-like features |
| MultinomialNB | Count and frequency features |
| BernoulliNB | Binary features |
| CategoricalNB | Categorical features |
| Laplace Smoothing | Avoids zero probabilities |

Main formula:

$$
P(A|B)=\frac{P(B|A)P(A)}{P(B)}
$$

Naive Bayes formula:

$$
P(C|X_1,\ldots,X_n)
\propto P(C)\prod_{i=1}^{n}P(X_i|C)
$$

### 🧠 Memory Tricks

- **Polynomial = Curved relationship.**
- **Degree = Highest power.**
- **Degree 2 = X².**
- **Degree 3 = X³.**
- **Underfitting = Too simple.**
- **Overfitting = Memorizing noise.**
- **Prior = Before evidence.**
- **Likelihood = Evidence under a class.**
- **Posterior = After evidence.**
- **Naive = Conditional independence assumption.**
- **Laplace = Add smoothing to avoid zero.**
- **MultinomialNB = Word counts.**
- **GaussianNB = Continuous numerical features.**

### Five Important Takeaways

1. **Polynomial Regression is useful when the relationship between input and output is curved.**
2. **Polynomial Regression is still linear in its coefficients.**
3. **A higher polynomial degree can increase overfitting.**
4. **Naive Bayes uses Bayes' Theorem with a conditional independence assumption.**
5. **Laplace Smoothing helps prevent zero probabilities.**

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

Before moving to Chapter 11, make sure you can:

- [ ] Explain Polynomial Regression.
- [ ] Explain polynomial degree.
- [ ] Differentiate Linear and Polynomial Regression.
- [ ] Calculate polynomial predictions manually.
- [ ] Implement Polynomial Regression using NumPy.
- [ ] Implement Polynomial Regression using Scikit-learn.
- [ ] Explain overfitting and underfitting.
- [ ] Explain Bayes' Theorem.
- [ ] Identify Prior, Likelihood, Evidence, and Posterior.
- [ ] Calculate a simple posterior probability.
- [ ] Explain Naive Bayes conditional independence.
- [ ] Explain GaussianNB and MultinomialNB.
- [ ] Explain Laplace Smoothing.
- [ ] Implement Naive Bayes using Scikit-learn.

### 🎯 Three Questions to Test Your Understanding

1. Given \(Y=2+3X+X^2\), what is Y when X = 3?
2. What is the difference between Prior Probability and Posterior Probability?
3. Which Naive Bayes algorithm is commonly used for word-count-based text classification?

**Next Chapter: Chapter 11 – Logistic Regression and Polynomial Regression Practical Implementation.**

