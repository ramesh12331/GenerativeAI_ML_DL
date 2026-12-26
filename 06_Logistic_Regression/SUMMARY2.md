# 📘 Chapter 06 – Logistic Regression

<p align="center">
  <img src="https://img.shields.io/badge/Machine_Learning-Chapter_06-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Level-Beginner-success?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Revision-Easy_Memory-orange?style=for-the-badge" />
</p>

> 🎯 **Learning Goal:** Understand Logistic Regression using simple definitions, real-life examples, formulas, step-by-step calculations, memory tricks and Python methods.

---

# 🧭 Table of Contents

| Icon | Topic |
|---|---|
| 🧠 | [1. Basic Concepts](#1--basic-concepts) |
| ⚖️ | [2. Linear vs Logistic Regression](#2--linear-vs-logistic-regression) |
| 🔄 | [3. Working Process](#3--working-process) |
| 📐 | [4. Linear Score Equation](#4--linear-score-equation) |
| 📈 | [5. Sigmoid Function](#5--sigmoid-function) |
| 🚦 | [6. Decision Threshold](#6--decision-threshold) |
| 🔢 | [7. Odds and Log-Odds](#7--odds-and-log-odds) |
| 📉 | [8. Cost Function – Log Loss](#8--cost-function--log-loss) |
| 📊 | [9. Evaluation Metrics](#9--evaluation-metrics) |
| 🐍 | [10. Python Methods](#10--python-methods) |
| ⚡ | [11. Advantages and Disadvantages](#11--advantages-and-disadvantages) |
| 🎤 | [12. Interview Questions](#12--interview-questions) |
| ⭐ | [13. Final Revision](#13--final-revision) |
| 📝 | [14. Test Your Memory](#14--test-your-memory) |

---

# 1. 🧠 Basic Concepts

## What is Machine Learning?

**Definition:** Machine Learning is a technology that allows computers to learn patterns from data and make predictions without being explicitly programmed for every situation.

**Example:** A computer learns to identify cats by studying many cat images.

## Important Basic Terms

| Concept | Easy Definition | Real-Life Example | 🧠 Memory Trick |
|---|---|---|---|
| Machine Learning | Computer learns from data | Recognizing cats | Learn from examples |
| Supervised Learning | Learning using labelled data | Student with answer key | Teacher gives answers |
| Classification | Predicting categories | Pass or Fail | Category |
| Regression | Predicting numerical values | House price | Number |
| Logistic Regression | Predicting class probabilities | Student passing or failing | Which class? |
| Feature (X) | Input given to the model | Study hours | X = Input |
| Target (Y) | Output to be predicted | Pass or Fail | Y = Answer |
| Probability | Chance of an event happening | 80% chance of passing | Chance |
| Binary Classification | Classification with two classes | Yes or No | Binary = Two |

### 💡 Important Difference

| Classification | Regression |
|---|---|
| Predicts categories | Predicts numbers |
| Pass or Fail | Salary prediction |
| Yes or No | House price |
| Class 0 or Class 1 | Numerical output |

**🧠 Memory Trick:**

- Classification = Category.
- Regression = Number.

---

# 2. ⚖️ Linear vs Logistic Regression

Both are supervised machine learning algorithms, but they are used for different prediction tasks.

| Point | Linear Regression | Logistic Regression | 💡 Memory Trick |
|---|---|---|---|
| Purpose | Predicts numbers | Predicts classes | Number vs Category |
| Output | Numerical value | Probability | Amount vs Chance |
| Example | Salary prediction | Employee leaves or stays | Salary vs Decision |
| Output Range | Any real number | Between 0 and 1 | Unlimited vs Limited |
| Task | Regression | Classification | Quantity vs Category |

### ⭐ Real-Life Examples

**Linear Regression:**

Question: How much salary will an employee earn?

Answer: ₹40,000.

**Logistic Regression:**

Question: Will an employee leave the company?

Answer: Yes or No.

### 🧠 Memory Trick

| Algorithm | Ask This Question |
|---|---|
| Linear Regression | How much? |
| Logistic Regression | Which class? |

**Remember:**

Linear Regression = Numerical Prediction.

Logistic Regression = Classification Prediction.

---

# 3. 🔄 Working Process of Logistic Regression

Logistic Regression follows a sequence of steps to make predictions.

## Step-by-Step Working Process

| Step | What Happens? | Example | 🧠 Remember |
|---|---|---|---|
| 1️⃣ | Input Features | 7 study hours | Give input |
| 2️⃣ | Linear Score | Calculate z | Calculate score |
| 3️⃣ | Sigmoid | Convert score | Score to chance |
| 4️⃣ | Probability | 0.88 = 88% | Find chance |
| 5️⃣ | Threshold | Compare with 0.5 | Make decision |
| 6️⃣ | Final Class | Pass = 1 | Give answer |

## 🔥 Example: Student Pass Prediction

Suppose we want to predict whether a student will pass an exam.

Input:

```text
Study Hours = 7
```

The model performs these operations:

```text
INPUT
  ↓
LINEAR SCORE
  ↓
SIGMOID FUNCTION
  ↓
PROBABILITY
  ↓
DECISION THRESHOLD
  ↓
FINAL CLASS
```

Suppose the final probability is 88%.

Since 88% is greater than 50%, the model predicts:

```text
Predicted Class = 1 (Pass)
```

### 💡 Ultimate Working Trick

**INPUT → SCORE → SIGMOID → PROBABILITY → THRESHOLD → OUTPUT**

---

# 4. 📐 Linear Score Equation

Before applying the Sigmoid function, Logistic Regression calculates a linear score.

This score is represented by `z`.

## ⭐ Formula

```text
z = b0 + b1X1 + b2X2 + ... + bnXn
```

## Understand Every Symbol

| Symbol | Meaning | Beginner Explanation | 💡 Memory Trick |
|---|---|---|---|
| z | Linear Score | Calculated score | z = Score |
| b0 | Intercept | Starting value | Base |
| b1, b2 | Coefficients | Feature weights | Importance |
| X1, X2 | Features | Input values | X = Input |
| n | Number of features | Total input variables | Count |

## Example

Suppose:

```text
b0 = 2
b1 = 3
X1 = 4
```

Formula:

```text
z = b0 + b1X1
```

Substitute the values:

```text
z = 2 + (3 × 4)

z = 2 + 12

z = 14
```

**Final Linear Score = 14**

⚠️ **Important:** The linear score is NOT the probability.

The Sigmoid function converts this score into a probability.

### 🧠 Memory Trick

- `X` = Input.
- `b` = Weight.
- `b0` = Starting value.
- `z` = Final score.

---

# 5. 📈 Sigmoid Function

## What is the Sigmoid Function?

**Definition:** The Sigmoid function converts a real-valued linear score into a probability between 0 and 1.

In simple words:

It converts the model's score into a probability.

## ⭐ Sigmoid Formula

```text
             1
σ(z) = -------------
        1 + e^(-z)
```

Where:

| Symbol | Meaning | 💡 Memory Trick |
|---|---|---|
| σ | Sigmoid function | Probability converter |
| z | Linear score | Input score |
| e | Euler's number (approximately 2.71828) | Mathematical constant |
| Output | Probability | Between 0 and 1 |

## Sigmoid Output Values

| Input (z) | Output | Probability | Memory |
|---:|---:|---:|---|
| -3 | 0.047 | 4.7% | Very Low |
| -2 | 0.119 | 11.9% | Low |
| -1 | 0.269 | 26.9% | Below Half |
| 0 | 0.500 | 50% | Equal Chance |
| 1 | 0.731 | 73.1% | Above Half |
| 2 | 0.881 | 88.1% | High |
| 3 | 0.953 | 95.3% | Very High |

## 🧠 Sigmoid Memory Trick

| Input Score | Probability |
|---|---|
| Negative | Near 0 |
| Zero | Exactly 0.5 |
| Positive | Near 1 |

**Remember:**

- Negative score → Low probability.
- Zero score → 50% probability.
- Positive score → High probability.

## ⭐ Complete Sigmoid Numerical Example

### Step 1: Given Value

Suppose the model calculates:

```text
z = 2
```

### Step 2: Apply the Sigmoid Formula

```text
             1
σ(z) = -------------
        1 + e^(-z)
```

Substitute `z = 2`:

```text
             1
σ(2) = -------------
        1 + e^(-2)
```

### Step 3: Calculate the Value

We know:

```text
e^(-2) ≈ 0.1353
```

Substitute:

```text
σ(2) = 1 / (1 + 0.1353)

σ(2) = 1 / 1.1353

σ(2) ≈ 0.881
```

### Step 4: Convert into Percentage

```text
Probability = 0.881 × 100

Probability = 88.1%
```

### Step 5: Apply Decision Threshold

Default threshold = **0.5 (50%)**

| Concept | Value |
|---|---:|
| Linear Score (z) | 2 |
| Sigmoid Output | 0.881 |
| Probability | 88.1% |
| Decision Threshold | 0.5 (50%) |
| Comparison | 0.881 ≥ 0.5 |
| Final Predicted Class | **1 (Positive)** |

### 🎯 Final Prediction

```text
88.1% >= 50%

Predicted Class = 1
```

### 🧠 Understand in Simple Words

1. Linear Score: The model calculates a score of 2.
2. Sigmoid: Converts the score into probability.
3. Probability: The model calculates 88.1%.
4. Threshold: Checks whether probability reaches 50%.
5. Prediction: Since 88.1% is greater than 50%, the output is Class 1.

### 💡 Easy Memory Trick

| Concept | Remember |
|---|---|
| Sigmoid | Score → Probability |
| Probability | Chance of an event |
| Threshold | Decision cutoff |
| Class 0 | Negative (No) |
| Class 1 | Positive (Yes) |

---

# 6. 🚦 Decision Threshold

## What is a Decision Threshold?

**Definition:** A threshold is a cutoff value used to decide the final class from a predicted probability.

In simple words:

The threshold helps the model decide whether the prediction should be Class 0 or Class 1.

**Default Threshold = 0.5 (50%)**

## Decision Table

| Probability | Comparison | Output | Meaning |
|---:|---|---|---|
| 0.20 | Below 0.5 | Class 0 | No |
| 0.40 | Below 0.5 | Class 0 | No |
| 0.50 | Equal to 0.5 | Class 1 | Yes |
| 0.70 | Above 0.5 | Class 1 | Yes |
| 0.90 | Above 0.5 | Class 1 | Yes |

## Important Terms

| Term | Beginner Meaning | 🧠 Memory Trick |
|---|---|---|
| Threshold | Decision cutoff | Decision line |
| Class 0 | Negative | No |
| Class 1 | Positive | Yes |
| Default Threshold | 0.5 | Halfway point |

## ⭐ Important Decision Rule

```text
Probability >= 0.5  →  Class 1

Probability < 0.5   →  Class 0
```

**Example:**

```text
Probability = 0.80
Threshold = 0.50

0.80 >= 0.50

Predicted Class = 1
```

The threshold can be changed depending on the problem.

### 🧠 Memory Trick

- Greater than or equal to 0.5 → Class 1.
- Less than 0.5 → Class 0.

**Threshold = Decision Point.**

---

# 7. 🔢 Odds and Log-Odds

## What is Probability?

Probability means the chance of an event happening.

Example:

```text
Probability = 0.8

Percentage = 80%
```

## What are Odds?

**Definition:** Odds compare the probability of an event happening with the probability of it not happening.

### ⭐ Odds Formula

```text
Odds = p / (1 - p)
```

Where:

- `p` = Probability of the event happening.
- `1 - p` = Probability of the event not happening.

## What are Log-Odds?

**Definition:** Log-Odds are the logarithm of the odds.

### ⭐ Log-Odds Formula

```text
Log-Odds = ln(p / (1 - p))
```

## Understand the Difference

| Concept | Formula | Simple Meaning | Memory Trick |
|---|---|---|---|
| Probability | p | Chance of happening | Chance |
| Odds | p / (1-p) | Happening vs Not Happening | Yes vs No |
| Log-Odds | ln(p / (1-p)) | Logarithm of odds | Log of comparison |

## ⭐ Numerical Example

Given:

```text
p = 0.8
```

### Step 1: Calculate Probability

```text
Probability = 0.8 = 80%
```

### Step 2: Calculate Odds

Formula:

```text
Odds = p / (1 - p)
```

Substitute:

```text
Odds = 0.8 / (1 - 0.8)

Odds = 0.8 / 0.2

Odds = 4
```

### Final Result

| Value | Meaning |
|---|---|
| Probability | 80% |
| Odds | 4:1 |
| Interpretation | Event is four times as likely as non-event |

### 🧠 Memory Trick

- Probability = Chance.
- Odds = Comparison.
- Log-Odds = Log of comparison.

⭐ **Important:** Logistic Regression models Log-Odds as a linear function of input features.

---

# 8. 📉 Cost Function – Log Loss

## What is a Cost Function?

**Definition:** A cost function measures how much error a model makes during prediction.

Simple meaning:

It tells us how wrong the model's predictions are.

## What is Log Loss?

**Definition:** Log Loss measures the error in predicted probabilities.

It is also called **Logarithmic Loss** or **Cross-Entropy Loss** in binary classification.

## Important Concepts

| Concept | Easy Explanation | 🧠 Memory Trick |
|---|---|---|
| Cost Function | Measures prediction error | Error calculator |
| Log Loss | Measures probability prediction error | Probability mistake |
| Low Log Loss | Better probability predictions | Small error |
| High Log Loss | Poor probability predictions | Large error |
| Model Training | Tries to minimize loss | Reduce mistakes |

## ⭐ Log Loss Formula

```text
             n
J = -(1/n) × Σ [ yi × log(pi)
            i=1
             + (1-yi) × log(1-pi) ]
```

Where:

| Symbol | Meaning |
|---|---|
| J | Cost or Log Loss |
| n | Number of observations |
| yi | Actual value |
| pi | Predicted probability |
| log | Logarithm |
| Σ | Summation |

### 💡 Easy Understanding

| Prediction | Log Loss |
|---|---|
| Correct and confident prediction | Small loss |
| Wrong and confident prediction | Large loss |
| Better probability prediction | Lower loss |
| Poor probability prediction | Higher loss |

### 🧠 Memory Trick

**Log Loss = Prediction Error.**

Model Training = Minimize Log Loss.

---

# 9. 📊 Evaluation Metrics

Evaluation metrics help us understand how well a classification model performs.

## Important Evaluation Metrics

| Metric | Beginner Definition | Real-Life Question | 🧠 Memory Trick |
|---|---|---|---|
| Accuracy | Overall correct predictions | How many predictions are correct? | Overall |
| Precision | Correct predicted positives | Out of predicted fraud cases, how many are fraud? | Predicted YES |
| Recall | Actual positives correctly identified | Out of all fraud cases, how many did we catch? | Actual YES |
| F1 Score | Balance between Precision and Recall | Are both metrics good? | Balance |

## Confusion Matrix

**Definition:** A Confusion Matrix is a table used to compare actual values with predicted values.

It helps us identify correct predictions and incorrect predictions.

### Confusion Matrix Table

| Actual / Predicted | Predicted YES | Predicted NO |
|---|---|---|
| Actual YES | 🟢 TP – Correct YES | 🔴 FN – Missed YES |
| Actual NO | 🔴 FP – False Alarm | 🟢 TN – Correct NO |

## Understand TP, TN, FP and FN

| Term | Full Form | Easy Meaning | 🧠 Memory Trick |
|---|---|---|---|
| TP | True Positive | Actual YES, Predicted YES | Correct YES |
| TN | True Negative | Actual NO, Predicted NO | Correct NO |
| FP | False Positive | Actual NO, Predicted YES | False Alarm |
| FN | False Negative | Actual YES, Predicted NO | Missed Case |

### ⭐ Easy Memory Trick

| Term | Remember |
|---|---|
| TP | Correct YES |
| TN | Correct NO |
| FP | Wrong YES |
| FN | Missed YES |

## Evaluation Metrics Formulas

### 1️⃣ Accuracy

**Definition:** Measures the percentage of total predictions that are correct.

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

**Memory Trick:**

Correct Predictions / Total Predictions.

### 2️⃣ Precision

**Definition:** Out of all predicted positive cases, how many are actually positive?

```text
Precision = TP / (TP + FP)
```

**Memory Trick:**

Correct YES / Predicted YES.

### 3️⃣ Recall

**Definition:** Out of all actual positive cases, how many did the model correctly identify?

```text
Recall = TP / (TP + FN)
```

**Memory Trick:**

Found YES / Actual YES.

### 4️⃣ F1 Score

**Definition:** F1 Score is the harmonic mean of Precision and Recall.

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**Memory Trick:**

F1 = Balance between Precision and Recall.

## 🎯 Real-Life Examples

| Situation | Important Metric | Why? |
|---|---|---|
| 📧 Spam Detection | Precision can be important | Avoid marking genuine emails as spam |
| 💳 Fraud Detection | Recall can be important | Identify as many fraudulent transactions as possible |
| ⚠️ Imbalanced Data | Accuracy alone is not enough | Other metrics may reveal missed cases |

### 🧠 Ultimate Metrics Memory Trick

- Accuracy = Overall Correctness.
- Precision = Predicted YES.
- Recall = Actual YES.
- F1 Score = Balance.

---

# 10. 🐍 Python Methods

Logistic Regression is available in Python through the Scikit-learn library.

## Important Python Methods

| Method | What It Does | Easy Memory |
|---|---|---|
| `LogisticRegression()` | Creates the Logistic Regression model | Create |
| `fit()` | Learns from training data | Learn |
| `predict()` | Predicts class labels | Answer |
| `predict_proba()` | Predicts class probabilities | Chance |
| `coef_` | Returns model coefficients | Weights |
| `intercept_` | Returns model intercept | Base |
| `accuracy_score()` | Calculates accuracy | Correctness |
| `confusion_matrix()` | Displays TP, TN, FP and FN | Mistakes Table |
| `classification_report()` | Displays evaluation metrics | Performance |
| `log_loss()` | Calculates Log Loss | Error |

## ⭐ Most Important Difference

| `predict()` | `predict_proba()` |
|---|---|
| Returns class label | Returns probability |
| Example: `1` | Example: `[0.12, 0.88]` |
| Gives final decision | Gives probability estimate |

### Example

```python
model.predict(X_test)
```

Possible output:

```text
[0, 1, 1, 0]
```

This returns predicted classes.

```python
model.predict_proba(X_test)
```

Possible output:

```text
[
    [0.90, 0.10],
    [0.12, 0.88],
    [0.20, 0.80],
    [0.75, 0.25]
]
```

This returns probabilities for Class 0 and Class 1.

### 🧠 Memory Trick

| Method | Remember |
|---|---|
| `fit()` | Learn |
| `predict()` | Class |
| `predict_proba()` | Probability |
| `coef_` | Weights |
| `intercept_` | Base |

---

# 11. ⚡ Advantages and Disadvantages

## Advantages

| Advantage | Beginner Explanation |
|---|---|
| ✅ Simple | Easy to understand |
| ✅ Fast | Quick training |
| ✅ Interpretable | Coefficients can be understood |
| ✅ Probability Output | Gives probability estimates |
| ✅ Regularization | Can help control overfitting |

## Disadvantages

| Disadvantage | Beginner Explanation |
|---|---|
| ⚠️ Linear Assumption | Assumes a linear relationship between features and log-odds |
| ⚠️ Nonlinear Problems | Can struggle with complex patterns |
| ⚠️ Multicollinearity | Highly related features can cause problems |
| ⚠️ Outliers | Can be affected by extreme values |
| ⚠️ Feature Engineering | May need better input features |

### 🧠 Memory Trick

**Advantages:** Simple, Fast, Interpretable, Probability.

**Disadvantages:** Linear Assumption, Nonlinear Data, Multicollinearity, Outliers.

---

# 12. 🎤 Interview Questions

| No. | Interview Question | Beginner Answer | 🧠 Memory Trick |
|---:|---|---|---|
| 1 | What is Logistic Regression? | A supervised classification algorithm | Classification |
| 2 | Why do we use Logistic Regression? | To predict class probabilities | Probability |
| 3 | What is Sigmoid? | Converts a score into probability | Score → Chance |
| 4 | What is Binary Classification? | Classification with two classes | 0 and 1 |
| 5 | What is a Threshold? | Cutoff value for class decisions | Decision Point |
| 6 | What are Odds? | Probability compared to non-occurrence | Yes vs No |
| 7 | What are Log-Odds? | Logarithm of odds | Log Comparison |
| 8 | What is Log Loss? | Measures probability prediction error | Mistake |
| 9 | What is Precision? | Correct predicted positive cases | Predicted YES |
| 10 | What is Recall? | Actual positive cases correctly identified | Actual YES |
| 11 | What is F1 Score? | Harmonic mean of Precision and Recall | Balance |
| 12 | What does `predict()` return? | Predicted class labels | Class |
| 13 | What does `predict_proba()` return? | Predicted probabilities | Chance |
| 14 | What is the default threshold? | 0.5 | Halfway Point |
| 15 | What is a Confusion Matrix? | Table comparing actual and predicted classes | Mistakes Table |

---

# 13. ⭐ Final Revision

## Complete Chapter Summary

| No. | Topic | Remember This |
|---:|---|---|
| 1 | Logistic Regression | Classification |
| 2 | Supervised Learning | Labelled Data |
| 3 | Binary Classification | Two Classes |
| 4 | Feature | Input |
| 5 | Target | Output |
| 6 | Linear Score | z |
| 7 | Sigmoid | Score to Probability |
| 8 | Probability | Between 0 and 1 |
| 9 | Negative z | Probability approaches 0 |
| 10 | Zero z | Probability = 0.5 |
| 11 | Positive z | Probability approaches 1 |
| 12 | Threshold | Cutoff Value |
| 13 | Odds | p / (1-p) |
| 14 | Log-Odds | Log of Odds |
| 15 | Log Loss | Probability Error |
| 16 | Accuracy | Overall Correctness |
| 17 | Precision | Predicted YES Correctness |
| 18 | Recall | Actual YES Identification |
| 19 | F1 Score | Precision and Recall Balance |
| 20 | `predict()` | Class |
| 21 | `predict_proba()` | Probability |
| 22 | Confusion Matrix | TP, TN, FP, FN |

## ⭐ Formula Revision Table

| Concept | Formula |
|---|---|
| Linear Score | `z = b0 + b1X1 + ... + bnXn` |
| Sigmoid | `σ(z) = 1 / (1 + e^(-z))` |
| Odds | `p / (1-p)` |
| Log-Odds | `ln(p / (1-p))` |
| Accuracy | `(TP + TN) / Total` |
| Precision | `TP / (TP + FP)` |
| Recall | `TP / (TP + FN)` |
| F1 Score | `2 × (P × R) / (P + R)` |

## 🔥 Important Differences to Remember

| Comparison | Difference |
|---|---|
| Classification vs Regression | Category vs Number |
| Linear vs Logistic Regression | Numerical prediction vs Classification |
| Score vs Probability | Raw score vs Chance |
| Probability vs Odds | Chance vs Comparison |
| Precision vs Recall | Predicted YES vs Actual YES |
| `predict()` vs `predict_proba()` | Class vs Probability |
| TP vs TN | Correct YES vs Correct NO |
| FP vs FN | False Alarm vs Missed Case |

---

# 14. 📝 Test Your Memory

**Try answering these questions yourself before checking the answers below.**

### ❓ Q1. What does Logistic Regression mainly predict?

✅ **Answer:** Class probabilities.

### ❓ Q2. What does the Sigmoid function do?

✅ **Answer:** Converts a real-valued score into a probability between 0 and 1.

### ❓ Q3. What is the common default threshold?

✅ **Answer:** 0.5 (50%).

### ❓ Q4. If the probability is 0.80, what is the predicted class using a 0.5 threshold?

✅ **Answer:** Class 1.

### ❓ Q5. If the probability is 0.20, what is the predicted class?

✅ **Answer:** Class 0.

### ❓ Q6. Which metric identifies actual positive cases?

✅ **Answer:** Recall.

### ❓ Q7. Which metric checks correct predicted positive cases?

✅ **Answer:** Precision.

### ❓ Q8. What does `predict_proba()` return?

✅ **Answer:** Probability estimates for each class.

### ❓ Q9. What is Log Loss?

✅ **Answer:** A measure of probability prediction error.

### ❓ Q10. What does a Confusion Matrix show?

✅ **Answer:** TP, TN, FP and FN.

## ✅ My Learning Checklist

Track your learning by ticking each topic:

- [ ] 🧠 Understand Basic Concepts.
- [ ] ⚖️ Differentiate Linear and Logistic Regression.
- [ ] 🔄 Remember the Working Process.
- [ ] 📐 Understand the Linear Score Formula.
- [ ] 📈 Understand the Sigmoid Function.
- [ ] 🧮 Calculate Sigmoid manually.
- [ ] 🚦 Understand Decision Threshold.
- [ ] 🔢 Understand Odds and Log-Odds.
- [ ] 📉 Understand Log Loss.
- [ ] 📊 Remember Evaluation Metrics.
- [ ] 🐍 Practice Python Methods.
- [ ] 🎤 Prepare Interview Questions.

---

# 🏆 ULTIMATE MEMORY TRICK

## INPUT → SCORE → SIGMOID → PROBABILITY → THRESHOLD → CLASS

| Icon | Word | Remember |
|---|---|---|
| 📥 | Input | Features |
| 📐 | Score | Linear Equation |
| 📈 | Sigmoid | Probability Converter |
| 🎯 | Probability | Chance |
| 🚦 | Threshold | Decision Point |
| 🏁 | Class | Final Answer |

## 💡 One-Line Definition

**Logistic Regression is a supervised classification algorithm that uses a Sigmoid function to convert a linear score into a probability and predict a class.**

---

# 📚 NEXT CHAPTER

**Chapter 07 – Evaluation Metrics**

---

<p align="center">
  ⭐ <b>UNDERSTAND → PRACTICE → REVISE → REMEMBER</b> ⭐
</p>