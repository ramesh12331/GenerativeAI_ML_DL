

# 🌳 Chapter 14: Decision Tree – Mathematical Calculations and Implementation

## 🎯 1. Learning Objectives

By the end of this chapter, you will understand:

- How to calculate Gini Impurity manually.
- How to calculate Weighted Gini.
- How to calculate Entropy manually.
- How to calculate Information Gain.
- How to compare different feature splits.
- How to select the best split.
- How to calculate regression split error.
- How to implement a Decision Tree using Scikit-learn.
- How to visualize and evaluate a trained tree.

---

## 🧠 2. Quick Revision: Decision Tree

A Decision Tree is a supervised Machine Learning algorithm that makes predictions using a sequence of feature-based conditions.

It supports:

| Type | Prediction |
|---|---|
| Classification Tree | Categories |
| Regression Tree | Numerical values |

Important components:

- Root Node – Starting point.
- Decision Node – Checks a condition.
- Branch – Connects nodes.
- Leaf Node – Final prediction.
- Split – Divides data into groups.

---

## 📊 3. Understanding a Dataset

Consider the following student dataset.

We want to predict whether a student will Pass or Fail based on study hours.

| Student | Study Hours | Result |
|---|---:|---|
| A | 1 | Fail |
| B | 2 | Fail |
| C | 3 | Pass |
| D | 4 | Pass |
| E | 5 | Pass |
| F | 6 | Pass |
| G | 7 | Pass |
| H | 8 | Pass |

Total samples = 8.

- Pass = 6
- Fail = 2

Our objective is to find the best split.

---

## 📐 4. Gini Impurity – Formula and Calculation

### Definition

Gini Impurity measures how mixed the classes are inside a node.

A pure node contains samples from only one class.

### Formula

$$
Gini = 1 - \sum_{i=1}^{n} p_i^2
$$

For binary classification:

$$
Gini = 1 - (p_{Pass}^2 + p_{Fail}^2)
$$

Where:

- \(p_{Pass}\) = Proportion of Pass samples.
- \(p_{Fail}\) = Proportion of Fail samples.

### Step 1: Calculate Class Probabilities

Total samples = 8.

$$
p_{Pass} = \frac{6}{8} = 0.75
$$

$$
p_{Fail} = \frac{2}{8} = 0.25
$$

### Step 2: Apply Gini Formula

$$
Gini = 1 - (0.75^2 + 0.25^2)
$$

$$
Gini = 1 - (0.5625 + 0.0625)
$$

$$
Gini = 1 - 0.625
$$

<badge color="success">Gini = 0.375</badge>

### Interpretation

- Gini = 0: Completely pure node.
- Higher Gini: More class mixing.
- Binary classification maximum: 0.5.

---

## ⚖️ 5. Weighted Gini Impurity

When a parent node is divided into child nodes, we calculate the weighted average of their Gini values.

### Formula

$$
Weighted\ Gini =
\sum_{j=1}^{k}
\frac{N_j}{N}Gini(Child_j)
$$

Where:

- \(N\) = Total samples in the parent.
- \(N_j\) = Samples in child node \(j\).
- \(k\) = Number of child nodes.

### Example: Split at Study Hours ≤ 2

The split creates two groups.

**Left Child:**

| Study Hours | Result |
|---:|---|
| 1 | Fail |
| 2 | Fail |

- Pass = 0
- Fail = 2

$$
Gini_{Left} = 1 - (0^2 + 1^2) = 0
$$

**Right Child:**

| Study Hours | Result |
|---:|---|
| 3 | Pass |
| 4 | Pass |
| 5 | Pass |
| 6 | Pass |
| 7 | Pass |
| 8 | Pass |

- Pass = 6
- Fail = 0

$$
Gini_{Right} = 1 - (1^2 + 0^2) = 0
$$

### Calculate Weighted Gini

$$
Weighted\ Gini =
\frac{2}{8}(0) + \frac{6}{8}(0)
$$

$$
Weighted\ Gini = 0
$$

<badge color="success">Perfectly pure split</badge>

This split separates all Pass and Fail samples correctly in this training dataset.

---

## 📉 6. Gini Gain

Gini Gain measures how much impurity decreases after a split.

### Formula

$$
Gini\ Gain =
Gini(Parent) - Weighted\ Gini(Children)
$$

Using our example:

$$
Gini\ Gain = 0.375 - 0
$$

$$
Gini\ Gain = 0.375
$$

**Interpretation:** A higher Gini Gain means a greater reduction in impurity.

Note: Scikit-learn's `criterion="gini"` uses Gini-based impurity reduction to evaluate splits. Gini Gain is a useful way to understand that reduction.

---

## 🎲 7. Entropy – Formula and Calculation

### Definition

Entropy measures uncertainty or impurity in a classification node.

### Formula

$$
Entropy = -\sum_{i=1}^{n} p_i\log_2(p_i)
$$

For binary classification:

$$
Entropy =
-[p_{Pass}\log_2(p_{Pass}) +
p_{Fail}\log_2(p_{Fail})]
$$

### Step 1: Use the Same Dataset

- Pass = 6
- Fail = 2
- Total = 8

$$
p_{Pass} = 0.75
$$

$$
p_{Fail} = 0.25
$$

### Step 2: Apply the Formula

$$
Entropy =
-[0.75\log_2(0.75) +
0.25\log_2(0.25)]
$$

Using:

$$
\log_2(0.75) \approx -0.4150
$$

$$
\log_2(0.25) = -2
$$

Therefore:

$$
Entropy =
-[0.75(-0.4150) + 0.25(-2)]
$$

$$
Entropy \approx 0.8113
$$

<badge color="success">Entropy ≈ 0.8113</badge>

### Interpretation

- Entropy = 0: Pure node.
- Higher entropy: More uncertainty.
- Maximum binary entropy = 1.

---

## 📊 8. Weighted Entropy

Weighted Entropy is the average entropy of child nodes, weighted by their sample counts.

### Formula

$$
Weighted\ Entropy =
\sum_{j=1}^{k}
\frac{N_j}{N}Entropy(Child_j)
$$

In our split at Study Hours ≤ 2:

- Left child contains only Fail.
- Right child contains only Pass.

Therefore:

$$
Entropy_{Left} = 0
$$

$$
Entropy_{Right} = 0
$$

Now:

$$
Weighted\ Entropy =
\frac{2}{8}(0) + \frac{6}{8}(0)
$$

$$
Weighted\ Entropy = 0
$$

---

## 📈 9. Information Gain

### Definition

Information Gain measures the reduction in entropy after splitting a parent node into child nodes.

### Formula

$$
IG = Entropy(Parent) - Weighted\ Entropy(Children)
$$

Using our values:

$$
IG = 0.8113 - 0
$$

$$
IG = 0.8113
$$

<badge color="success">Information Gain ≈ 0.8113</badge>

**Interpretation:** Higher Information Gain means the split reduces uncertainty more.

---

## 🧩 10. Compare Two Different Splits

A Decision Tree checks possible split conditions and selects a useful split based on its criterion.

Consider another split at Study Hours ≤ 3.

**Left Child:**

| Study Hours | Result |
|---:|---|
| 1 | Fail |
| 2 | Fail |
| 3 | Pass |

- Fail = 2
- Pass = 1

$$
Gini_{Left} =
1 - \left[
\left(\frac{2}{3}\right)^2 +
\left(\frac{1}{3}\right)^2
\right]
$$

$$
Gini_{Left} = \frac{4}{9} \approx 0.4444
$$

**Right Child:**

- Pass = 5
- Fail = 0

$$
Gini_{Right} = 0
$$

### Weighted Gini

$$
Weighted\ Gini =
\frac{3}{8}(0.4444) + \frac{5}{8}(0)
$$

$$
Weighted\ Gini \approx 0.1667
$$

### Gini Gain

$$
Gini\ Gain = 0.375 - 0.1667
$$

$$
Gini\ Gain \approx 0.2083
$$

### Compare Both Splits

| Split | Weighted Gini | Gini Gain |
|---|---:|---:|
| Study Hours ≤ 2 | 0 | 0.375 |
| Study Hours ≤ 3 | 0.1667 | 0.2083 |

**Best Split: Study Hours ≤ 2**

Why?

Because it has the lower weighted Gini and higher Gini Gain.

---

## 🧠 11. Important Comparison: Gini and Entropy

| Gini Impurity | Entropy |
|---|---|
| Measures impurity | Measures uncertainty |
| Uses squared probabilities | Uses logarithms |
| Formula: \(1-\sum p_i^2\) | Formula: \(-\sum p_i\log_2 p_i\) |
| Binary maximum = 0.5 | Binary maximum = 1 |
| Lower is better for child impurity | Lower is better for child impurity |

### Memory Trick

- Gini: Square the probabilities.
- Entropy: Multiply probabilities by log probabilities.
- Weighted impurity: Multiply each child impurity by its sample proportion.
- Gain: Parent impurity minus weighted child impurity.

---

## 🔢 12. Regression Tree – Mathematical Understanding

Regression Trees predict numerical values.

A common split criterion is squared error.

### Mean of a Node

$$
Mean = \frac{\sum y_i}{N}
$$

### Mean Squared Error

$$
MSE = \frac{1}{N}\sum_{i=1}^{N}(y_i-\bar y)^2
$$

Where:

- \(y_i\) = Actual target value.
- \(\bar y\) = Mean target value.
- \(N\) = Number of samples.

### Example

Target values:

```text
10, 20, 30
```

Mean:

$$
\bar y = \frac{10+20+30}{3} = 20
$$

MSE:

$$
MSE = \frac{(10-20)^2+(20-20)^2+(30-20)^2}{3}
$$

$$
MSE = \frac{100+0+100}{3}
$$

$$
MSE \approx 66.67
$$

A regression split tries to reduce the weighted squared error of the child nodes.

---

## 💻 13. Python Implementation – Manual Gini Calculation

```python
def calculate_gini(labels):

    total = len(labels)

    if total == 0:
        return 0

    probabilities = []

    for label in set(labels):

        count = labels.count(label)

        probability = count / total

        probabilities.append(probability)

    gini = 1 - sum(p ** 2 for p in probabilities)

    return gini


# Parent node
parent = ["Fail", "Fail", "Pass", "Pass",
          "Pass", "Pass", "Pass", "Pass"]

# Child nodes
left = ["Fail", "Fail"]

right = ["Pass", "Pass", "Pass",
         "Pass", "Pass", "Pass"]

parent_gini = calculate_gini(parent)

left_gini = calculate_gini(left)

right_gini = calculate_gini(right)

weighted_gini = (
    (len(left) / len(parent)) * left_gini
    +
    (len(right) / len(parent)) * right_gini
)

gini_gain = parent_gini - weighted_gini

print("Parent Gini:", parent_gini)
print("Left Gini:", left_gini)
print("Right Gini:", right_gini)
print("Weighted Gini:", weighted_gini)
print("Gini Gain:", gini_gain)
```

### Expected Output

```text
Parent Gini: 0.375
Left Gini: 0.0
Right Gini: 0.0
Weighted Gini: 0.0
Gini Gain: 0.375
```

---

## 💻 14. Python Implementation – Manual Entropy Calculation

```python
import math


def calculate_entropy(labels):

    total = len(labels)

    if total == 0:
        return 0

    entropy = 0

    for label in set(labels):

        probability = labels.count(label) / total

        entropy -= probability * math.log2(probability)

    return entropy


parent = ["Fail", "Fail", "Pass", "Pass",
          "Pass", "Pass", "Pass", "Pass"]

left = ["Fail", "Fail"]

right = ["Pass", "Pass", "Pass",
         "Pass", "Pass", "Pass"]


parent_entropy = calculate_entropy(parent)

left_entropy = calculate_entropy(left)

right_entropy = calculate_entropy(right)

weighted_entropy = (
    (len(left) / len(parent)) * left_entropy
    +
    (len(right) / len(parent)) * right_entropy
)

information_gain = parent_entropy - weighted_entropy

print("Parent Entropy:", parent_entropy)
print("Left Entropy:", left_entropy)
print("Right Entropy:", right_entropy)
print("Weighted Entropy:", weighted_entropy)
print("Information Gain:", information_gain)
```

### Expected Output

```text
Parent Entropy: 0.8112781244591328
Left Entropy: 0.0
Right Entropy: 0.0
Weighted Entropy: 0.0
Information Gain: 0.8112781244591328
```

---

## 🌳 15. Complete Decision Tree Classification Implementation

### Step 1: Import Libraries

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
```

### Step 2: Load Dataset

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", iris.feature_names)
print("Target Classes:", iris.target_names)
print("Shape:", X.shape)
```

### Step 3: Split Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Create Decision Tree Model

```python
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)
```

### Step 5: Train Model

```python
model.fit(X_train, y_train)
```

### Step 6: Make Predictions

```python
y_pred = model.predict(X_test)

print(y_pred)
```

### Step 7: Evaluate Model

```python
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)
```

### Step 8: Visualize the Tree

```python
plt.figure(figsize=(18, 10))

plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)

plt.title("Decision Tree Visualization")

plt.show()
```

### Step 9: Display Feature Importance

```python
importance = model.feature_importances_

for feature, value in zip(iris.feature_names, importance):

    print(feature, ":", value)
```

---

## 🔬 16. Experiment with Hyperparameters

Change the `max_depth` and observe the difference.

```python
for depth in [1, 2, 3, 4, 5, None]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_accuracy = model.score(X_train, y_train)

    test_accuracy = model.score(X_test, y_test)

    print(
        "Depth:", depth,
        "Train Accuracy:", train_accuracy,
        "Test Accuracy:", test_accuracy
    )
```

### What Should You Observe?

- A very small tree may underfit.
- A very deep tree may overfit.
- A suitable depth may improve generalization.

Do not choose a model based only on one test split. Use cross-validation for more reliable model selection.

---

## ❌ 17. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Forgetting to square probabilities in Gini | Use \(p_i^2\) |
| Forgetting negative sign in Entropy | Entropy starts with a negative sign |
| Using simple average of child impurities | Use weighted average |
| Choosing highest weighted Gini | Choose lower weighted Gini |
| Choosing lowest Information Gain | Prefer higher Information Gain |
| Ignoring child sample counts | Use sample proportions |
| Evaluating only training data | Evaluate unseen data |
| Assuming perfect training separation means a good model | Check generalization |

---

## 🎤 18. Interview Questions

**Q1. What is Gini Impurity?**

It measures how mixed the classes are in a node.

**Q2. What is the Gini formula?**

\(Gini = 1-\sum p_i^2\).

**Q3. What is Weighted Gini?**

The sample-weighted average of child-node Gini values.

**Q4. What is Gini Gain?**

Parent Gini minus weighted child Gini.

**Q5. What is Entropy?**

A measure of uncertainty in a classification node.

**Q6. What is Information Gain?**

Parent entropy minus weighted child entropy.

**Q7. Which split is preferred using Gini?**

The split with lower weighted Gini, equivalently higher Gini reduction.

**Q8. Which split is preferred using Information Gain?**

The split with higher Information Gain.

**Q9. What is the difference between Gini and Entropy?**

They are different measures of classification impurity.

**Q10. What criterion is used in a Regression Tree?**

Commonly squared-error-based criteria.

---

## 🏋️ 19. Practice Exercises

### Exercise 1: Gini Calculation

A node contains:

- Yes = 4
- No = 6

Calculate:

1. Probability of Yes.
2. Probability of No.
3. Gini Impurity.

### Exercise 2: Entropy Calculation

A node contains:

- Pass = 3
- Fail = 3

Calculate Entropy.

### Exercise 3: Weighted Gini

Parent node:

- Total = 10

Child nodes:

- Left: 4 samples, Gini = 0.25
- Right: 6 samples, Gini = 0.40

Calculate Weighted Gini.

### Exercise 4: Information Gain

Given:

- Parent Entropy = 0.95
- Weighted Child Entropy = 0.40

Calculate Information Gain.

### Exercise 5: Best Split

| Split | Weighted Gini |
|---|---:|
| A | 0.30 |
| B | 0.15 |
| C | 0.25 |

Identify the best split.

---

## 🚀 20. Mini Project – Student Result Prediction

### Objective

Build a Decision Tree to predict student results.

### Dataset

| Study Hours | Attendance | Previous Marks | Result |
|---:|---:|---:|---|
| 1 | 40 | 35 | Fail |
| 2 | 50 | 40 | Fail |
| 3 | 60 | 55 | Pass |
| 4 | 70 | 65 | Pass |
| 5 | 80 | 75 | Pass |
| 1 | 45 | 30 | Fail |
| 4 | 85 | 70 | Pass |
| 2 | 55 | 45 | Fail |
| 6 | 90 | 85 | Pass |
| 3 | 65 | 60 | Pass |

### Tasks

1. Create a DataFrame.
2. Separate X and y.
3. Split training and testing data.
4. Create a Decision Tree Classifier.
5. Train the model.
6. Predict results.
7. Calculate Accuracy.
8. Print Confusion Matrix.
9. Visualize the Tree.
10. Experiment with `max_depth`.

---

## ⚡ 21. Quick Revision Table

| Concept | Formula / Meaning |
|---|---|
| Gini | \(1-\sum p_i^2\) |
| Entropy | \(-\sum p_i\log_2 p_i\) |
| Weighted Gini | Weighted average of child Gini |
| Weighted Entropy | Weighted average of child entropy |
| Gini Gain | Parent Gini − Weighted Child Gini |
| Information Gain | Parent Entropy − Weighted Child Entropy |
| Regression Mean | \(\sum y_i/N\) |
| MSE | \(\sum(y_i-\bar y)^2/N\) |

---

## 🧠 22. Memory Tricks

- 🟢 Gini = Square and Subtract.
- 🎲 Entropy = Probability × Log.
- ⚖️ Weighted = Child Samples / Total Samples.
- 📉 Gini Gain = Parent − Child.
- 📈 Information Gain = Parent Entropy − Child Entropy.
- 🌳 Best Split = Better impurity reduction.
- 🔢 Regression Leaf = Average target value.

### Four-Step Calculation Method

1. Calculate class probabilities.
2. Calculate Parent Impurity.
3. Calculate Child Impurities and Weighted Impurity.
4. Calculate Gain and compare splits.

---

## 🔗 23. Official Resources

- [Scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
- [Plot Decision Tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html)

---

## ✅ 24. Self-Assessment Checklist

- [ ] I can calculate Gini manually.
- [ ] I can calculate Weighted Gini.
- [ ] I can calculate Gini Gain.
- [ ] I can calculate Entropy.
- [ ] I can calculate Weighted Entropy.
- [ ] I can calculate Information Gain.
- [ ] I can compare two splits.
- [ ] I understand Regression Tree MSE.
- [ ] I can implement a Decision Tree Classifier.
- [ ] I can visualize the trained tree.
- [ ] I can explain the results in an interview.

---

## 🎯 Final Chapter Summary

In this chapter, we learned the mathematical foundation of Decision Trees.

The most important calculations are:

1. Gini Impurity.
2. Weighted Gini.
3. Gini Gain.
4. Entropy.
5. Weighted Entropy.
6. Information Gain.
7. Regression MSE.

**The key idea:** A Decision Tree searches for splits that reduce impurity or error in the child nodes.

**Next Chapter: Chapter 15 – Cross Validation**

