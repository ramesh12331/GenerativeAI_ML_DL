

# 🌳 Chapter 13: Decision Tree – Fundamentals

## 🎯 1. Learning Objectives

After completing this chapter, you will understand:

- What is a Decision Tree?
- How a Decision Tree works.
- Root Node, Decision Node, Leaf Node and Branch.
- Classification Tree vs Regression Tree.
- Gini Impurity.
- Entropy.
- Information Gain.
- How a tree selects the best feature.
- Overfitting and Underfitting.
- Important Decision Tree hyperparameters.
- Practical implementation using Scikit-learn.

---

## 🧠 2. What is a Decision Tree?

A **Decision Tree** is a supervised Machine Learning algorithm used for both classification and regression problems.

It makes predictions by asking a sequence of questions about the input features.

Each answer leads to another question or a final prediction.

### 🌍 Real-Life Example

Imagine deciding whether to play cricket.

| Condition | Decision |
|---|---|
| Is the weather sunny? | Check temperature |
| Is the temperature comfortable? | Play cricket |
| Is it raining? | Do not play |

A Decision Tree learns similar decision rules from training data.

### 💡 Simple Definition

A Decision Tree is a tree-like model that makes predictions by splitting data based on feature conditions.

---

## 🌳 3. Structure of a Decision Tree

A Decision Tree contains the following components:

| Component | Meaning |
|---|---|
| Root Node | Starting point of the tree |
| Decision Node | A node that checks a condition |
| Branch | Connection between nodes |
| Leaf Node | Final prediction |
| Split | Dividing data into smaller groups |
| Parent Node | Node that is divided |
| Child Node | Node created after splitting |

### 📊 Decision Tree Structure

```text
                 Weather
                (Root Node)
                /         \
             Sunny        Rainy
               |            |
          Temperature    Play Cricket?
           /      \         /     \
        High     Normal   Yes      No
         |         |       |        |
        No        Yes     Yes       No
       (Leaf)    (Leaf)  (Leaf)    (Leaf)
```

### 🔍 Understand the Nodes

- Root Node: Weather
- Decision Node: Temperature
- Branch: Sunny, Rainy, High, Normal
- Leaf Node: Yes or No

**Remember:** The root node is the starting point, and the leaf node contains the final prediction.

---

## ⚙️ 4. How Does a Decision Tree Work?

A Decision Tree works by repeatedly splitting the dataset into smaller groups.

### Step-by-Step Process

1. Start with the complete training dataset.
2. Examine the available features.
3. Find a suitable feature and split condition.
4. Divide the dataset into child groups.
5. Measure how pure the resulting groups are.
6. Repeat the process for each child group.
7. Stop when a stopping condition is reached.
8. Use the final leaf node to make predictions.

### 🔄 Workflow

```text
        Training Dataset
                |
                v
       Select Best Feature
                |
                v
          Split Dataset
                |
                v
       Evaluate Child Nodes
                |
                v
       Further Splitting?
          /          \
        Yes           No
         |             |
    Repeat Split    Create Leaf
                       |
                       v
                   Prediction
```

### 💡 Important Concept

The algorithm tries to create groups that contain similar target values.

For example:

- A pure classification group contains only one class.
- A pure regression group contains identical target values.

---

## 🧩 5. Types of Decision Trees

There are two major types:

| Type | Purpose | Example |
|---|---|---|
| Classification Tree | Predict categories | Spam / Not Spam |
| Regression Tree | Predict numerical values | House Price |

### 5.1 Classification Tree

A Classification Tree predicts a class or category.

Examples:

- Yes / No
- Pass / Fail
- Spam / Not Spam
- Cat / Dog

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
```

### 5.2 Regression Tree

A Regression Tree predicts a continuous numerical value.

Examples:

- House price
- Salary
- Temperature
- Product demand

```python
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor()
```

### 🔍 Classification vs Regression

| Feature | Classification Tree | Regression Tree |
|---|---|---|
| Output | Category | Number |
| Example | Pass / Fail | Salary |
| Common split criteria | Gini, Entropy | Squared error |
| Leaf prediction | Class or class probabilities | Average target value |
| Scikit-learn class | DecisionTreeClassifier | DecisionTreeRegressor |

---

## 📐 6. Important Mathematical Concepts

Decision Trees select splits by measuring how well the split separates the data.

For classification, two popular impurity measures are:

1. Gini Impurity
2. Entropy

Information Gain measures the reduction in entropy after a split.

### 6.1 Gini Impurity

Gini Impurity measures the probability of incorrectly classifying a randomly selected sample if its class is assigned according to the class distribution of the node.

**Formula:**

$$
Gini = 1 - \sum_{i=1}^{n} p_i^2
$$

Where:

- \(p_i\) = Proportion of samples belonging to class \(i\).
- \(n\) = Number of classes.

**Example:**

Suppose a node contains:

- 5 Yes samples
- 5 No samples

Then:

$$
p(Yes) = \frac{5}{10} = 0.5
$$

$$
p(No) = \frac{5}{10} = 0.5
$$

$$
Gini = 1 - (0.5^2 + 0.5^2)
$$

$$
Gini = 1 - 0.5 = 0.5
$$

**Interpretation:**

- Gini = 0 means the node is completely pure.
- Higher Gini means more class mixing.
- For binary classification, the maximum is 0.5.

### 6.2 Entropy

Entropy measures the uncertainty or impurity in a dataset.

**Formula:**

$$
Entropy = -\sum_{i=1}^{n} p_i \log_2(p_i)
$$

Where:

- \(p_i\) = Proportion of samples belonging to class \(i\).
- \(\log_2\) = Logarithm with base 2.

**Example:**

Suppose a node contains 5 Yes and 5 No samples.

$$
Entropy = -[0.5\log_2(0.5) + 0.5\log_2(0.5)]
$$

$$
Entropy = 1
$$

**Interpretation:**

- Entropy = 0 means a completely pure node.
- Higher entropy means greater uncertainty.
- For binary classification, the maximum is 1.

### 6.3 Information Gain

Information Gain measures how much entropy decreases after splitting a parent node into child nodes.

**Formula:**

$$
IG = Entropy(Parent) - Weighted\ Entropy(Children)
$$

Weighted child entropy:

$$
Weighted\ Entropy =
\sum_{j=1}^{k}
\frac{N_j}{N}Entropy(Child_j)
$$

Where:

- \(N\) = Total samples in the parent.
- \(N_j\) = Samples in child node \(j\).
- \(k\) = Number of child nodes.

**Interpretation:**

- Higher Information Gain means a greater reduction in entropy.
- A split with higher Information Gain is preferred when using this criterion.

**Note:** Chapter 14 covers detailed manual calculations of Gini, Entropy and Information Gain.

---

## 🎯 7. How Does a Decision Tree Select the Best Feature?

A Decision Tree examines possible feature splits and selects one that improves the quality of the child nodes.

### Classification

Common criteria:

- Gini Impurity
- Entropy / Information Gain

### Regression

Common criteria:

- Squared Error
- Variance Reduction

In a regression tree, a leaf generally predicts the mean target value of its training samples.

### Example

Suppose we want to predict whether a student passes an examination.

Available features:

- Study Hours
- Attendance
- Previous Marks

The tree checks which feature and split condition create the best separation between Pass and Fail samples.

It does not simply choose the first feature in the dataset.

---

## 🌱 8. Regression Tree: Basic Understanding

A Regression Tree predicts numerical values.

Example:

| Study Hours | Exam Score |
|---:|---:|
| 1 | 35 |
| 2 | 45 |
| 3 | 55 |
| 4 | 65 |
| 5 | 75 |

The tree divides the study-hour values into groups.

For example:

```text
          Study Hours <= 3
             /       \
           Yes        No
            |          |
        Predict 45  Predict 70
```

The predictions shown are group averages:

- First group: (35 + 45 + 55) / 3 = 45
- Second group: (65 + 75) / 2 = 70

This is a simplified illustration of regression-tree leaf predictions.

---

## ⚖️ 9. Overfitting and Underfitting

### Overfitting

A Decision Tree overfits when it learns the training data too closely, including noise and unimportant patterns.

Symptoms:

- Very high training accuracy.
- Much lower test accuracy.
- Tree becomes unnecessarily deep.

### Underfitting

A Decision Tree underfits when it is too simple to learn important patterns.

Symptoms:

- Low training accuracy.
- Low test accuracy.
- Tree may have too few splits.

### Comparison

| Overfitting | Underfitting |
|---|---|
| Learns noise | Misses important patterns |
| Tree may be too deep | Tree may be too shallow |
| High training performance | Low training performance |
| Poor generalization | Poor learning |

### 💡 Solution

Control tree complexity using:

- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_leaf_nodes`
- `ccp_alpha`

---

## 🎛️ 10. Important Decision Tree Hyperparameters

Hyperparameters control how the Decision Tree is built.

| Hyperparameter | Meaning |
|---|---|
| `criterion` | Measures split quality |
| `splitter` | Strategy for selecting a split |
| `max_depth` | Maximum tree depth |
| `min_samples_split` | Minimum samples needed to split a node |
| `min_samples_leaf` | Minimum samples required in a leaf |
| `max_features` | Maximum features considered for a split |
| `max_leaf_nodes` | Maximum number of leaf nodes |
| `random_state` | Controls reproducibility |
| `ccp_alpha` | Controls cost-complexity pruning |

### Example

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)
```

### Important Parameters Explained

**1. max_depth**

Controls the maximum depth of the tree.

- Small depth: simpler tree.
- Large depth: more complex tree.

**2. min_samples_split**

Controls the minimum number of samples required before a node can split.

**3. min_samples_leaf**

Controls the minimum number of samples allowed in each leaf.

**4. criterion**

For classification, common choices are `gini` and `entropy`.

For regression, common choices include `squared_error`, `absolute_error`, `friedman_mse` and `poisson`, subject to the estimator's requirements.

**5. ccp_alpha**

Controls cost-complexity pruning. Larger values generally produce smaller trees.

---

## ✂️ 11. What is Pruning?

Pruning means reducing unnecessary branches from a Decision Tree.

It helps reduce complexity and may improve generalization.

Two broad approaches:

| Type | Meaning |
|---|---|
| Pre-pruning | Stop the tree from growing too much |
| Post-pruning | Grow a tree and then remove unnecessary branches |

Examples:

- Pre-pruning: `max_depth`, `min_samples_leaf`
- Post-pruning: `ccp_alpha` in Scikit-learn

---

## 📈 12. Decision Boundaries

A Decision Tree can learn non-linear decision boundaries.

Unlike a simple linear model, it can divide the feature space into multiple regions using feature thresholds.

For example:

```text
Feature 2
   |
   |       Class B
   |  -------------
   |  Class A
   |  -------------
   |       Class B
   |
   +---------------- Feature 1
```

The actual decision regions depend on the dataset and the learned splits.

---

## 🆚 13. Gini vs Entropy

| Gini Impurity | Entropy |
|---|---|
| Measures impurity | Measures uncertainty |
| Formula uses squared probabilities | Formula uses logarithms |
| Often computationally simpler | Involves logarithmic calculations |
| Minimum value is 0 | Minimum value is 0 |
| Maximum for binary classes is 0.5 | Maximum for binary classes is 1 |

**Remember:** Both are widely used. Neither is universally better. They often produce similar trees.

---

## ⭐ 14. Advantages of Decision Trees

1. Easy to understand and visualize.
2. Can handle classification and regression.
3. Can learn non-linear relationships.
4. Does not require feature scaling.
5. Supports numerical and categorical concepts, although Scikit-learn's standard tree estimators require numerical input features.
6. Requires relatively little data preprocessing.
7. Can provide feature importance estimates.

## ⚠️ 15. Disadvantages of Decision Trees

1. Can easily overfit.
2. Small changes in training data can create a different tree.
3. Greedy splitting does not guarantee a globally optimal tree.
4. Large trees can become difficult to interpret.
5. Impurity-based feature importance can favor high-cardinality features.
6. A single tree may perform worse than ensemble methods such as Random Forest.

---

## 🧪 16. Practical Implementation – Classification Tree

We will use the Iris dataset from Scikit-learn.

### Step 1: Import Libraries

```python
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
```

### Step 2: Load Dataset

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("Dataset Shape:", X.shape)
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

### Step 4: Create Model

```python
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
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

print("Predictions:", y_pred)
```

### Step 7: Evaluate Model

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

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

### Step 8: Visualize the Decision Tree

```python
plt.figure(figsize=(18, 10))

plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)

plt.title("Decision Tree Classifier")
plt.show()
```

### Step 9: Display Tree Rules

```python
rules = export_text(
    model,
    feature_names=iris.feature_names
)

print(rules)
```

**Expected Output:** The model prints its predictions, evaluation metrics and learned decision rules. The accuracy depends on the data split and model settings.

---

## 📊 17. Practical Implementation – Regression Tree

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Create sample regression data
X, y = make_regression(
    n_samples=100,
    n_features=2,
    noise=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

**Remember:**

- Classification: predicts a category.
- Regression: predicts a numerical value.

---

## 🔍 18. Feature Importance

A Decision Tree can estimate how useful each feature was in reducing impurity across the tree.

```python
importance = model.feature_importances_

print(importance)
```

For a classification model, you can inspect:

```python
for name, score in zip(iris.feature_names, model.feature_importances_):
    print(name, ":", score)
```

**Important:** Impurity-based feature importance does not prove causation and may be biased toward high-cardinality features. Permutation importance is another useful approach.

---

## ❌ 19. Common Mistakes

| Mistake | Correct Understanding |
|---|---|
| Trees always need scaling | Standard Decision Trees do not require feature scaling |
| Deep trees are always better | Deep trees may overfit |
| Gini and Entropy are identical | They are different impurity measures |
| Decision Trees only do classification | They support regression too |
| Training accuracy is enough | Evaluate on unseen data |
| Feature importance proves cause | Importance is not causation |
| Every dataset should use accuracy | Consider precision, recall and F1 for imbalanced data |

---

## 🎤 20. Interview Questions and Answers

**Q1. What is a Decision Tree?**

A supervised Machine Learning algorithm that makes predictions using feature-based decision rules.

**Q2. What are the types of Decision Trees?**

Classification Trees and Regression Trees.

**Q3. What is a Root Node?**

The starting node of a Decision Tree.

**Q4. What is a Leaf Node?**

The final node that provides the prediction.

**Q5. What is Gini Impurity?**

A measure of class impurity in a node.

**Q6. What is Entropy?**

A measure of uncertainty or impurity in a dataset.

**Q7. What is Information Gain?**

The reduction in entropy after splitting a node.

**Q8. What is pruning?**

Removing unnecessary branches to reduce tree complexity.

**Q9. Does a Decision Tree require feature scaling?**

Usually no. Tree splits depend on feature thresholds rather than distance calculations.

**Q10. What is the main disadvantage of a Decision Tree?**

It can overfit and may be unstable when training data changes.

**Q11. What is `max_depth`?**

The maximum allowed depth of the tree.

**Q12. What is the difference between classification and regression trees?**

Classification predicts categories; regression predicts numerical values.

---

## 🏋️ 21. Practice Questions

### Beginner Level

1. Define Decision Tree.
2. Explain Root Node and Leaf Node.
3. What is a Branch?
4. Explain Classification Tree.
5. Explain Regression Tree.

### Intermediate Level

6. What is Gini Impurity?
7. What is Entropy?
8. Explain Information Gain.
9. What is Overfitting?
10. What is Pruning?

### Practical Level

11. Load the Iris dataset.
12. Train a DecisionTreeClassifier.
13. Change `max_depth` from 2 to 5.
14. Compare training and testing accuracy.
15. Visualize the tree using `plot_tree()`.

---

## 🚀 22. Mini Project – Student Pass Prediction

### Objective

Predict whether a student passes or fails based on study hours and attendance.

### Dataset

| Study Hours | Attendance | Result |
|---:|---:|---|
| 1 | 40 | Fail |
| 2 | 50 | Fail |
| 3 | 60 | Pass |
| 4 | 70 | Pass |
| 5 | 80 | Pass |
| 1 | 45 | Fail |
| 4 | 85 | Pass |
| 2 | 55 | Fail |

### Tasks

1. Create a Pandas DataFrame.
2. Separate features and target.
3. Split training and testing data.
4. Create a DecisionTreeClassifier.
5. Train the model.
6. Predict student results.
7. Evaluate the model.
8. Visualize the Decision Tree.

---

## ⚡ 23. Quick Revision

| Concept | Remember |
|---|---|
| Decision Tree | Tree-like prediction model |
| Root Node | Starting point |
| Decision Node | Checks a condition |
| Branch | Connection or outcome |
| Leaf Node | Final prediction |
| Classification | Predicts categories |
| Regression | Predicts numbers |
| Gini | Measures class impurity |
| Entropy | Measures uncertainty |
| Information Gain | Reduction in entropy |
| Pruning | Removes unnecessary branches |
| Overfitting | Learns noise |
| Underfitting | Misses patterns |
| max_depth | Controls tree depth |

---

## 🧠 24. Memory Tricks

- 🌳 Root = Start.
- ❓ Decision Node = Question.
- 🌿 Branch = Answer.
- 🍃 Leaf = Final Prediction.
- 📉 Gini = Impurity.
- 🎲 Entropy = Uncertainty.
- 📈 Information Gain = Entropy Reduction.
- ✂️ Pruning = Remove Extra Branches.
- 📏 max_depth = Tree Height.
- 🏷️ Classification = Category.
- 🔢 Regression = Number.

### One-Line Formula Revision

$$
Gini = 1 - \sum p_i^2
$$

$$
Entropy = -\sum p_i\log_2(p_i)
$$

$$
Information\ Gain = Parent\ Entropy - Weighted\ Child\ Entropy
$$

---

## 🔗 25. Official Learning Resources

- [Scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [DecisionTreeClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [DecisionTreeRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
- [plot_tree Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html)

---

## ✅ 26. Self-Assessment Checklist

- [ ] I understand Decision Tree.
- [ ] I can identify Root, Decision and Leaf Nodes.
- [ ] I understand Classification and Regression Trees.
- [ ] I understand Gini Impurity.
- [ ] I understand Entropy.
- [ ] I understand Information Gain.
- [ ] I understand Overfitting and Underfitting.
- [ ] I know important hyperparameters.
- [ ] I understand Pruning.
- [ ] I can implement a Decision Tree using Scikit-learn.
- [ ] I can visualize a Decision Tree.

---

## 🎯 Final Chapter Summary

A Decision Tree is a supervised Machine Learning algorithm that makes predictions using a sequence of feature-based conditions.

It supports both classification and regression.

For classification, it commonly uses Gini Impurity or Entropy to evaluate splits. Information Gain measures the reduction in entropy.

For regression, it commonly uses squared-error-based criteria.

**Next Chapter: Chapter 14 – Decision Tree: Mathematical Calculations and Implementation**

In the next chapter, we will practice Gini calculations, Entropy calculations, Information Gain, weighted impurity and complete Decision Tree implementation step by step.

