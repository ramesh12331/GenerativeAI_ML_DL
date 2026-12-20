# 🌳 Chapter 13: Decision Tree – Fundamentals

## 🎯 1. Learning Objectives

After completing this chapter, you will understand:

- What a Decision Tree is.
- How a Decision Tree makes predictions.
- Root Node, Decision Node, Leaf Node, Branch and Split.
- Classification and Regression Trees.
- Entropy and Information Gain.
- Gini Impurity.
- How a tree selects the best feature.
- Overfitting and underfitting in Decision Trees.
- Important Decision Tree hyperparameters.
- How to implement a Decision Tree using Scikit-learn.

---

## 🧠 2. What is a Decision Tree?

**A Decision Tree is a supervised Machine Learning algorithm that makes predictions by learning a sequence of decision rules from data.**

It looks similar to a flowchart.

It asks questions about input features and follows branches based on the answers until it reaches a final prediction.

### 🌦️ Real-Life Example

Imagine deciding whether to play cricket.

You may ask:

1. Is the weather sunny?
2. Is the temperature comfortable?
3. Is it raining?

Based on the answers, you decide whether to play.

A Decision Tree works similarly.

### 📖 Definition

A Decision Tree is a tree-shaped model in which:

- Internal nodes represent feature tests.
- Branches represent the outcomes of those tests.
- Leaf nodes represent final predictions.

### ⭐ Important Points

- Decision Trees are supervised learning algorithms.
- They can perform classification and regression.
- They can learn nonlinear decision boundaries.
- They are easy to visualize and interpret.
- They do not require feature scaling for ordinary numerical features.

---

## 🌳 3. Structure of a Decision Tree

A Decision Tree contains five important components.

### 3.1 Root Node

The **Root Node** is the first and topmost node of the tree.

It represents the first feature or condition selected for splitting.

### 3.2 Decision Node

A Decision Node contains a condition or question that divides the data.

Example:

```text
Is Temperature > 30?
```

### 3.3 Branch

A Branch represents the outcome of a decision.

Example:

- Yes
- No

### 3.4 Leaf Node

A Leaf Node is the final node that provides the prediction.

### 3.5 Parent and Child Nodes

- Parent Node: The node from which another node is created.
- Child Node: The node created from a parent node.

### 📊 Decision Tree Structure

```text
                 Weather
                (Root Node)
                    |
             Is it Sunny?
               /       \
             Yes        No
             /           \
        Humidity       Windy?
       (Decision)       /   \
        /    \         Yes   No
      High   Low        |     |
       |      |       Play   Play
      No     Play
      Play
    (Leaf)  (Leaf)
```

### 🧠 Remember

| Component | Meaning |
|---|---|
| Root Node | Starting point |
| Decision Node | Asks a question |
| Branch | Possible answer |
| Leaf Node | Final prediction |
| Parent Node | Previous node |
| Child Node | Next node |

---

## ⚙️ 4. How Does a Decision Tree Work?

A Decision Tree follows these steps:

1. Start with the complete training dataset.
2. Examine available features.
3. Calculate the quality of possible splits.
4. Select the best split according to the chosen criterion.
5. Divide the dataset into child nodes.
6. Repeat the process recursively.
7. Stop when a stopping condition is reached.
8. Assign a prediction to each leaf node.

### 🔄 Workflow

```text
        Training Dataset
                |
                v
       Select Best Feature
                |
                v
          Split Data
                |
                v
        Create Child Nodes
                |
                v
       Repeat Splitting
                |
                v
         Stopping Rule
                |
                v
          Leaf Nodes
                |
                v
           Prediction
```

### 🎯 Example: Play Cricket

Suppose we have this dataset:

| Weather | Temperature | Play Cricket |
|---|---|---|
| Sunny | Hot | No |
| Sunny | Cool | Yes |
| Rainy | Hot | No |
| Rainy | Cool | Yes |
| Cloudy | Cool | Yes |
| Cloudy | Hot | No |

A Decision Tree tries to find useful questions about Weather and Temperature to predict the target.

For example:

```text
        Temperature
          /     \
        Hot     Cool
         |        |
        No       Yes
```

This simplified example perfectly separates the displayed rows based on Temperature.

---

## 🧠 5. Types of Decision Trees

There are two common types based on the prediction task.

### 5.1 Classification Tree

A Classification Tree predicts a category or class.

Examples:

- Spam or Not Spam.
- Yes or No.
- Apple or Orange.
- Customer Churn or No Churn.

Python class:

```python
DecisionTreeClassifier()
```

### 5.2 Regression Tree

A Regression Tree predicts a numerical value.

Examples:

- House price.
- Salary.
- Sales amount.
- Temperature.

Python class:

```python
DecisionTreeRegressor()
```

### 📊 Classification vs Regression

| Classification Tree | Regression Tree |
|---|---|
| Predicts categories | Predicts numerical values |
| Uses class-based impurity criteria | Uses numerical error criteria |
| Example: Spam detection | Example: House price prediction |
| `DecisionTreeClassifier` | `DecisionTreeRegressor` |

---

## 📐 6. What is Entropy?

**Entropy measures the impurity or uncertainty in a dataset.**

In simple words:

Entropy tells us how mixed the classes are in a node.

- Entropy = 0 → Completely pure node.
- Higher entropy → More uncertainty.
- For binary classes, maximum entropy is 1 when both classes are equally represented.

### 📐 Entropy Formula

\[
H(S)=-\sum_{i=1}^{c}p_i\log_2(p_i)
\]

Where:

- H(S) = Entropy of the dataset.
- c = Number of classes.
- \(p_i\) = Proportion of class i.

### 🔢 Example 1: Pure Dataset

Suppose:

- Yes = 10
- No = 0

\[
p(Yes)=1
\]

\[
p(No)=0
\]

\[
H(S)=-(1\log_2 1+0\log_2 0)
\]

\[
\boxed{H(S)=0}
\]

A pure node has zero entropy.

### 🔢 Example 2: Mixed Dataset

Suppose:

- Yes = 5
- No = 5

\[
p(Yes)=0.5
\]

\[
p(No)=0.5
\]

\[
H(S)=-[0.5\log_2(0.5)+0.5\log_2(0.5)]
\]

Since:

\[
\log_2(0.5)=-1
\]

\[
H(S)=-[0.5(-1)+0.5(-1)]
\]

\[
\boxed{H(S)=1}
\]

### 💡 Memory Trick

- Pure data → Entropy = 0.
- Equal binary classes → Entropy = 1.
- More mixed data → More uncertainty.

**Note:** In formulas, the term \(0\log_2(0)\) is treated as 0.

---

## 📊 7. What is Gini Impurity?

**Gini Impurity measures the probability of incorrectly classifying a randomly selected sample if its class is assigned according to the node's class distribution.**

### 📐 Gini Formula

\[
Gini(S)=1-\sum_{i=1}^{c}p_i^2
\]

Where:

- c = Number of classes.
- \(p_i\) = Proportion of class i.

### 🔢 Example 1: Pure Dataset

Suppose:

- Yes = 10
- No = 0

\[
p(Yes)=1,\quad p(No)=0
\]

\[
Gini=1-(1^2+0^2)
\]

\[
\boxed{Gini=0}
\]

### 🔢 Example 2: Mixed Dataset

Suppose:

- Yes = 5
- No = 5

\[
p(Yes)=0.5,\quad p(No)=0.5
\]

\[
Gini=1-(0.5^2+0.5^2)
\]

\[
=1-(0.25+0.25)
\]

\[
\boxed{Gini=0.5}
\]

### 📊 Entropy vs Gini Impurity

| Entropy | Gini Impurity |
|---|---|
| Uses logarithms | Uses squared probabilities |
| Formula: \(-\sum p_i\log_2 p_i\) | Formula: \(1-\sum p_i^2\) |
| Pure node = 0 | Pure node = 0 |
| Binary maximum = 1 | Binary maximum = 0.5 |
| Can involve more computation | Often computationally simpler |

### ⭐ Important

Both are impurity measures used to evaluate classification splits.

A lower impurity indicates a purer node.

---

## 🎯 8. What is Information Gain?

**Information Gain measures how much uncertainty is reduced after splitting a dataset using a feature.**

A good split creates child nodes that are purer than the parent node.

### 📐 Information Gain Formula

\[
IG=H(Parent)-H(Children)
\]

More precisely:

\[
IG=H(S)-\sum_{j=1}^{m}\frac{|S_j|}{|S|}H(S_j)
\]

Where:

- H(S) = Parent entropy.
- \(S_j\) = Child subset j.
- \(|S_j|/|S|\) = Proportion of samples in that child.
- m = Number of child nodes.

### 🔢 Manual Calculation

Suppose a parent node has:

- Yes = 5
- No = 5

Parent entropy:

\[
H(Parent)=1
\]

After splitting:

**Child 1:**

- Yes = 4
- No = 1

\[
H(Child1)=
-[0.8\log_2(0.8)+0.2\log_2(0.2)]
\]

\[
H(Child1)\approx0.722
\]

**Child 2:**

- Yes = 1
- No = 4

\[
H(Child2)\approx0.722
\]

Each child contains 5 samples.

Weighted child entropy:

\[
H(Children)=
\frac{5}{10}(0.722)+\frac{5}{10}(0.722)
\]

\[
H(Children)=0.722
\]

Information Gain:

\[
IG=1-0.722
\]

\[
\boxed{IG=0.278}
\]

### 💡 Interpretation

The split reduces entropy by approximately 0.278.

**Higher Information Gain generally indicates a better split.**

---

## 🧠 9. How Does a Decision Tree Select the Best Feature?

Suppose we have multiple features:

- Weather.
- Temperature.
- Humidity.
- Wind.

The algorithm evaluates possible splits using a criterion such as:

- Entropy and Information Gain.
- Gini Impurity.

It then chooses the split that gives the best improvement according to the selected criterion.

### 📊 Example

| Feature | Information Gain |
|---|---:|
| Weather | 0.30 |
| Temperature | 0.12 |
| Humidity | 0.25 |
| Wind | 0.08 |

The highest Information Gain is:

\[
\boxed{Weather=0.30}
\]

Therefore, Weather is selected for this split.

**Important:** This is a simplified illustration. Actual tree-building depends on candidate thresholds, feature values, stopping rules, and the selected splitting criterion.

---

## ⚙️ 10. Important Decision Tree Hyperparameters

Hyperparameters control how the tree grows.

| Hyperparameter | Meaning |
|---|---|
| `criterion` | Measures split quality. |
| `max_depth` | Maximum tree depth. |
| `min_samples_split` | Minimum samples needed to split a node. |
| `min_samples_leaf` | Minimum samples required in a leaf. |
| `max_features` | Number of features considered when looking for the best split. |
| `max_leaf_nodes` | Maximum number of leaf nodes. |
| `random_state` | Controls randomness where applicable. |

### Example

```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)
```

### 📖 Important Parameters

**max_depth**

Controls how many levels the tree can grow.

- Smaller depth → Simpler tree.
- Larger depth → More complex tree.

**min_samples_split**

Controls the minimum number of samples needed to split an internal node.

**min_samples_leaf**

Controls the minimum number of samples allowed in a leaf.

**criterion**

For Scikit-learn classification trees, common criteria include:

- `"gini"`
- `"entropy"`
- `"log_loss"`

For regression trees, common criteria include:

- `"squared_error"`
- `"friedman_mse"`
- `"absolute_error"`
- `"poisson"`

---

## ⚠️ 11. Overfitting and Underfitting in Decision Trees

### 11.1 Overfitting

Overfitting happens when a Decision Tree learns the training data too closely, including noise.

Symptoms:

- Very high training accuracy.
- Much lower test accuracy.
- Tree becomes unnecessarily complex.

Example:

```python
DecisionTreeClassifier(
    max_depth=None,
    random_state=42
)
```

An unrestricted tree can grow very deep.

### 11.2 Underfitting

Underfitting happens when a tree is too simple to learn important patterns.

Symptoms:

- Low training accuracy.
- Low test accuracy.
- Important patterns are missed.

Example:

```python
DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)
```

### 📊 Comparison

| Overfitting | Underfitting |
|---|---|
| Tree too complex | Tree too simple |
| Memorizes training patterns | Misses important patterns |
| High variance | High bias |
| Poor generalization | Poor learning |

### 🛠️ How to Control Overfitting

- Set `max_depth`.
- Increase `min_samples_split`.
- Increase `min_samples_leaf`.
- Set `max_leaf_nodes`.
- Use pruning.
- Evaluate using cross-validation.

---

## ✂️ 12. What is Pruning?

**Pruning is the process of reducing unnecessary branches in a Decision Tree to improve generalization.**

Two common approaches:

### 12.1 Pre-Pruning

Stop the tree from growing too much.

Parameters:

- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_leaf_nodes`

### 12.2 Post-Pruning

First grow a larger tree and then remove branches that do not improve the model enough.

In Scikit-learn, cost-complexity pruning uses `ccp_alpha`.

### 📐 Cost-Complexity Idea

\[
R_\alpha(T)=R(T)+\alpha|T|
\]

Where:

- \(R(T)\) = Tree error or impurity-based cost.
- \(|T|\) = Number of terminal nodes.
- \(\alpha\) = Complexity penalty.

Larger alpha penalizes larger trees more strongly.

---

## 💻 13. Decision Tree Implementation Using Scikit-learn

Let's build a Decision Tree Classifier using the Iris dataset.

### Step 1: Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.tree import plot_tree
```

### Step 2: Load Dataset

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)
print("Classes:", iris.target_names)
```

Expected output:

```text
Dataset Shape: (150, 4)
Classes: ['setosa' 'versicolor' 'virginica']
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

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
```

Expected output:

```text
Training Shape: (120, 4)
Testing Shape: (30, 4)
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
print("Actual:", y_test)
```

### Step 7: Evaluate Model

```python
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
```

### Step 8: Visualize the Tree

```python
plt.figure(figsize=(16, 9))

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

### 🔍 What Will You See?

The visualization displays:

- Feature conditions.
- Gini impurity.
- Number of samples.
- Class distribution.
- Predicted class at each node.

**Important:** Exact tree structure and metrics can vary with settings and dataset splits.

---

## 🧪 14. Decision Tree Regression – Basic Example

Decision Tree Regression predicts numerical values.

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Sample data
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6]
])

y = np.array([10, 20, 30, 40, 50, 60])

# Create model
reg_model = DecisionTreeRegressor(
    max_depth=2,
    random_state=42
)

# Train
reg_model.fit(X, y)

# Predict
predictions = reg_model.predict([[3.5]])

print("Prediction:", predictions)
```

### 📖 Explanation

The model learns numerical relationships by dividing the feature space into regions.

Each leaf predicts a numerical value, commonly based on the average target value of training samples in that leaf when using the default squared-error criterion.

**Note:** A Decision Tree Regression prediction is piecewise constant. It does not automatically interpolate smoothly between training values.

---

## 📊 15. Decision Tree vs KNN

| Decision Tree | KNN |
|---|---|
| Learns decision rules | Uses nearest training examples |
| Builds a tree | Stores training data |
| Usually fast prediction | Prediction can be slower |
| Scaling usually not required | Scaling is important |
| Uses feature-based splits | Uses distance calculations |
| Can be interpreted as rules | Can be explained through neighbors |

---

## ⚡ 16. Advantages of Decision Trees

1. Easy to understand.
2. Easy to visualize.
3. Supports classification and regression.
4. Can learn nonlinear relationships.
5. Does not require feature scaling.
6. Can handle numerical and encoded categorical features.
7. Provides feature importance estimates.

## ⚠️ 17. Disadvantages of Decision Trees

1. Can overfit easily.
2. Small data changes can create a different tree.
3. Deep trees can become difficult to interpret.
4. A single tree may not generalize as well as an ensemble.
5. Greedy split selection does not guarantee a globally optimal tree.

---

## ⚠️ 18. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Growing an unrestricted tree | Control depth and leaf sizes. |
| Ignoring overfitting | Compare training and test performance. |
| Assuming scaling is mandatory | Ordinary Decision Trees do not require feature scaling. |
| Choosing a criterion without understanding it | Learn Gini, Entropy and Information Gain. |
| Using test data repeatedly for tuning | Use validation or cross-validation. |
| Confusing classification and regression | Select the correct estimator. |
| Treating feature importance as causation | Interpret feature importance carefully. |

---

## 🎤 19. Interview Questions and Answers

**Q1. What is a Decision Tree?**

A supervised Machine Learning algorithm that makes predictions using feature-based decision rules.

**Q2. What is a Root Node?**

The first node of a Decision Tree.

**Q3. What is a Leaf Node?**

The final node that provides the prediction.

**Q4. What is Entropy?**

A measure of uncertainty or impurity in a classification node.

**Q5. What is Gini Impurity?**

A measure of the probability of incorrect classification based on a node's class distribution.

**Q6. What is Information Gain?**

The reduction in entropy after splitting a dataset.

**Q7. What is the difference between Entropy and Gini?**

Entropy uses logarithms, while Gini uses squared class probabilities.

**Q8. What is Pruning?**

Removing unnecessary branches to reduce complexity and improve generalization.

**Q9. What is Overfitting in a Decision Tree?**

When the tree learns training data too closely and performs poorly on unseen data.

**Q10. Does a Decision Tree require feature scaling?**

Ordinary Decision Tree implementations generally do not require feature scaling.

**Q11. Can Decision Trees perform regression?**

Yes. DecisionTreeRegressor predicts numerical values.

**Q12. What is Information Gain used for?**

It helps evaluate how useful a feature split is in reducing uncertainty.

---

## ✍️ 20. Practice Questions

### Beginner Level

1. Define Decision Tree.
2. What is a Root Node?
3. What is a Leaf Node?
4. Explain Branch and Decision Node.
5. What are Classification Trees?

### Intermediate Level

6. Calculate Entropy for a dataset containing 5 Yes and 5 No.
7. Calculate Gini Impurity for 4 Yes and 6 No.
8. What is Information Gain?
9. Explain Overfitting and Underfitting.
10. Explain Pre-Pruning and Post-Pruning.

### Advanced Level

11. Why does a Decision Tree not usually need feature scaling?
12. Compare Entropy and Gini.
13. How does a Decision Tree choose the best split?
14. Explain cost-complexity pruning.
15. Why can small changes in data produce a different tree?

---

## 🚀 21. Mini Project: Iris Classification Using Decision Tree

### 🎯 Project Goal

Build a Decision Tree model to predict Iris flower species.

### Requirements

- Load the Iris dataset.
- Explore the data using Pandas.
- Separate features and target.
- Perform train-test split.
- Train DecisionTreeClassifier.
- Compare Gini and Entropy.
- Evaluate using Accuracy, Precision, Recall and F1-score.
- Visualize the tree.
- Experiment with different `max_depth` values.

### Expected Learning Outcome

You should be able to explain how a Decision Tree learns rules, chooses splits, and predicts a class.

---

## 🔁 22. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Decision Tree | Rule-based tree model |
| Root Node | First node |
| Decision Node | Question or condition |
| Branch | Outcome |
| Leaf Node | Final prediction |
| Classification | Predicts categories |
| Regression | Predicts numbers |
| Entropy | Measures uncertainty |
| Gini | Measures impurity |
| Information Gain | Reduction in entropy |
| Pruning | Removes unnecessary branches |
| Overfitting | Tree too complex |
| Underfitting | Tree too simple |
| `max_depth` | Limits tree depth |
| `criterion` | Measures split quality |

### 💡 Memory Tricks

- **Root = Start.**
- **Decision = Question.**
- **Branch = Answer.**
- **Leaf = Prediction.**
- **Entropy = Uncertainty.**
- **Gini = Impurity.**
- **Information Gain = Uncertainty Reduction.**
- **Pruning = Remove unnecessary branches.**

### 🧠 One-Line Definition

**A Decision Tree is a supervised Machine Learning algorithm that learns decision rules from data and uses them to predict categories or numerical values.**

---

## 📚 23. Official Learning Resources

1. [Scikit-learn – Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
2. [DecisionTreeClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
3. [DecisionTreeRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)

---

## ✅ 24. Self-Assessment

Before moving to the next chapter, check whether you can:

- [ ] Explain Decision Tree in your own words.
- [ ] Identify Root, Decision, Branch and Leaf nodes.
- [ ] Explain Classification and Regression Trees.
- [ ] Calculate Entropy manually.
- [ ] Calculate Gini Impurity manually.
- [ ] Calculate Information Gain.
- [ ] Explain Overfitting and Underfitting.
- [ ] Explain Pre-Pruning and Post-Pruning.
- [ ] Build and visualize a Decision Tree using Scikit-learn.

### 🎯 Chapter 13 Completed!

**Next Chapter: Chapter 14 – Decision Tree: Mathematical Calculations and Implementation**

Do not move to the next chapter until you understand the concepts and calculations in this chapter.