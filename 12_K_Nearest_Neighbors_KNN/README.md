# 📘 Chapter 12: K-Nearest Neighbors (KNN)

## 🎯 1. Learning Objectives

After completing this chapter, you will understand:

- What K-Nearest Neighbors (KNN) is.
- How the KNN algorithm works step by step.
- The meaning of K and how to select a suitable K value.
- Different distance metrics.
- Why feature scaling is important.
- KNN classification and regression.
- How to implement KNN using NumPy and Scikit-learn.
- How to evaluate and tune a KNN model.

---

## 🧠 2. What is K-Nearest Neighbors (KNN)?

**K-Nearest Neighbors (KNN)** is a supervised Machine Learning algorithm that predicts the output of a new data point by examining its K closest data points in the training dataset.

In simple words:

**KNN looks at the nearest examples and makes a prediction based on them.**

Example:

Imagine you want to classify a fruit as an Apple or an Orange.

A new fruit has:
- Weight = 150 grams
- Color score = 7

KNN checks the closest fruits in the existing dataset and predicts the new fruit's category based on its neighbors.

### 📖 Important Definitions

| Term | Definition |
|---|---|
| Supervised Learning | Learning from labeled training data. |
| K | Number of nearest neighbors considered. |
| Neighbors | Data points closest to the new data point. |
| Distance | Measurement of how close two data points are. |
| Classification | Predicting a category or class. |
| Regression | Predicting a numerical value. |
| Non-parametric | Does not assume a fixed mathematical form for the relationship. |
| Instance-based | Uses stored training examples to make predictions. |

### ⭐ Important Point

KNN is:
- Supervised.
- Non-parametric.
- Instance-based.
- Used for classification and regression.

---

## ⚙️ 3. How Does KNN Work?

KNN follows these steps:

1. Store the training dataset.
2. Select a value for K.
3. Receive a new data point.
4. Calculate the distance between the new point and every training point.
5. Sort the distances.
6. Select the K nearest neighbors.
7. Predict the result.

### 🔄 KNN Workflow

```text
        Training Dataset
                |
                v
        Select K Value
                |
                v
        New Data Point
                |
                v
      Calculate Distances
                |
                v
       Sort the Distances
                |
                v
       Select K Neighbors
                |
                v
       Voting / Averaging
                |
                v
          Prediction
```

### 🧠 Easy Example

Suppose the nearest neighbors of a new data point are:

| Neighbor | Class |
|---|---|
| Neighbor 1 | Apple |
| Neighbor 2 | Orange |
| Neighbor 3 | Apple |
| Neighbor 4 | Apple |
| Neighbor 5 | Orange |

If K = 5:

- Apple = 3 votes.
- Orange = 2 votes.

**Prediction = Apple**

KNN classification uses majority voting.

---

## 🔢 4. What is K in KNN?

**K represents the number of nearest neighbors used to make a prediction.**

For example:

- K = 1 → Consider the closest one point.
- K = 3 → Consider the closest three points.
- K = 5 → Consider the closest five points.
- K = 7 → Consider the closest seven points.

### 📊 Effect of Different K Values

| K Value | Behavior | Possible Problem |
|---|---|---|
| K = 1 | Uses only the closest point | Sensitive to noise; may overfit |
| Small K | Follows local patterns closely | High variance |
| Medium K | Considers more neighbors | Often a useful starting point |
| Large K | Considers many neighbors | May underfit |
| Very Large K | Prediction influenced by much of the dataset | Can ignore local patterns |

### 🎯 Bias and Variance

- Small K → Usually low bias and high variance.
- Large K → Usually higher bias and lower variance.

**Important:** There is no universally best K value. Choose K using validation or cross-validation.

### 💡 Memory Trick

- Small K = Small neighborhood.
- Large K = Large neighborhood.
- K too small = Sensitive.
- K too large = Too generalized.

### ⚠️ Is Odd K Always Better?

Not necessarily.

An odd K can reduce voting ties in binary classification, but it does not guarantee that ties will never occur, especially with multiple classes.

---

## 📐 5. Distance Metrics in KNN

Distance metrics measure how close two data points are.

### 5.1 Euclidean Distance

**Euclidean distance measures the straight-line distance between two points.**

Formula:

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

For two-dimensional points:

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

Example:

Point A = (2, 3)

Point B = (5, 7)

\[
d=\sqrt{(5-2)^2+(7-3)^2}
\]

\[
d=\sqrt{3^2+4^2}
\]

\[
d=\sqrt{9+16}=\sqrt{25}
\]

\[
\boxed{d=5}
\]

### 5.2 Manhattan Distance

**Manhattan distance calculates the sum of absolute differences between coordinates.**

Formula:

\[
d(x,y)=\sum_{i=1}^{n}|x_i-y_i|
\]

Example:

A = (2, 3)

B = (5, 7)

\[
d=|5-2|+|7-3|
\]

\[
d=3+4
\]

\[
\boxed{d=7}
\]

### 5.3 Minkowski Distance

Minkowski distance is a generalized distance formula.

\[
d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
\]

Where:

- p = 1 → Manhattan distance.
- p = 2 → Euclidean distance.

### 5.4 Hamming Distance

Hamming distance counts the number of positions where two categorical or binary vectors differ.

Example:

```text
A = 1 0 1 1
B = 1 1 0 1
```

Different positions = 2

Hamming distance = 2.

### 📊 Distance Comparison

| Metric | Meaning | Common Use |
|---|---|---|
| Euclidean | Straight-line distance | Continuous numerical data |
| Manhattan | Sum of absolute differences | Grid-like movement and numerical data |
| Minkowski | Generalized distance | Flexible distance calculation |
| Hamming | Counts differing positions | Binary or categorical vectors |

---

## 🔢 6. Manual KNN Calculation

Let's solve a complete classification problem.

### Given Dataset

| Point | X | Y | Class |
|---|---:|---:|---|
| A | 1 | 1 | Red |
| B | 2 | 2 | Red |
| C | 3 | 1 | Red |
| D | 6 | 5 | Blue |
| E | 7 | 7 | Blue |

New data point:

\[
Q=(4,3)
\]

Select:

\[
K=3
\]

### Step 1: Calculate Euclidean Distances

Formula:

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

Distance from Q to A:

\[
d(Q,A)=\sqrt{(4-1)^2+(3-1)^2}
\]

\[
=\sqrt{9+4}=\sqrt{13}=3.606
\]

Distance from Q to B:

\[
d(Q,B)=\sqrt{(4-2)^2+(3-2)^2}
\]

\[
=\sqrt{4+1}=\sqrt{5}=2.236
\]

Distance from Q to C:

\[
d(Q,C)=\sqrt{(4-3)^2+(3-1)^2}
\]

\[
=\sqrt{1+4}=\sqrt{5}=2.236
\]

Distance from Q to D:

\[
d(Q,D)=\sqrt{(4-6)^2+(3-5)^2}
\]

\[
=\sqrt{4+4}=\sqrt{8}=2.828
\]

Distance from Q to E:

\[
d(Q,E)=\sqrt{(4-7)^2+(3-7)^2}
\]

\[
=\sqrt{9+16}=\sqrt{25}=5
\]

### Step 2: Sort Distances

| Point | Distance | Class |
|---|---:|---|
| B | 2.236 | Red |
| C | 2.236 | Red |
| D | 2.828 | Blue |
| A | 3.606 | Red |
| E | 5.000 | Blue |

### Step 3: Select K = 3

The three nearest neighbors are:

- B → Red
- C → Red
- D → Blue

### Step 4: Majority Voting

| Class | Votes |
|---|---:|
| Red | 2 |
| Blue | 1 |

\[
\boxed{\text{Prediction = Red}}
\]

**Final Answer:** The new data point Q belongs to the Red class.

---

## 📏 7. Why is Feature Scaling Important?

Suppose a dataset contains:

| Feature | Values |
|---|---|
| Age | 18–60 |
| Salary | 20,000–100,000 |

Salary has much larger numerical values than age.

Distance calculations may become dominated by salary.

As a result, age may have very little influence on the calculated distance.

**Feature scaling brings numerical features to comparable scales.**

### 7.1 Standardization

Formula:

\[
z=\frac{x-\mu}{\sigma}
\]

Where:

- x = Original value.
- μ = Mean.
- σ = Standard deviation.
- z = Standardized value.

### 7.2 Min-Max Normalization

Formula:

\[
X_{scaled}=\frac{X-X_{min}}{X_{max}-X_{min}}
\]

This usually transforms values into the range 0 to 1.

### 📊 StandardScaler vs MinMaxScaler

| StandardScaler | MinMaxScaler |
|---|---|
| Uses mean and standard deviation | Uses minimum and maximum |
| Mean becomes approximately 0 | Minimum becomes 0 |
| Standard deviation becomes approximately 1 | Maximum becomes 1 |
| Does not restrict values to 0–1 | Usually scales values to 0–1 |

### ⚠️ Important Rule

Fit the scaler only on the training data.

Use a Scikit-learn Pipeline to prevent data leakage.

---

## 🧠 8. KNN Classification vs KNN Regression

KNN can solve two types of problems.

### 8.1 KNN Classification

Predicts a category using majority voting.

Example:

- Red
- Red
- Blue

Prediction = Red.

Formula:

\[
\hat{y}=\operatorname{mode}(y_1,y_2,\ldots,y_K)
\]

### 8.2 KNN Regression

Predicts a numerical value by averaging the target values of the nearest neighbors.

Example:

| Neighbor | House Price |
|---|---:|
| 1 | 20 Lakhs |
| 2 | 25 Lakhs |
| 3 | 30 Lakhs |

\[
\hat{y}=\frac{20+25+30}{3}
\]

\[
\boxed{\hat{y}=25\text{ Lakhs}}
\]

Formula:

\[
\hat{y}=\frac{1}{K}\sum_{i=1}^{K}y_i
\]

This is the uniform-weight version of KNN regression.

### 📊 Difference

| KNN Classification | KNN Regression |
|---|---|
| Predicts categories | Predicts numbers |
| Uses majority voting | Uses averaging |
| Example: Apple or Orange | Example: House price |
| `KNeighborsClassifier` | `KNeighborsRegressor` |

---

## 💻 9. KNN Implementation from Scratch Using NumPy

Let's implement a simple KNN classifier without Scikit-learn.

### Code

```python
import numpy as np

# Training data
X_train = np.array([
    [1, 1],
    [2, 2],
    [3, 1],
    [6, 5],
    [7, 7]
])

y_train = np.array([
    "Red",
    "Red",
    "Red",
    "Blue",
    "Blue"
])

# New data point
new_point = np.array([4, 3])

# Select K
k = 3

# Calculate Euclidean distances
distances = np.sqrt(
    np.sum((X_train - new_point) ** 2, axis=1)
)

# Get indices of K nearest neighbors
nearest_indices = np.argsort(distances)[:k]

# Get neighbor labels
nearest_labels = y_train[nearest_indices]

# Majority voting
classes, counts = np.unique(
    nearest_labels,
    return_counts=True
)

prediction = classes[np.argmax(counts)]

print("Distances:", distances)
print("Nearest labels:", nearest_labels)
print("Prediction:", prediction)
```

### Expected Output

```text
Distances: [3.60555128 2.23606798 2.23606798 2.82842712 5.        ]

Nearest labels: ['Red' 'Red' 'Blue']

Prediction: Red
```

### 🔍 Code Explanation

| Code | Explanation |
|---|---|
| `np.array()` | Creates the training data. |
| `new_point` | Stores the new data point. |
| `np.sqrt()` | Calculates square roots. |
| `np.sum()` | Adds squared coordinate differences. |
| `axis=1` | Calculates distance row by row. |
| `np.argsort()` | Returns indices sorted by distance. |
| `[:k]` | Selects the K nearest neighbors. |
| `np.unique()` | Finds unique classes and their counts. |
| `np.argmax()` | Selects the class with the most votes. |

**Note:** This beginner implementation uses uniform voting and does not include advanced tie-breaking or distance weighting.

---

## 💻 10. KNN Using Scikit-learn – Iris Dataset

Now let's build a practical Machine Learning model.

### Step 1: Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
```

### Step 2: Load Dataset

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)
print("Target Classes:", iris.target_names)
```

Expected output:

```text
Dataset Shape: (150, 4)
Target Classes: ['setosa' 'versicolor' 'virginica']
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

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
```

Expected output:

```text
Training Data: (120, 4)
Testing Data: (30, 4)
```

### Step 4: Create KNN Pipeline

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
```

**Why Pipeline?**

- StandardScaler scales the features.
- KNeighborsClassifier performs classification.
- The scaler is fitted only on training data.
- Test data is transformed using the training scaler.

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

**Important:** Exact metric values depend on the dataset split, K value, and model settings. Run the code to obtain your actual results.

---

## ⚙️ 11. Important KNN Hyperparameters

Hyperparameters control how the KNN model behaves.

| Parameter | Meaning |
|---|---|
| `n_neighbors` | Number of neighbors (K). |
| `weights` | How neighbors contribute to prediction. |
| `metric` | Distance metric. |
| `p` | Minkowski distance power. |
| `algorithm` | Neighbor-search algorithm. |

### 11.1 Weights

**Uniform Weights**

```python
KNeighborsClassifier(
    n_neighbors=5,
    weights="uniform"
)
```

All selected neighbors have equal voting weight.

**Distance Weights**

```python
KNeighborsClassifier(
    n_neighbors=5,
    weights="distance"
)
```

Closer neighbors receive more influence than farther neighbors.

### 11.2 Distance Parameters

```python
# Euclidean distance
KNeighborsClassifier(
    n_neighbors=5,
    metric="minkowski",
    p=2
)

# Manhattan distance
KNeighborsClassifier(
    n_neighbors=5,
    metric="minkowski",
    p=1
)
```

---

## 🎯 12. How to Select the Best K Value?

Do not select K randomly.

Try multiple K values and compare their validation performance.

### Example: Manual K Tuning

```python
from sklearn.model_selection import cross_val_score

k_values = range(1, 21)

scores = []

for k in k_values:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    score = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    ).mean()

    scores.append(score)

best_k = list(k_values)[np.argmax(scores)]

print("Best K:", best_k)
print("Best CV Accuracy:", max(scores))
```

### 📊 Visualize K Values

```python
plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    scores,
    marker="o"
)

plt.xlabel("K Value")
plt.ylabel("Cross-Validation Accuracy")
plt.title("KNN: Selecting the Best K")

plt.xticks(list(k_values))
plt.grid(True)

plt.show()
```

### Important Rules

- Use training data for model fitting.
- Use cross-validation to compare K values.
- Keep the test dataset separate until final evaluation.
- Choose K based on validation performance, not training accuracy alone.

---

## ⚡ 13. Advantages of KNN

1. Easy to understand.
2. Simple to implement.
3. No complex training process.
4. Supports classification and regression.
5. Can model nonlinear decision boundaries.
6. Can work well on small datasets.

## ⚠️ 14. Disadvantages of KNN

1. Prediction can be slow for large datasets.
2. Requires storing training data.
3. Sensitive to feature scaling.
4. Sensitive to noise and irrelevant features.
5. Performance can degrade in high-dimensional datasets.
6. Selecting the right K can be difficult.
7. Class imbalance can affect majority voting.

### 🧠 Computational Complexity

Let:

- n = Number of training samples.
- d = Number of features.

For a basic brute-force implementation:

| Operation | Approximate Complexity |
|---|---|
| Store training data | O(nd) memory |
| Calculate distances for one query | O(nd) |
| Sort all distances | O(n log n) |
| Select nearest neighbors | Depends on selection method |

KNN has little traditional training computation, but prediction can be expensive because distances must be calculated against stored examples.

Scikit-learn also supports alternative neighbor-search methods such as KD-tree and Ball-tree.

---

## ⚠️ 15. Common Mistakes in KNN

| Mistake | Correct Approach |
|---|---|
| Not scaling features | Use StandardScaler or MinMaxScaler. |
| Choosing K randomly | Use cross-validation. |
| Using the test set to tune K | Tune using training data and validation. |
| Ignoring irrelevant features | Select useful features. |
| Using K = 1 without validation | Compare different K values. |
| Ignoring class imbalance | Consider suitable metrics and distance weighting. |
| Scaling before splitting the data | Split first; fit scaling inside a Pipeline. |
| Using unsuitable distances for categorical data | Encode appropriately and select a suitable distance metric. |

### 🚨 Curse of Dimensionality

As the number of features increases, data points become increasingly sparse in high-dimensional space.

This can make the concept of nearest neighbors less useful because distances become less informative.

**Solution:** Feature selection, dimensionality reduction, and appropriate preprocessing may help.

---

## 🎤 16. Interview Questions and Answers

**Q1. What is KNN?**

KNN is a supervised Machine Learning algorithm that predicts a new data point using its K nearest training examples.

**Q2. Is KNN supervised or unsupervised?**

KNN is a supervised learning algorithm.

**Q3. What is K?**

K is the number of nearest neighbors considered during prediction.

**Q4. Why is feature scaling important in KNN?**

Because KNN uses distance calculations, features with larger numerical ranges can dominate the distance.

**Q5. What is Euclidean distance?**

It is the straight-line distance between two points.

**Q6. What happens when K is very small?**

The model may become sensitive to noise and overfit.

**Q7. What happens when K is very large?**

The model may become too generalized and underfit.

**Q8. Can KNN perform regression?**

Yes. KNN regression predicts a numerical value using the target values of nearby points.

**Q9. Is KNN a parametric algorithm?**

No. KNN is non-parametric.

**Q10. Why is KNN called a lazy learner?**

Because it does not build a traditional fitted model during training. It stores examples and performs most of its computation during prediction.

**Q11. What is the curse of dimensionality?**

It refers to problems that arise when data has many dimensions, making distance-based comparisons less informative.

**Q12. What is the difference between uniform and distance weights?**

Uniform weights treat all selected neighbors equally, while distance weights give closer neighbors more influence.

---

## ✍️ 17. Practice Questions

### Beginner Level

1. Define KNN.
2. What is the meaning of K?
3. Is KNN supervised or unsupervised?
4. What is Euclidean distance?
5. Why is scaling important?

### Intermediate Level

6. Calculate Euclidean distance between A(2, 3) and B(5, 7).
7. Explain how majority voting works.
8. Explain the difference between KNN classification and regression.
9. What happens when K increases?
10. Explain the difference between Manhattan and Euclidean distance.

### Advanced Level

11. Explain the curse of dimensionality.
12. How can cross-validation help select K?
13. Explain uniform and distance weighting.
14. Why should preprocessing be placed inside a Pipeline?
15. Discuss KNN's prediction-time complexity.

---

## 🚀 18. Mini Project: Iris Flower Classification Using KNN

### 🎯 Project Goal

Build a Machine Learning model that predicts the Iris flower species using its