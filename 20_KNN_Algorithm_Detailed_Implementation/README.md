
# 📘 Chapter 20: KNN Algorithm – Detailed Implementation

## 🎯 Learning Objectives

After completing this chapter, you will understand:

- How KNN works internally.
- How to calculate distances manually.
- Euclidean Distance.
- Manhattan Distance.
- Minkowski Distance.
- Hamming Distance.
- How to choose the best K value.
- What happens when K is too small or too large.
- Weighted KNN.
- The importance of Feature Scaling.
- KNN classification and regression.
- How to implement KNN from scratch using NumPy.
- How to implement KNN using Scikit-learn.
- How to tune KNN using GridSearchCV.

---

## 1. 🤖 What is K-Nearest Neighbors?

**K-Nearest Neighbors (KNN)** is a supervised Machine Learning algorithm used for both classification and regression.

KNN predicts the output of a new data point by looking at its K closest training data points.

It uses distance calculations to identify nearby samples.

### Simple Example

Imagine you want to identify whether a fruit is an Apple or an Orange.

You have two features:

- Weight.
- Size.

A new fruit arrives.

KNN checks the closest known fruits and uses their labels to predict the new fruit's class.

### How KNN Works

1. Store the training dataset.
2. Choose a value for K.
3. Calculate the distance between the new point and training points.
4. Sort the distances.
5. Select the K nearest neighbors.
6. Use majority voting for classification.
7. Use averaging for regression.

### KNN Workflow

```text id="b4a71p"
Training Dataset
       |
       v
Choose K Value
       |
       v
Receive New Data Point
       |
       v
Calculate Distances
       |
       v
Sort Distances
       |
       v
Select K Nearest Neighbors
       |
       v
Classification: Majority Vote
Regression: Average
       |
       v
Final Prediction
```

---

## 2. 🧠 Why is KNN Called a Lazy Learning Algorithm?

KNN is called a **Lazy Learning Algorithm** because it does not build a traditional predictive model during training.

Instead, it stores the training data and performs most calculations when a new prediction is requested.

### Characteristics

- No traditional model-fitting process.
- Stores training samples.
- Prediction requires distance calculations.
- Training is usually fast.
- Prediction can be slow for large datasets.

### Instance-Based Learning

KNN is also called Instance-Based Learning because it uses stored training examples to make predictions.

---

## 3. 🎯 Understanding K Value

K represents the number of nearest neighbors used for prediction.

Example:

Suppose K = 3.

The algorithm selects the three closest data points.

If their labels are:

```text id="55e82f"
Apple
Apple
Orange
```

Majority voting gives:

```text id="a8fd6e"
Prediction = Apple
```

### What Happens When K Changes?

| K Value | General Effect |
|---|---|
| K = 1 | Highly sensitive to individual samples |
| Small K | More flexible decision boundary |
| Large K | Smoother decision boundary |
| Very Large K | May underfit |

### Small K

Advantages:

- Can capture local patterns.
- More flexible.

Disadvantages:

- Sensitive to noise.
- Can overfit.

### Large K

Advantages:

- Less sensitive to individual noisy samples.
- Smoother predictions.

Disadvantages:

- Can ignore local patterns.
- May underfit.

**Memory Trick:**

- Small K = More flexible, higher variance.
- Large K = Smoother, potentially higher bias.

---

## 4. 📐 Distance Metrics in KNN

Distance metrics measure how far two data points are from each other.

KNN uses distances to identify nearest neighbors.

Important distance metrics include:

1. Euclidean Distance.
2. Manhattan Distance.
3. Minkowski Distance.
4. Hamming Distance.

---

## 5. 📏 Euclidean Distance

Euclidean Distance is the straight-line distance between two points.

It is commonly used in KNN.

### Formula for 2D

$$
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
$$

### Formula for Multiple Dimensions

$$
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

### Example

Consider two points:

A = (2, 3)

B = (5, 7)

Step 1: Calculate differences.

$$5-2=3$$

$$7-3=4$$

Step 2: Square the differences.

$$3^2=9$$

$$4^2=16$$

Step 3: Add them.

$$9+16=25$$

Step 4: Take the square root.

$$d=\sqrt{25}=5$$

<badge color="success">Final Answer: 5</badge>

---

## 6. 🚶 Manhattan Distance

Manhattan Distance measures the total distance travelled along coordinate axes.

It is also called City Block Distance or Taxicab Distance.

### Formula

$$
d(x,y)=\sum_{i=1}^{n}|x_i-y_i|
$$

### Example

A = (2, 3)

B = (5, 7)

Step 1: Calculate absolute differences.

$$|5-2|=3$$

$$|7-3|=4$$

Step 2: Add them.

$$d=3+4=7$$

<badge color="success">Final Answer: 7</badge>

### Difference from Euclidean Distance

| Euclidean | Manhattan |
|---|---|
| Straight-line distance | Axis-aligned distance |
| Uses squared differences | Uses absolute differences |
| Uses square root | No square root |
| Common in geometric spaces | Useful for grid-like movement |

---

## 7. 📐 Minkowski Distance

Minkowski Distance is a generalized distance metric.

It includes Euclidean and Manhattan distances as special cases.

### Formula

$$
d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
$$

Where:

- `x`, `y` = Two data points.
- `p` = Distance order.
- `n` = Number of dimensions.

### Important Values of P

| P Value | Distance |
|---:|---|
| 1 | Manhattan Distance |
| 2 | Euclidean Distance |
| 3 | Minkowski Distance with p = 3 |

### Example

A = (2, 3)

B = (5, 7)

For p = 3:

$$
d=(|5-2|^3+|7-3|^3)^{1/3}
$$

$$d=(3^3+4^3)^{1/3}$$

$$d=(27+64)^{1/3}$$

$$d=\sqrt[3]{91}\approx4.50$$

---

## 8. 🔤 Hamming Distance

Hamming Distance measures the number of positions where two equal-length strings or categorical sequences differ.

### Example

```text id="yq1w1m"
A = 10110
B = 10011
```

Compare each position:

| Position | A | B | Different? |
|---:|---:|---:|---|
| 1 | 1 | 1 | No |
| 2 | 0 | 0 | No |
| 3 | 1 | 0 | Yes |
| 4 | 1 | 1 | No |
| 5 | 0 | 1 | Yes |

Total differences:

$$d=2$$

Hamming Distance = 2.

**Note:** Standard Scikit-learn KNeighborsClassifier does not expose Hamming Distance as one of its usual named metric choices in the same way as Euclidean and Manhattan. It can be used through compatible custom distance configurations where appropriate.

---

## 9. 🧮 Compare Distance Metrics Manually

Consider:

A = (1, 2)

B = (4, 6)

| Distance | Calculation | Result |
|---|---|---:|
| Euclidean | √(3² + 4²) | 5 |
| Manhattan | 3 + 4 | 7 |
| Minkowski p=3 | (3³ + 4³)^(1/3) | 4.50 |

Different metrics can produce different neighbor rankings.

Therefore, selecting a suitable metric is important.

---

## 10. ⚠️ Why Feature Scaling Is Important in KNN

KNN is distance-based.

Features with large numerical ranges can dominate distance calculations.

### Example

| Person | Age | Salary |
|---|---:|---:|
| A | 20 | 20000 |
| B | 25 | 50000 |
| C | 30 | 90000 |

Age ranges from 20 to 30.

Salary ranges from 20,000 to 90,000.

Without scaling, Salary may dominate the distance calculation.

### StandardScaler

Formula:

$$z=\frac{x-\mu}{\sigma}$$

Where:

- `x` = Original value.
- `μ` = Mean.
- `σ` = Standard Deviation.
- `z` = Standardized value.

### MinMaxScaler

Formula:

$$
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
$$

This transforms values into a specified range, usually 0 to 1.

**Important:** Fit the scaler only on training data. Use Pipeline to avoid data leakage.

---

## 11. 🎯 How to Choose the Best K?

Choosing K is important for KNN performance.

A common starting point is:

$$K=\sqrt{N}$$

Where `N` is the number of training samples.

This is only a heuristic, not a guaranteed best value.

### Elbow Method for KNN

1. Select a range of K values.
2. Train KNN for each K.
3. Calculate validation error.
4. Plot K against error.
5. Inspect how error changes.
6. Select a suitable K using validation or cross-validation.

### Python Code

```python id="vl2c2e"
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

k_values = range(1, 21)
accuracies = []

for k in k_values:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    accuracies.append(accuracy)

plt.plot(k_values, accuracies, marker="o")

plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy for Different K Values")

plt.xticks(list(k_values))
plt.show()
```

**Important:** This is a simple exploration using a test set. For final K selection, prefer cross-validation on training data and use the test set only once for final evaluation.

---

## 12. ⚖️ Weighted KNN

In normal KNN, all selected neighbors have equal voting importance.

In Weighted KNN, closer neighbors receive more importance.

### Example

Suppose K = 3.

| Neighbor | Class | Distance |
|---|---|---:|
| A | Apple | 1 |
| B | Orange | 2 |
| C | Orange | 5 |

Normal Voting:

- Apple = 1 vote.
- Orange = 2 votes.

Prediction = Orange.

In Weighted KNN, closer neighbors receive greater weight.

A common inverse-distance weighting idea is:

$$w_i=\frac{1}{d_i}$$

Where `dᵢ` is the distance to neighbor i.

Example:

| Neighbor | Class | Distance | Weight |
|---|---|---:|---:|
| A | Apple | 1 | 1.00 |
| B | Orange | 2 | 0.50 |
| C | Orange | 5 | 0.20 |

Weighted votes:

- Apple = 1.00.
- Orange = 0.70.

Prediction = Apple.

This illustrates how a closer neighbor can influence the result more strongly.

**Note:** Scikit-learn's `weights="distance"` uses inverse-distance weighting with implementation-specific handling of zero distances.

---

## 13. 💻 KNN Classification Using Scikit-learn

### Step 1: Import Libraries

```python id="75x2h7"
from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
```

### Step 2: Load Dataset

```python id="t64nrm"
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", X.shape)
print("Target:", y.shape)
```

Expected output:

```text id="0vux1m"
Features: (150, 4)
Target: (150,)
```

### Step 3: Split Dataset

```python id="u6sgjz"
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Create KNN Pipeline

```python id="30k1vc"
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean"
    ))
])
```

### Step 5: Train Model

```python id="d2z18c"
knn_model.fit(X_train, y_train)
```

### Step 6: Predict

```python id="x5e8af"
y_pred = knn_model.predict(X_test)
```

### Step 7: Evaluate

```python id="q78p7f"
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

---

## 14. 🧪 KNN from Scratch Using NumPy

Now we will implement KNN manually without using Scikit-learn's KNN estimator.

### Step 1: Import NumPy

```python id="p6mmq3"
import numpy as np
```

### Step 2: Create Dataset

```python id="r7o4fs"
X_train = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 7],
    [7, 8],
    [8, 8]
], dtype=float)

y_train = np.array([
    "A",
    "A",
    "A",
    "B",
    "B",
    "B"
])
```

### Step 3: Create Euclidean Distance Function

```python id="o2cs99"
def euclidean_distance(point1, point2):

    return np.sqrt(np.sum((point1 - point2) ** 2))
```

### Step 4: Create KNN Prediction Function

```python id="w1l1pr"
def knn_predict(X_train, y_train, new_point, k):

    distances = []

    for i in range(len(X_train)):

        distance = euclidean_distance(
            X_train[i],
            new_point
        )

        distances.append((distance, y_train[i]))

    distances.sort(key=lambda item: item[0])

    nearest_neighbors = distances[:k]

    labels = [label for distance, label in nearest_neighbors]

    values, counts = np.unique(labels, return_counts=True)

    prediction = values[np.argmax(counts)]

    return prediction
```

### Step 5: Predict New Data

```python id="cfv36s"
new_point = np.array([2, 2])

prediction = knn_predict(
    X_train,
    y_train,
    new_point,
    k=3
)

print("Predicted Class:", prediction)
```

Expected output:

```text id="3zh4e2"
Predicted Class: A
```

### Understanding the Code

- `euclidean_distance()` calculates the distance.
- The loop calculates distances from the new point to all training points.
- `sort()` arranges neighbors from nearest to farthest.
- `distances[:k]` selects the K nearest neighbors.
- `np.unique()` counts the class labels.
- `np.argmax()` selects the class with the highest count.

---

## 15. 📈 KNN Regression

KNN can also predict continuous numerical values.

In KNN Regression, the prediction is commonly the average target value of the K nearest neighbors.

### Formula

$$
\hat{y}=\frac{1}{K}\sum_{i=1}^{K}y_i
$$

### Example

Suppose K = 3 and the nearest house prices are:

```text id="5q3v8x"
100000
120000
140000
```

Prediction:

$$
\hat{y}=\frac{100000+120000+140000}{3}
$$

$$\hat{y}=120000$$

The predicted house price is 120000.

### Scikit-learn Implementation

```python id="h3cfm9"
from sklearn.datasets import make_regression

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsRegressor

from sklearn.pipeline import Pipeline

from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(
    n_samples=300,
    n_features=4,
    noise=15,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

knn_regressor = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(n_neighbors=5))
])

knn_regressor.fit(X_train, y_train)

y_pred = knn_regressor.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

---

## 16. 🎛️ Important KNN Hyperparameters

| Parameter | Meaning |
|---|---|
| `n_neighbors` | Number of nearest neighbors |
| `weights` | Uniform or distance-based voting |
| `algorithm` | Neighbor search algorithm |
| `leaf_size` | Leaf size for tree-based search |
| `metric` | Distance metric |
| `p` | Minkowski distance power |

### Common Algorithms

| Algorithm | Meaning |
|---|---|
| `auto` | Chooses an appropriate search algorithm |
| `ball_tree` | Uses Ball Tree |
| `kd_tree` | Uses KD Tree |
| `brute` | Calculates distances directly |

### Metric Examples

```python id="3m6j8f"
KNeighborsClassifier(metric="euclidean")
```

```python id="9t0ndf"
KNeighborsClassifier(metric="manhattan")
```

```python id="51cxbe"
KNeighborsClassifier(metric="minkowski", p=3)
```

---

## 17. 🔧 Hyperparameter Tuning Using GridSearchCV

GridSearchCV tests different parameter combinations using cross-validation.

```python id="a4y28x"
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 13],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
    "knn__p": [1, 2]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

print(
    "Test Accuracy:",
    accuracy_score(y_test, predictions)
)
```

**Note:** In the parameter grid, `p` controls Minkowski distance. It is directly relevant when using `metric="minkowski"`; it does not change Euclidean or Manhattan distance calculations in the same way.

For a cleaner search, you can separate parameter grids by metric.

---

## 18. ⏱️ Time and Space Complexity

Let:

- `N` = Number of training samples.
- `D` = Number of features.
- `K` = Number of neighbors.

### Training Complexity

KNN mainly stores the training data.

Typical storage and setup cost is approximately:

$$O(ND)$$

### Prediction Complexity

For a brute-force search, distance calculations cost approximately:

$$O(ND)$$

Sorting all distances can cost:

$$O(N\log N)$$

An implementation using partial selection can avoid a full sort.

### Space Complexity

Storing the training data requires:

$$O(ND)$$

### Important Point

KNN has low training cost but can have high prediction cost because it compares new samples against stored training data.

Actual performance depends on the search algorithm, feature count, dataset size, and data distribution.

---

## 19. ⚖️ KNN vs Other Algorithms

| Feature | KNN | Logistic Regression | Decision Tree |
|---|---|---|---|
| Learning Type | Supervised | Supervised | Supervised |
| Model Type | Instance-Based | Parametric | Tree-Based |
| Training | Mostly stores data | Learns coefficients | Learns decision rules |
| Prediction | Distance-based | Equation-based | Rule-based |
| Feature Scaling | Important | Often important | Usually not required |
| Interpretability | Moderate | Relatively high | High for small trees |
| Large Dataset | Prediction can be slow | Often efficient | Depends on tree size |

---

## 20. ⚠️ Common Mistakes in KNN

| Mistake | Correct Approach |
|---|---|
| Choosing K randomly | Validate different K values |
| Not scaling features | Use StandardScaler |
| Using an unsuitable metric | Compare distance metrics |
| Using very small K | Check noise and overfitting |
| Using very large K | Check underfitting |
| Ignoring class imbalance | Use suitable evaluation metrics |
| Fitting scaler on all data | Use Pipeline |
| Evaluating only training data | Use unseen test data |
| Using K larger than available samples | Keep K within training sample count |

---

## 21. 🧠 Advantages of KNN

1. Easy to understand and implement.
2. Supports classification and regression.
3. Does not require a complex training procedure.
4. Can model non-linear decision boundaries.
5. Supports multiple distance metrics.
6. Can be useful for smaller datasets.

## 22. ❌ Disadvantages of KNN

1. Prediction can be slow for large datasets.
2. Requires storing training data.
3. Sensitive to feature scaling.
4. Sensitive to irrelevant features.
5. Performance depends on K and distance metric.
6. Can struggle with high-dimensional data.
7. Can be affected by class imbalance.

---

## 23. 🎤 Interview Questions and Answers

**Q1. What is KNN?**

KNN is a supervised Machine Learning algorithm that predicts using the nearest training samples.

**Q2. Why is KNN called Lazy Learning?**

Because it stores the training data and performs most computations during prediction.

**Q3. What is K?**

K is the number of nearest neighbors used for prediction.

**Q4. What is Euclidean Distance?**

It is the straight-line distance between two points.

**Q5. What is Manhattan Distance?**

It measures distance by adding absolute coordinate differences.

**Q6. What is Minkowski Distance?**

It is a generalized distance metric that includes Manhattan and Euclidean distances.

**Q7. Why is Feature Scaling important in KNN?**

Because distance calculations can be dominated by features with larger numerical ranges.

**Q8. What happens when K is too small?**

The model may become sensitive to noise and overfit.

**Q9. What happens when K is too large?**

The model may become too smooth and underfit.

**Q10. What is Weighted KNN?**

A KNN method where closer neighbors receive greater importance.

**Q11. Can KNN be used for Regression?**

Yes. It can predict continuous values using neighbor averages or weighted averages.

**Q12. What is the main disadvantage of KNN?**

Prediction can be computationally expensive for large datasets.

---

## 24. 📝 Practice Questions

### Beginner Level

1. Define KNN.
2. Why is KNN called Lazy Learning?
3. What does K represent?
4. What is Euclidean Distance?
5. What is Manhattan Distance?
6. What is Weighted KNN?

### Intermediate Level

1. Calculate Euclidean Distance between (2, 3) and (5, 7).
2. Calculate Manhattan Distance between (2, 3) and (5, 7).
3. Explain Minkowski Distance.
4. What happens when K is too small?
5. Why is Feature Scaling necessary?
6. Explain KNN Regression.

### Advanced Level

1. Implement KNN from scratch using NumPy.
2. Compare Euclidean and Manhattan distance rankings.
3. Explain how GridSearchCV selects K.
4. Explain KNN time complexity.
5. How can you handle class imbalance in KNN?
6. Explain the curse of dimensionality and its effect on KNN.

---

## 25. 🚀 Mini Project: Customer Classification Using KNN

### Project Objective

Build a KNN model to classify customers into categories based on their features.

### Suggested Dataset

Use a suitable customer dataset with numerical features and a classification target.

### Project Workflow

```text id="bd4s7h"
Load Dataset
     |
     v
Explore Dataset
     |
     v
Handle Missing Values
     |
     v
Encode Categorical Features
     |
     v
Split Dataset
     |
     v
Scale Features
     |
     v
Train KNN Model
     |
     v
Choose Best K
     |
     v
Tune Hyperparameters
     |
     v
Evaluate Model
     |
     v
Final Conclusion
```

### Project Requirements

- Use Python.
- Use Pandas and NumPy.
- Perform Exploratory Data Analysis.
- Handle missing values.
- Encode categorical features if necessary.
- Apply StandardScaler.
- Implement KNN Classification.
- Compare Euclidean and Manhattan metrics.
- Test different K values.
- Use GridSearchCV.
- Evaluate with Accuracy, Precision, Recall, F1-score and Confusion Matrix.
- Document the observations in README.

---

## 26. ⚡ Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| KNN | Predicts using nearest neighbors |
| Lazy Learning | Stores data and predicts later |
| K | Number of neighbors |
| Euclidean | Straight-line distance |
| Manhattan | Absolute coordinate differences |
| Minkowski | Generalized distance |
| Hamming | Counts differing positions |
| Weighted KNN | Closer neighbors get more weight |
| Small K | More flexible, may overfit |
| Large K | Smoother, may underfit |
| StandardScaler | Standardizes features |
| MinMaxScaler | Scales features to a range |
| KNeighborsClassifier | Classification |
| KNeighborsRegressor | Regression |
| GridSearchCV | Hyperparameter tuning |

### Important Formulas

**Euclidean Distance:**

$$d=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}$$

**Manhattan Distance:**

$$d=\sum_{i=1}^{n}|x_i-y_i|$$

**Minkowski Distance:**

$$
d=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
$$

**Standardization:**

$$z=\frac{x-\mu}{\sigma}$$

**Min-Max Scaling:**

$$
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
$$

**KNN Regression:**

$$\hat{y}=\frac{1}{K}\sum_{i=1}^{K}y_i$$

**Initial K Heuristic:**

$$K\approx\sqrt{N}$$

---

## 27. 🧠 Memory Tricks

- **KNN** = Find nearby samples and predict.
- **K** = Number of neighbors.
- **Euclidean** = Straight line.
- **Manhattan** = City block movement.
- **Minkowski** = General distance formula.
- **Hamming** = Count differences.
- **Weighted KNN** = Closer points matter more.
- **Small K** = More sensitive.
- **Large K** = Smoother predictions.
- **Scaling** = Important for distance calculations.

### One-Line Summary

**KNN predicts a new data point using the labels or target values of its K nearest training samples, based on a selected distance metric.**

---

## 28. 📚 Official Learning Resources

1. [Scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
2. [KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
3. [KNeighborsRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
4. [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
5. [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

---

## 29. 🎯 Self-Assessment Checklist

- [ ] I understand KNN.
- [ ] I understand Lazy Learning.
- [ ] I can explain K values.
- [ ] I can calculate Euclidean Distance.
- [ ] I can calculate Manhattan Distance.
- [ ] I understand Minkowski Distance.
- [ ] I understand Hamming Distance.
- [ ] I understand Weighted KNN.
- [ ] I understand Feature Scaling.
- [ ] I can choose K using validation.
- [ ] I can implement KNN using Scikit-learn.
- [ ] I can implement KNN from scratch using NumPy.
- [ ] I can implement KNN Regression.
- [ ] I can tune KNN using GridSearchCV.
- [ ] I can explain KNN in an interview.

---

## ➡️ Next Chapter

**Chapter 21: Clustering**

Topics:

- What is Clustering?
- Supervised vs Unsupervised Learning.
- K-Means Clustering.
- Centroids.
- Euclidean Distance in Clustering.
- Elbow Method.
- Silhouette Score.
- Hierarchical Clustering.
- DBSCAN.
- Python Practical Implementation.

Type `NEXT README` to continue to Chapter 21.
