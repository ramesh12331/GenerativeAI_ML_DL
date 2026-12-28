# 📘 Chapter 12 – KNN Final Revision Sheet

## 1. KNN – Quick Concepts

| Concept | Simple Meaning | Memory Trick |
|---|---|---|
| KNN | Predicts using nearest data points | Nearby friends |
| Supervised Learning | Learns from labeled data | Input + Answer |
| K | Number of nearest neighbors | Number of friends |
| Non-parametric | No fixed mathematical form assumed | Flexible |
| Instance-based | Uses stored training examples | Remember examples |
| Lazy Learner | Most computation happens during prediction | Store now, calculate later |
| Classification | Predicts categories | Apple / Orange |
| Regression | Predicts numerical values | House price |

## 2. How KNN Works

| Step | Action |
|---|---|
| 1 | Store training data |
| 2 | Select K |
| 3 | Receive new data point |
| 4 | Calculate distances |
| 5 | Sort distances |
| 6 | Select K nearest neighbors |
| 7 | Vote or average |
| 8 | Predict output |

**Memory Trick:** Store → Select K → Distance → Sort → Neighbors → Predict.

## 3. Understanding K

| K Value | Behavior | Problem |
|---|---|---|
| K = 1 | One nearest neighbor | Can overfit |
| Small K | Sensitive to nearby points | High variance |
| Medium K | Considers more neighbors | Useful starting point |
| Large K | Considers more points | Can underfit |
| Very Large K | Too generalized | Ignores local patterns |

### Bias and Variance

| Small K | Large K |
|---|---|
| Low bias | Higher bias |
| High variance | Lower variance |
| Sensitive to noise | More generalized |
| Can overfit | Can underfit |

**Remember:**
- Small K = Sensitive.
- Large K = Generalized.
- Best K = Cross-validation.

## 4. Distance Metrics – Important Formulas

### Euclidean Distance

```text
d = sqrt(sum((xi - yi)^2))
```

Meaning: Straight-line distance.

Example:

```text
A = (2, 3)
B = (5, 7)

d = sqrt((5-2)^2 + (7-3)^2)
  = sqrt(9 + 16)
  = sqrt(25)
  = 5
```

### Manhattan Distance

```text
d = sum(|xi - yi|)
```

Example:

```text
A = (2, 3)
B = (5, 7)

d = |5-2| + |7-3|
  = 3 + 4
  = 7
```

### Minkowski Distance

```text
d = (sum(|xi - yi|^p))^(1/p)
```

| p Value | Distance |
|---|---|
| p = 1 | Manhattan |
| p = 2 | Euclidean |

### Hamming Distance

Counts the number of positions that differ.

```text
A = 1 0 1 1
B = 1 1 0 1

Different positions = 2
```

### Distance Comparison

| Metric | Memory Trick | Common Use |
|---|---|---|
| Euclidean | Straight line | Numerical data |
| Manhattan | City blocks | Grid-like distance |
| Minkowski | General formula | Flexible distance |
| Hamming | Count differences | Binary / categorical vectors |

## 5. Manual KNN Calculation – Final Answer

Given:

| Point | X | Y | Class |
|---|---:|---:|---|
| A | 1 | 1 | Red |
| B | 2 | 2 | Red |
| C | 3 | 1 | Red |
| D | 6 | 5 | Blue |
| E | 7 | 7 | Blue |

New point:

```text
Q = (4, 3)
K = 3
```

### Distance Results

| Point | Distance | Class |
|---|---:|---|
| B | 2.236 | Red |
| C | 2.236 | Red |
| D | 2.828 | Blue |
| A | 3.606 | Red |
| E | 5.000 | Blue |

Three nearest neighbors:

- B = Red
- C = Red
- D = Blue

| Class | Votes |
|---|---:|
| Red | 2 |
| Blue | 1 |

**Final Prediction = Red**

**Memory Trick:** Majority votes win.

## 6. Feature Scaling

**Definition:** Feature scaling brings numerical features to comparable ranges.

### Standardization

```text
z = (x - mean) / standard_deviation
```

| Symbol | Meaning |
|---|---|
| x | Original value |
| Mean | Average |
| Standard deviation | Measure of spread |
| z | Standardized value |

### Min-Max Normalization

```text
X_scaled = (X - X_min) / (X_max - X_min)
```

Usually transforms values into the range 0 to 1.

### Comparison

| StandardScaler | MinMaxScaler |
|---|---|
| Uses mean and standard deviation | Uses minimum and maximum |
| Mean ≈ 0 | Minimum = 0 |
| Standard deviation ≈ 1 | Maximum = 1 |
| Values not restricted to 0–1 | Usually 0–1 |

**Important Rule:** Split data first. Fit the scaler only on training data. Use a Pipeline to avoid data leakage.

## 7. KNN Classification vs Regression

| KNN Classification | KNN Regression |
|---|---|
| Predicts categories | Predicts numerical values |
| Majority voting | Averaging |
| Apple / Orange | House price |
| `KNeighborsClassifier` | `KNeighborsRegressor` |

### Classification Formula

```text
Predicted class = mode(y1, y2, ..., yK)
```

### Regression Formula

```text
Predicted value = (1/K) * sum(yi)
```

**Memory Trick:**
- Classification = Majority.
- Regression = Average.

## 8. Important Python Functions

| Function / Class | Purpose |
|---|---|
| `np.sqrt()` | Square root |
| `np.sum()` | Sum values |
| `np.argsort()` | Sort indices |
| `np.unique()` | Find unique values |
| `np.argmax()` | Index of maximum value |
| `StandardScaler()` | Standardization |
| `MinMaxScaler()` | Normalization |
| `train_test_split()` | Split dataset |
| `Pipeline()` | Combine preprocessing and model |
| `KNeighborsClassifier()` | KNN classification |
| `KNeighborsRegressor()` | KNN regression |
| `cross_val_score()` | Cross-validation |
| `accuracy_score()` | Calculate accuracy |
| `classification_report()` | Classification metrics |
| `confusion_matrix()` | Confusion matrix |

## 9. Important KNN Hyperparameters

| Parameter | Meaning |
|---|---|
| `n_neighbors` | Number of neighbors (K) |
| `weights` | Neighbor contribution |
| `metric` | Distance metric |
| `p` | Minkowski power |
| `algorithm` | Neighbor-search method |

### Uniform vs Distance Weights

| Uniform | Distance |
|---|---|
| All neighbors have equal weight | Closer neighbors have more influence |
| Equal voting | Distance-based voting |

### Distance Parameters

```python
# Euclidean
KNeighborsClassifier(metric="minkowski", p=2)

# Manhattan
KNeighborsClassifier(metric="minkowski", p=1)
```

## 10. How to Select Best K?

1. Try multiple K values.
2. Use cross-validation.
3. Compare validation scores.
4. Choose the best-performing K.
5. Evaluate once on the untouched test set.

**Important:** Never repeatedly tune K using test-set performance.

## 11. Advantages vs Disadvantages

| Advantages | Disadvantages |
|---|---|
| Easy to understand | Prediction can be slow |
| Simple implementation | Stores training data |
| No complex training process | Sensitive to feature scaling |
| Classification and regression | Sensitive to noise |
| Can model nonlinear boundaries | High-dimensional data can be difficult |
| Useful on small datasets | K selection can be difficult |

## 12. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Not scaling features | Use a scaler |
| Choosing K randomly | Use cross-validation |
| Tuning with test data | Use validation |
| Ignoring irrelevant features | Feature selection |
| Using K = 1 without validation | Compare K values |
| Scaling before splitting | Split first, then fit scaler |
| Ignoring class imbalance | Consider suitable metrics |

## 13. Curse of Dimensionality

**Definition:** As the number of features increases, data points become sparse and distance comparisons can become less informative.

Possible solutions:

- Feature selection.
- Dimensionality reduction.
- Remove irrelevant features.
- Appropriate preprocessing.

**Memory Trick:** Too many features = Less useful distances.

## 14. Computational Complexity

Let:

- n = Number of training samples.
- d = Number of features.

| Operation | Complexity |
|---|---|
| Store training data | O(nd) memory |
| Calculate distances for one query | O(nd) |
| Sort all distances | O(n log n) |

**Remember:** KNN has little traditional training computation, but prediction can be expensive.

## 15. Interview Quick Answers

| Question | Short Answer |
|---|---|
| What is KNN? | Supervised algorithm using nearest examples |
| What is K? | Number of neighbors |
| Is KNN supervised? | Yes |
| Is KNN parametric? | No, non-parametric |
| Why lazy learner? | Most calculation happens during prediction |
| Why scaling? | Distance-based algorithm |
| What is Euclidean distance? | Straight-line distance |
| What is Manhattan distance? | Sum of absolute differences |
| What happens with small K? | Can overfit |
| What happens with large K? | Can underfit |
| Can KNN do regression? | Yes |
| How to select K? | Cross-validation |
| What is the curse of dimensionality? | Distances become less informative in high dimensions |
| Uniform weights? | Equal neighbor influence |
| Distance weights? | Closer neighbors have more influence |

## 16. Last-Minute Memory Tricks

| Remember This | Meaning |
|---|---|
| KNN = Nearby friends | Find nearest examples |
| K = Number of friends | Number of neighbors |
| Classification = Majority | Most votes win |
| Regression = Average | Average target values |
| Euclidean = Straight line | Direct distance |
| Manhattan = City blocks | Absolute differences |
| Small K = Sensitive | Can overfit |
| Large K = Generalized | Can underfit |
| Scaling = Equalize ranges | Prevent feature dominance |
| Lazy learner = Store now | Calculate during prediction |
| Pipeline = Safe preprocessing | Avoid leakage |
| Cross-validation = Test K choices | Select suitable K |

## ⭐ Five Most Important Takeaways

1. KNN is a supervised, non-parametric, instance-based algorithm.
2. K represents the number of nearest neighbors.
3. Classification uses majority voting; regression uses averaging.
4. Feature scaling is important because KNN relies on distance calculations.
5. Select K using cross-validation and keep the test data untouched until final evaluation.

## ✅ Self-Assessment Checklist

- [ ] I can explain KNN in simple words.
- [ ] I can calculate Euclidean distance.
- [ ] I can calculate Manhattan distance.
- [ ] I understand K values and bias-variance.
- [ ] I can explain feature scaling.
- [ ] I can differentiate classification and regression.
- [ ] I can implement KNN using NumPy.
- [ ] I can implement KNN using Scikit-learn.
- [ ] I can select K using cross-validation.
- [ ] I can explain the curse of dimensionality.

---

**🎓 Chapter 12 Complete – K-Nearest Neighbors (KNN)**