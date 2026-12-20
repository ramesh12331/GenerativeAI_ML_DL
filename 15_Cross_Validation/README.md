

# 🔄 Chapter 15: Cross Validation in Machine Learning

## 🎯 1. Learning Objectives

After completing this chapter, you will understand:

- What is Cross Validation?
- Why Cross Validation is important.
- Train-Test Split vs Cross Validation.
- K-Fold Cross Validation.
- Stratified K-Fold Cross Validation.
- Leave-One-Out Cross Validation.
- Repeated K-Fold Cross Validation.
- Time Series Cross Validation.
- How to implement Cross Validation using Scikit-learn.
- How to prevent Data Leakage.
- How to select the best Machine Learning model.

---

## 🧠 2. What is Cross Validation?

**Cross Validation** is a model evaluation technique used to estimate how well a Machine Learning model performs on unseen data.

It divides the available dataset into multiple training and validation portions.

The model is trained and evaluated multiple times using different portions of the dataset.

### 💡 Simple Definition

Cross Validation is a technique that evaluates a Machine Learning model using multiple different train-validation splits.

### 🌍 Real-Life Example

Imagine you have 100 students and want to evaluate their knowledge.

Instead of testing only one group, you divide students into multiple groups and conduct several tests.

Every group gets an opportunity to participate in validation.

This gives a more reliable understanding of overall performance.

---

## ❓ 3. Why Do We Need Cross Validation?

Suppose you train a model and get 95% accuracy.

Can you immediately conclude that your model is excellent?

Not necessarily.

Your result may depend on how the data was divided.

### Problems with a Single Train-Test Split

1. The selected test samples may be unusually easy.
2. The selected test samples may be unusually difficult.
3. A different random split may produce a different score.
4. A small dataset may not represent all patterns in one test set.

Cross Validation helps evaluate model performance across multiple splits.

### Benefits

- More reliable model evaluation.
- Better model comparison.
- Useful for hyperparameter tuning.
- Helps identify unstable model performance.
- Makes better use of limited training data.

---

## 📊 4. Train-Test Split vs Cross Validation

| Train-Test Split | Cross Validation |
|---|---|
| Usually one split | Multiple splits |
| One main evaluation | Multiple evaluation scores |
| Faster | More computationally expensive |
| Useful for final evaluation | Useful for model selection |
| Score depends on one split | Performance is examined across folds |

### Train-Test Split Example

Suppose we have 100 records.

- Training data = 80 records.
- Testing data = 20 records.

```text
Total Dataset: 100
       |
       v
  Train-Test Split
       |
   +---+---+
   |       |
 Train    Test
  80       20
```

### Important Difference

Cross Validation does not automatically replace the need for a final independent test set.

A good workflow is:

1. Keep a final test set separate.
2. Use Cross Validation on the remaining training data.
3. Select the model and tune hyperparameters.
4. Train the selected model using the full training portion.
5. Evaluate once on the untouched test set.

---

## 🔄 5. What is K-Fold Cross Validation?

K-Fold Cross Validation divides the dataset into K approximately equal-sized folds.

The model is trained K times.

In each iteration:

- One fold is used for validation.
- The remaining K−1 folds are used for training.

Every fold is used once for validation.

### Example: 5-Fold Cross Validation

Suppose we have 100 records.

For K = 5:

- Each fold contains approximately 20 records.
- Training uses approximately 80 records.
- Validation uses approximately 20 records.

### 📊 Visual Representation

```text
5-Fold Cross Validation

Iteration 1:
[Validation] [Train]      [Train]      [Train]      [Train]

Iteration 2:
[Train]      [Validation] [Train]      [Train]      [Train]

Iteration 3:
[Train]      [Train]      [Validation] [Train]      [Train]

Iteration 4:
[Train]      [Train]      [Train]      [Validation] [Train]

Iteration 5:
[Train]      [Train]      [Train]      [Train]      [Validation]
```

### K-Fold Workflow

1. Divide dataset into K folds.
2. Select the first fold for validation.
3. Train using the remaining folds.
4. Calculate the validation score.
5. Repeat for every fold.
6. Calculate the average score.

---

## 📐 6. Cross Validation Score Calculation

Suppose a 5-Fold Cross Validation produces these accuracy scores:

| Fold | Accuracy |
|---|---:|
| Fold 1 | 90% |
| Fold 2 | 92% |
| Fold 3 | 88% |
| Fold 4 | 94% |
| Fold 5 | 91% |

### Formula

$$
Mean\ CV\ Score =
\frac{\sum_{i=1}^{K} Score_i}{K}
$$

### Calculation

$$
Mean =
\frac{90+92+88+94+91}{5}
$$

$$
Mean = \frac{455}{5}
$$

$$
Mean = 91\%
$$

<badge color="success">Mean CV Accuracy = 91%</badge>

### Standard Deviation

Standard deviation helps understand how much the scores vary across folds.

Population standard deviation:

$$
\sigma =
\sqrt{
\frac{\sum_{i=1}^{K}(Score_i-\mu)^2}{K}
}
$$

Where:

- \(Score_i\) = Score of each fold.
- \(\mu\) = Mean score.
- \(K\) = Number of folds.

**Interpretation:**

- Higher mean score is generally desirable.
- Lower standard deviation suggests more consistent scores.
- Consider both performance and variability when comparing models.

---

## 🎯 7. Stratified K-Fold Cross Validation

### What is Stratified K-Fold?

Stratified K-Fold maintains approximately the same class proportions in every fold as in the original classification dataset.

It is especially useful for classification problems with imbalanced classes.

### Example Dataset

Suppose a dataset contains:

- 90 Pass samples.
- 10 Fail samples.

Total = 100.

A normal K-Fold split may create folds with different class proportions.

Stratified K-Fold tries to maintain the original class distribution in each fold.

### Example: 5 Folds

Each fold approximately contains:

- 18 Pass samples.
- 2 Fail samples.

### Comparison

| K-Fold | Stratified K-Fold |
|---|---|
| Divides data into K folds | Divides data into K folds |
| Does not explicitly preserve class proportions | Preserves approximate class proportions |
| General-purpose splitting | Particularly useful for classification |
| May create uneven class distributions | Helps maintain class balance |

**Remember:** Stratification is important when class proportions matter.

---

## 🔁 8. Repeated K-Fold Cross Validation

Repeated K-Fold performs K-Fold Cross Validation multiple times using different randomized splits.

Example:

- 5 Folds.
- 3 Repeats.

Total model evaluations:

$$
5 \times 3 = 15
$$

It helps examine model performance across more split configurations.

Use it when you want a more extensive estimate and can afford the additional computation.

---

## 🎯 9. Leave-One-Out Cross Validation (LOOCV)

LOOCV is a special type of Cross Validation.

If the dataset contains N samples:

- One sample is used for validation.
- The remaining N−1 samples are used for training.
- The process repeats N times.

### Example

Suppose we have 5 records.

| Iteration | Training Samples | Validation Sample |
|---|---:|---|
| 1 | 4 | Record 1 |
| 2 | 4 | Record 2 |
| 3 | 4 | Record 3 |
| 4 | 4 | Record 4 |
| 5 | 4 | Record 5 |

Total evaluations:

$$
Number\ of\ Fits = N
$$

### Advantages

- Uses nearly all samples for training in each iteration.
- Useful for very small datasets.

### Disadvantages

- Computationally expensive for large datasets.
- Validation estimates can have high variance.

---

## ⏳ 10. Time Series Cross Validation

Time Series data is different from ordinary independent data.

Examples:

- Stock prices.
- Daily sales.
- Temperature measurements.
- Website traffic.

In Time Series, future observations must not be used to predict the past.

Therefore, random K-Fold splitting is generally inappropriate for forecasting.

### Example

```text
Fold 1:
Train:  Jan Feb Mar
Test:              Apr

Fold 2:
Train:  Jan Feb Mar Apr
Test:                  May

Fold 3:
Train:  Jan Feb Mar Apr May
Test:                      Jun
```

### Important Rule

Always preserve chronological order when evaluating forecasting models.

Scikit-learn provides `TimeSeriesSplit` for this purpose.

---

## 🧩 11. Types of Cross Validation – Comparison

| Method | Main Purpose |
|---|---|
| K-Fold | General model evaluation |
| Stratified K-Fold | Classification with class proportions |
| Repeated K-Fold | Repeated randomized evaluation |
| Leave-One-Out | Small datasets |
| TimeSeriesSplit | Time-dependent data |
| Group K-Fold | Data with related groups |

### What is Group K-Fold?

Group K-Fold ensures that samples belonging to the same group do not appear in both training and validation portions of a split.

Example:

If a dataset contains multiple records from the same customer, all records from that customer should stay in one fold.

This helps avoid overly optimistic evaluation caused by related samples appearing in both sets.

---

## 💻 12. Python Implementation – Train-Test Split

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("Test Accuracy:", accuracy)
```

---

## 💻 13. Python Implementation – K-Fold Cross Validation

### Step 1: Import Libraries

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold, cross_val_score
```

### Step 2: Load Dataset

```python
iris = load_iris()

X = iris.data
y = iris.target
```

### Step 3: Create K-Fold

```python
kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

### Step 4: Create Model

```python
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)
```

### Step 5: Perform Cross Validation

```python
scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="accuracy"
)
```

### Step 6: Display Results

```python
print("Fold Scores:", scores)

print("Mean Accuracy:", scores.mean())

print("Standard Deviation:", scores.std())
```

### Expected Output Format

```text
Fold Scores: [score1 score2 score3 score4 score5]
Mean Accuracy: mean_value
Standard Deviation: std_value
```

Exact scores depend on the dataset, splitting method and model configuration.

---

## 💻 14. Python Implementation – Stratified K-Fold

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create Stratified K-Fold
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Create model
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Cross Validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=skf,
    scoring="accuracy"
)

print("Scores:", scores)
print("Mean Accuracy:", scores.mean())
print("Standard Deviation:", scores.std())
```

---

## 💻 15. Python Implementation – Repeated K-Fold

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedKFold, cross_val_score

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create Repeated K-Fold
rkf = RepeatedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

# Create model
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Cross Validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=rkf,
    scoring="accuracy"
)

print("Total Scores:", len(scores))
print("Mean Score:", scores.mean())
print("Standard Deviation:", scores.std())
```

Note: RepeatedKFold does not preserve class proportions. For classification, use `RepeatedStratifiedKFold` when stratification is needed.

---

## 💻 16. Python Implementation – Leave-One-Out

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create LOOCV
loo = LeaveOneOut()

# Create model
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Cross Validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=loo,
    scoring="accuracy"
)

print("Number of Evaluations:", len(scores))
print("Mean Accuracy:", scores.mean())
```

For the Iris dataset, this creates 150 model evaluations.

---

## 💻 17. Python Implementation – Time Series Split

```python
import numpy as np

from sklearn.model_selection import TimeSeriesSplit

# Sample time series data
X = np.arange(12).reshape(-1, 1)

# Create Time Series Split
tscv = TimeSeriesSplit(n_splits=3)

for fold, (train_index, test_index) in enumerate(
    tscv.split(X),
    start=1
):

    print("Fold:", fold)

    print("Train:", train_index)

    print("Test:", test_index)

    print()
```

This creates chronological training and testing portions.

---

## 🛡️ 18. What is Data Leakage?

Data Leakage happens when information that should not be available during training enters the training process.

It can produce misleadingly high validation or test scores.

### Example

Suppose you scale the complete dataset before performing Cross Validation.

The validation fold has already influenced the scaling parameters.

This is a form of leakage.

### Incorrect Workflow

```text
Complete Dataset
       |
       v
Scale Entire Dataset
       |
       v
Cross Validation
```

### Correct Workflow

```text
Complete Dataset
       |
       v
Cross Validation
       |
       v
Each Training Fold
       |
       v
Fit Preprocessing
       |
       v
Transform Validation Fold
```

### Use Pipeline

```python
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

iris = load_iris()

X = iris.data
y = iris.target

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("Scores:", scores)
print("Mean Accuracy:", scores.mean())
```

The Pipeline fits the scaler separately within each training fold.

---

## 🏆 19. Model Comparison Using Cross Validation

Cross Validation helps compare multiple models using the same folds.

```python
from sklearn.datasets import load_iris

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import StratifiedKFold, cross_val_score

iris = load_iris()

X = iris.data
y = iris.target

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    )
}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    print(name)

    print("Mean Accuracy:", scores.mean())

    print("Standard Deviation:", scores.std())

    print()
```

### What Should You Compare?

- Mean Cross Validation score.
- Standard deviation.
- Computational cost.
- Model complexity.
- Performance on an independent test set.

Do not automatically select a model based only on the highest average score.

---

## 🎛️ 20. Hyperparameter Tuning with Cross Validation

Cross Validation can be combined with GridSearchCV.

```python
from sklearn.datasets import load_iris

from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

iris = load_iris()

X = iris.data
y = iris.target

model = DecisionTreeClassifier(random_state=42)

param_grid = {
    "max_depth": [2, 3, 4, 5],
    "criterion": ["gini", "entropy"],
    "min_samples_split": [2, 4, 6]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X, y)

print("Best Parameters:", grid_search.best_params_)

print("Best CV Score:", grid_search.best_score_)

print("Best Model:", grid_search.best_estimator_)
```

GridSearchCV evaluates the parameter combinations using the specified Cross Validation strategy.

For an unbiased final estimate after extensive tuning, evaluate the selected model on an untouched test set. Nested Cross Validation is another option when a fully cross-validated model-selection estimate is needed.

---

## ❌ 21. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Using test data repeatedly for tuning | Keep a final test set untouched |
| Using random K-Fold for forecasting | Use TimeSeriesSplit |
| Ignoring class imbalance | Consider Stratified K-Fold |
| Scaling before CV | Use Pipeline |
| Using the same group in train and validation | Use GroupKFold |
| Choosing only by highest mean score | Examine variability and final test performance |
| Using too many folds on a large dataset without need | Balance reliability and computation |

---

## 🎤 22. Interview Questions and Answers

**Q1. What is Cross Validation?**

A technique used to evaluate a model using multiple train-validation splits.

**Q2. What is K-Fold Cross Validation?**

It divides a dataset into K folds and uses each fold once for validation.

**Q3. What is 5-Fold Cross Validation?**

The dataset is divided into five folds, and five model evaluations are performed.

**Q4. What is Stratified K-Fold?**

It preserves approximately the original class proportions in every fold.

**Q5. What is LOOCV?**

Leave-One-Out Cross Validation uses one sample for validation in each iteration.

**Q6. What is TimeSeriesSplit?**

A validation strategy that preserves chronological order.

**Q7. What is Data Leakage?**

When information that should not be available during training influences the model.

**Q8. What is the difference between Train-Test Split and Cross Validation?**

Train-Test Split generally evaluates one split, while Cross Validation evaluates multiple splits.

**Q9. What is GridSearchCV?**

A Scikit-learn tool that searches hyperparameter combinations using Cross Validation.

**Q10. Why do we use Stratified K-Fold?**

To maintain approximately consistent class proportions across folds.

---

## 🏋️ 23. Practice Exercises

### Beginner Level

1. Define Cross Validation.
2. Explain Train-Test Split.
3. What is K-Fold?
4. What is a Fold?
5. What is Stratified K-Fold?

### Intermediate Level

6. Explain LOOCV.
7. Explain Repeated K-Fold.
8. Explain TimeSeriesSplit.
9. What is Data Leakage?
10. Why do we use Pipeline?

### Practical Level

11. Implement 5-Fold Cross Validation.
12. Implement Stratified K-Fold.
13. Implement LOOCV.
14. Compare Decision Tree and Random Forest using Cross Validation.
15. Use GridSearchCV to find suitable hyperparameters.

---

## 🚀 24. Mini Project – Compare Machine Learning Models

### Objective

Compare multiple classification models using Cross Validation.

### Dataset

Use the Iris dataset.

### Models

1. Logistic Regression.
2. Decision Tree.
3. Random Forest.
4. K-Nearest Neighbors.

### Tasks

1. Load the Iris dataset.
2. Create Stratified K-Fold.
3. Train each model using Cross Validation.
4. Calculate fold scores.
5. Calculate mean accuracy.
6. Calculate standard deviation.
7. Compare the models.
8. Select a candidate model.
9. Evaluate it on a separate untouched test set.

### Final Comparison Table

| Model | Mean CV Accuracy | Standard Deviation |
|---|---:|---:|
| Logistic Regression | Calculate | Calculate |
| Decision Tree | Calculate | Calculate |
| Random Forest | Calculate | Calculate |
| KNN | Calculate | Calculate |

---

## ⚡ 25. Quick Revision Table

| Concept | Remember |
|---|---|
| Cross Validation | Multiple train-validation evaluations |
| K-Fold | K different folds |
| 5-Fold | Five evaluations |
| Stratified K-Fold | Maintains class proportions |
| Repeated K-Fold | Repeats K-Fold with new splits |
| LOOCV | One sample validated at a time |
| TimeSeriesSplit | Preserves time order |
| GroupKFold | Keeps groups separate |
| Data Leakage | Unavailable information enters training |
| Pipeline | Fits preprocessing within each training fold |
| GridSearchCV | Searches hyperparameters using CV |

---

## 🧠 26. Memory Tricks

- 🔄 Cross Validation = Test multiple splits.
- 5️⃣ K-Fold = Five rounds.
- ⚖️ Stratified = Preserve class ratio.
- 🔁 Repeated K-Fold = Repeat the rounds.
- 👤 LOOCV = Leave one sample out.
- ⏳ TimeSeriesSplit = Past before future.
- 👥 GroupKFold = Keep related groups together.
- 🛡️ Pipeline = Prevent preprocessing leakage.
- 🎯 GridSearchCV = Search for suitable parameters.

### Important Formula

$$
Mean\ CV\ Score =
\frac{S_1+S_2+\cdots+S_K}{K}
$$

---

## 🔗 27. Official Learning Resources

- [Scikit-learn Cross Validation Guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- [KFold Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html)
- [StratifiedKFold Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
- [cross_val_score Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html)
- [GridSearchCV Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [TimeSeriesSplit Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

---

## ✅ 28. Self-Assessment Checklist

- [ ] I understand Cross Validation.
- [ ] I can explain Train-Test Split.
- [ ] I understand K-Fold.
- [ ] I can calculate Mean CV Score.
- [ ] I understand Stratified K-Fold.
- [ ] I understand Repeated K-Fold.
- [ ] I understand LOOCV.
- [ ] I understand TimeSeriesSplit.
- [ ] I can identify Data Leakage.
- [ ] I can use Pipeline.
- [ ] I can implement cross_val_score.
- [ ] I can use GridSearchCV.
- [ ] I can compare multiple models.

---

## 🎯 Final Chapter Summary

Cross Validation is an important Machine Learning evaluation technique.

It evaluates a model using multiple train-validation splits instead of relying only on one split.

Important methods:

1. K-Fold Cross Validation.
2. Stratified K-Fold.
3. Repeated K-Fold.
4. Leave-One-Out Cross Validation.
5. Time Series Split.
6. Group K-Fold.

**Most Important Rule:** Keep the final test set separate and prevent Data Leakage.

**Next Chapter: Chapter 16 – Random Forest Implementation**

