
# 📘 Chapter 18: Boosting Algorithms – AdaBoost and Gradient Boosting

## 🎯 Learning Objectives

After completing this chapter, you will understand:

- What Ensemble Learning is.
- Difference between Bagging and Boosting.
- What Weak Learners and Strong Learners are.
- How AdaBoost works.
- How sample weights change during AdaBoost training.
- What Gradient Boosting is.
- How residuals and errors are used in Gradient Boosting.
- What Learning Rate means.
- How to implement AdaBoost and Gradient Boosting using Scikit-learn.
- How to tune boosting models.

---

## 1. 🤖 What is Ensemble Learning?

**Ensemble Learning** is a Machine Learning technique that combines multiple models to create a stronger predictive model.

Instead of depending on one model, Ensemble Learning combines predictions from several models.

### Simple Example

Imagine you ask three people to answer the same question.

- Person 1 gives an answer.
- Person 2 gives an answer.
- Person 3 gives an answer.

You combine their answers to make a better decision.

Ensemble Learning works with a similar idea.

### Main Types of Ensemble Learning

| Technique | Meaning |
|---|---|
| Bagging | Trains multiple models independently |
| Boosting | Trains models sequentially to improve errors |
| Stacking | Combines predictions using another model |

---

## 2. 📊 Bagging vs Boosting

### 2.1 Bagging

Bagging means **Bootstrap Aggregating**.

It trains multiple models independently using different bootstrap samples of the training dataset.

Their predictions are combined.

Example: Random Forest.

**Important points:**

- Models can be trained independently.
- Bootstrap samples are used.
- Classification commonly uses majority voting.
- Regression commonly uses averaging.
- Helps reduce variance.

### 2.2 Boosting

Boosting combines weak learners sequentially.

Each new learner tries to improve the performance of the existing ensemble.

In many boosting algorithms, later learners focus more on the errors made by earlier learners.

**Important points:**

- Models are trained sequentially.
- Later learners improve earlier predictions.
- Weak learners are combined.
- Can reduce bias and improve predictive performance.
- Requires careful tuning to avoid overfitting.

### Comparison

| Feature | Bagging | Boosting |
|---|---|---|
| Training | Independent | Sequential |
| Main Goal | Reduce variance | Improve weak learners |
| Data | Bootstrap samples | Algorithm-dependent |
| Model Dependency | Models are independent | Learners depend on previous learners |
| Example | Random Forest | AdaBoost, Gradient Boosting |
| Parallel Training | Usually possible | Usually sequential |

**Memory Trick:**

- Bagging = Train separately and combine.
- Boosting = Learn sequentially and improve.

---

## 3. 🧠 Weak Learner vs Strong Learner

### Weak Learner

A weak learner is a model that performs only slightly better than random guessing on a classification task.

Example: A shallow Decision Tree.

### Strong Learner

A strong learner is a model that achieves better predictive performance by combining multiple learners.

### Example

Imagine three weak learners:

- Model 1 identifies some patterns.
- Model 2 focuses on patterns missed by Model 1.
- Model 3 improves the remaining errors.

Combining their predictions can create a stronger model.

**Remember:**

Weak Learners + Boosting = Stronger Ensemble.

---

## 4. 🚀 What is AdaBoost?

AdaBoost stands for **Adaptive Boosting**.

It is an Ensemble Learning algorithm that combines multiple weak learners into a stronger model.

AdaBoost gives more importance to incorrectly classified training samples so that later learners focus more on those difficult samples.

A common base learner is a Decision Tree with depth 1, also called a Decision Stump.

### How AdaBoost Works

1. Start with equal weights for all training samples.
2. Train the first weak learner.
3. Identify incorrectly classified samples.
4. Increase the weights of incorrectly classified samples.
5. Decrease the relative weights of correctly classified samples.
6. Train the next weak learner using the updated weights.
7. Combine learners using weighted voting.
8. Repeat until the required number of learners is trained.

### AdaBoost Workflow

```text
Training Dataset
       |
       v
Assign Equal Sample Weights
       |
       v
Train Weak Learner
       |
       v
Calculate Weighted Error
       |
       v
Update Learner Weight
       |
       v
Update Sample Weights
       |
       v
Train Next Weak Learner
       |
       v
Combine Predictions
       |
       v
Final Prediction
```

---

## 5. 📐 AdaBoost Mathematical Foundation

For binary classification, the traditional AdaBoost formulation commonly uses labels:

$$y_i \in \{-1,+1\}$$

### 5.1 Initial Sample Weights

If there are `N` training samples, each sample starts with equal weight:

$$w_i=\frac{1}{N}$$

Example:

If there are 5 samples:

$$w_i=\frac{1}{5}=0.2$$

Every sample starts with a weight of 0.2.

### 5.2 Weighted Classification Error

The weighted error of a weak learner is:

$$
\epsilon_t=
\frac{\sum_{i=1}^{N}w_i I(y_i\neq h_t(x_i))}
{\sum_{i=1}^{N}w_i}
$$

Where:

- `ε` = Weighted error.
- `wᵢ` = Weight of sample i.
- `I` = Indicator function.
- `hₜ(xᵢ)` = Prediction of the current weak learner.

The indicator function is:

- 1 if the prediction is incorrect.
- 0 if the prediction is correct.

### 5.3 Learner Weight

The learner's importance is calculated using:

$$
\alpha_t=\frac{1}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)
$$

Where:

- `α` = Learner weight.
- `ε` = Weighted classification error.
- `ln` = Natural logarithm.

A learner with a lower weighted error receives a higher weight.

### 5.4 Sample Weight Update

A common AdaBoost update rule is:

$$
w_i^{new}=w_i^{old}\exp(-\alpha_t y_i h_t(x_i))
$$

Then the sample weights are normalized so that their sum becomes 1.

For an incorrectly classified sample, the weight increases relative to correctly classified samples.

For a correctly classified sample, its weight decreases relatively.

### 5.5 Final Prediction

AdaBoost combines weak learner predictions using weighted voting:

$$
H(x)=sign\left(\sum_{t=1}^{T}\alpha_t h_t(x)\right)
$$

Where:

- `T` = Number of weak learners.
- `αₜ` = Importance of each learner.
- `hₜ(x)` = Prediction of each learner.

---

## 6. 🧮 AdaBoost Manual Calculation

Assume there are five training samples.

Initial weights:

| Sample | Initial Weight |
|---|---:|
| A | 0.20 |
| B | 0.20 |
| C | 0.20 |
| D | 0.20 |
| E | 0.20 |

Suppose the first weak learner incorrectly classifies one sample: E.

Weighted Error:

$$\epsilon=0.20$$

Calculate learner weight:

$$
\alpha=\frac{1}{2}\ln\left(\frac{1-0.20}{0.20}\right)
$$

$$
\alpha=\frac{1}{2}\ln(4)
$$

$$
\alpha\approx0.6931
$$

Now update the weights.

For correctly classified samples:

$$0.20\times e^{-0.6931}\approx0.10$$

For the incorrectly classified sample:

$$0.20\times e^{0.6931}\approx0.40$$

Before normalization:

| Sample | Updated Weight |
|---|---:|
| A | 0.10 |
| B | 0.10 |
| C | 0.10 |
| D | 0.10 |
| E | 0.40 |

Total weight:

$$0.10+0.10+0.10+0.10+0.40=0.80$$

Normalize the weights:

| Sample | Normalized Weight |
|---|---:|
| A | 0.125 |
| B | 0.125 |
| C | 0.125 |
| D | 0.125 |
| E | 0.500 |

**Important:** The next weak learner gives more attention to sample E because it was incorrectly classified.

---

## 7. 💻 AdaBoost Classification Implementation

We will use the built-in Breast Cancer dataset from Scikit-learn.

### Step 1: Import Libraries

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
```

### Step 2: Load Dataset

```python
data = load_breast_cancer()

X = data.data
y = data.target

print("Features:", X.shape)
print("Target:", y.shape)
```

Expected output:

```text
Features: (569, 30)
Target: (569,)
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

### Step 4: Create Base Learner

```python
base_model = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)
```

A Decision Tree with `max_depth=1` is called a Decision Stump.

### Step 5: Create AdaBoost Model

```python
ada_model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)
```

Note: In older Scikit-learn versions, the parameter may be named `base_estimator` instead of `estimator`.

### Step 6: Train Model

```python
ada_model.fit(X_train, y_train)
```

### Step 7: Make Predictions

```python
y_pred = ada_model.predict(X_test)
```

### Step 8: Evaluate Model

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names
    )
)
```

The actual evaluation metrics depend on the dataset split and model configuration.

---

## 8. 🎛️ Important AdaBoost Parameters

| Parameter | Meaning |
|---|---|
| `estimator` | Base learner |
| `n_estimators` | Number of weak learners |
| `learning_rate` | Controls contribution of each learner |
| `random_state` | Controls reproducibility |

### n_estimators

Controls the number of weak learners.

Example:

```python
AdaBoostClassifier(n_estimators=100)
```

Increasing the number of learners may improve performance, but it can also increase training time and overfitting risk.

### learning_rate

Controls the contribution of each learner.

- Smaller learning rate: Each learner contributes less.
- Larger learning rate: Each learner contributes more.

A lower learning rate may require more estimators.

---

## 9. 🌱 What is Gradient Boosting?

Gradient Boosting is an Ensemble Learning algorithm that builds models sequentially.

Each new model tries to reduce the errors made by the current ensemble.

It does this by fitting new learners to the negative gradients of a chosen loss function.

For squared-error regression, this process is closely related to fitting the residuals.

### Simple Example

Suppose actual house prices are:

| House | Actual Price |
|---|---:|
| A | 100 |
| B | 150 |
| C | 200 |

Initial model prediction:

| House | Actual | Predicted |
|---|---:|---:|
| A | 100 | 120 |
| B | 150 | 120 |
| C | 200 | 120 |

Calculate residuals:

$$Residual=Actual-Predicted$$

| House | Actual | Predicted | Residual |
|---|---:|---:|---:|
| A | 100 | 120 | -20 |
| B | 150 | 120 | 30 |
| C | 200 | 120 | 80 |

The next learner attempts to model these residuals.

The ensemble updates its predictions using the new learner.

This process continues to reduce the loss.

---

## 10. 📐 Gradient Boosting Mathematical Foundation

### 10.1 Initial Prediction

For squared-error regression, the initial prediction is often the mean of the target values:

$$F_0(x)=\frac{1}{N}\sum_{i=1}^{N}y_i$$

Example:

Actual values:

```text
100, 150, 200
```

Initial prediction:

$$F_0(x)=\frac{100+150+200}{3}=150$$

### 10.2 Residual Calculation

For squared-error regression:

$$r_i=y_i-F_{m-1}(x_i)$$

Where:

- `yᵢ` = Actual value.
- `Fₘ₋₁(xᵢ)` = Current prediction.
- `rᵢ` = Residual.

### 10.3 Model Update

The next learner is fitted to the residuals or, more generally, to the negative gradients of the loss function.

For squared-error regression, a simplified update is:

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x)
$$

Where:

- `Fₘ(x)` = Updated prediction.
- `Fₘ₋₁(x)` = Previous prediction.
- `η` = Learning rate.
- `hₘ(x)` = New learner's prediction.

### 10.4 Final Model

After multiple boosting stages:

$$
F_M(x)=F_0(x)+\eta\sum_{m=1}^{M}h_m(x)
$$

This is a simplified representation for squared-error regression with a constant stage multiplier. In practical gradient boosting, leaf values can be optimized separately.

---

## 11. 🧮 Gradient Boosting Manual Calculation

Actual house prices:

```text
100, 150, 200
```

### Step 1: Calculate Initial Prediction

$$F_0=\frac{100+150+200}{3}=150$$

### Step 2: Calculate Residuals

| Actual | Initial Prediction | Residual |
|---:|---:|---:|
| 100 | 150 | -50 |
| 150 | 150 | 0 |
| 200 | 150 | 50 |

### Step 3: Train a New Learner

Assume the new learner predicts these residuals:

| House | Residual Prediction |
|---|---:|
| A | -40 |
| B | 0 |
| C | 40 |

### Step 4: Apply Learning Rate

Assume:

$$\eta=0.1$$

Updated prediction:

$$F_1(x)=F_0(x)+0.1h_1(x)$$

| House | Previous Prediction | New Learner | Updated Prediction |
|---|---:|---:|---:|
| A | 150 | -40 | 146 |
| B | 150 | 0 | 150 |
| C | 150 | 40 | 154 |

The new predictions move toward the actual values.

This is a simplified illustration. Real Gradient Boosting fits decision trees and optimizes leaf values according to the selected loss function.

---

## 12. 💻 Gradient Boosting Regression Implementation

We will use a synthetic regression dataset.

### Step 1: Import Libraries

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_squared_error, r2_score
```

### Step 2: Create Dataset

```python
X, y = make_regression(
    n_samples=500,
    n_features=5,
    noise=20,
    random_state=42
)
```

### Step 3: Split Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Step 4: Create Model

```python
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
```

### Step 5: Train Model

```python
gb_model.fit(X_train, y_train)
```

### Step 6: Predict

```python
y_pred = gb_model.predict(X_test)
```

### Step 7: Evaluate

```python
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

---

## 13. 🎛️ Important Gradient Boosting Parameters

| Parameter | Meaning |
|---|---|
| `n_estimators` | Number of boosting stages |
| `learning_rate` | Contribution of each stage |
| `max_depth` | Maximum depth of each tree |
| `min_samples_split` | Minimum samples needed to split |
| `min_samples_leaf` | Minimum samples in a leaf |
| `subsample` | Fraction of training samples used for each stage |
| `loss` | Loss function |

### n_estimators

Number of boosting stages.

More stages can improve performance, but may increase training time and overfitting risk.

### learning_rate

Controls the contribution of each new learner.

A lower learning rate generally requires more boosting stages.

### max_depth

Controls the depth of each tree.

- Small depth = Simpler learners.
- Large depth = More complex learners.

### subsample

Controls the fraction of training samples used to fit each learner.

When `subsample < 1.0`, the algorithm uses stochastic gradient boosting.

---

## 14. ⚖️ AdaBoost vs Gradient Boosting

| Feature | AdaBoost | Gradient Boosting |
|---|---|---|
| Main Idea | Focuses more on misclassified samples | Fits negative gradients of loss |
| Learning | Sequential | Sequential |
| Common Base Learner | Decision Stump | Decision Tree |
| Error Handling | Updates sample weights | Fits residuals or negative gradients |
| Loss | Exponential loss in the classic formulation | Supports different loss functions |
| Main Use | Classification and regression variants | Classification and regression |
| Parameters | C, n_estimators, learning_rate | n_estimators, learning_rate, max_depth, loss |

---

## 15. 🧪 Compare AdaBoost and Gradient Boosting

For a fair comparison:

1. Use the same training and testing split.
2. Use the same evaluation metric.
3. Tune hyperparameters separately.
4. Use cross-validation.
5. Compare test performance.

Example comparison using regression:

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(
    n_samples=500,
    n_features=5,
    noise=20,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "AdaBoost": AdaBoostRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(name)
    print("MSE:", mse)
    print("R2 Score:", r2)
    print("-------------------")
```

The output values depend on the model settings and dataset.

Do not assume Gradient Boosting or AdaBoost will always win. Compare validation and test performance.

---

## 16. 🔧 Hyperparameter Tuning with GridSearchCV

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "n_estimators": [50, 100, 150],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.8, 1.0]
}

grid_search = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

print("Test MSE:", mean_squared_error(y_test, predictions))
print("Test R2:", r2_score(y_test, predictions))
```

**Important:** `neg_mean_squared_error` is used because Scikit-learn follows a convention where higher scoring values are better. The negative value corresponds to the negative of MSE.

---

## 17. ⚠️ Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Confusing Bagging and Boosting | Understand independent vs sequential learning |
| Using too many estimators | Validate model performance |
| Choosing a very high learning rate | Experiment with smaller values |
| Ignoring overfitting | Use validation and regularization |
| Evaluating only training data | Use an unseen test dataset |
| Comparing models on different splits | Use the same split |
| Assuming all boosting uses sample weights | Understand each algorithm's learning mechanism |
| Tuning on the test set | Tune using cross-validation on training data |

---

## 18. 🧠 Advantages of Boosting

1. Combines multiple weak learners.
2. Can improve predictive accuracy.
3. Models complex relationships.
4. Supports classification and regression.
5. Can reduce bias.
6. Provides useful feature importance in tree-based implementations.

## 19. ❌ Disadvantages of Boosting

1. Training can be slower because models are sequential.
2. Hyperparameter tuning can be difficult.
3. Can overfit when poorly configured.
4. Sensitive to noisy labels in some settings.
5. Requires careful model validation.
6. Less interpretable than a simple Decision Tree.

---

## 20. 🎤 Interview Questions and Answers

**Q1. What is Ensemble Learning?**

Ensemble Learning combines multiple Machine Learning models to produce a stronger predictive model.

**Q2. What is Bagging?**

Bagging trains models independently using bootstrap samples and combines their predictions.

**Q3. What is Boosting?**

Boosting trains learners sequentially so that later learners improve the existing ensemble.

**Q4. What is AdaBoost?**

AdaBoost is an Adaptive Boosting algorithm that gives more importance to incorrectly classified training samples.

**Q5. What is a Decision Stump?**

A Decision Stump is a Decision Tree with a maximum depth of one.

**Q6. What is a Weak Learner?**

A model that performs only slightly better than random guessing in a classification setting.

**Q7. What is Learning Rate?**

Learning Rate controls how much each new learner contributes to the ensemble.

**Q8. What is Gradient Boosting?**

Gradient Boosting builds models sequentially by fitting learners to the negative gradients of a loss function.

**Q9. What are Residuals?**

For regression, residuals are the differences between actual and predicted values.

**Q10. What is the difference between AdaBoost and Gradient Boosting?**

AdaBoost traditionally updates sample weights based on classification errors, whereas Gradient Boosting fits learners to negative gradients of a loss function.

**Q11. Can Boosting be used for Regression?**

Yes. AdaBoost and Gradient Boosting have regression implementations.

**Q12. What is n_estimators?**

It controls the number of boosting learners or stages.

---

## 21. 📝 Practice Questions

### Beginner Level

1. Define Ensemble Learning.
2. What is Bagging?
3. What is Boosting?
4. Define Weak Learner.
5. What is AdaBoost?
6. What is Gradient Boosting?

### Intermediate Level

1. Explain the AdaBoost workflow.
2. Explain sample weight updates.
3. What is a Decision Stump?
4. Explain residuals in Gradient Boosting.
5. What is the role of Learning Rate?
6. Compare Bagging and Boosting.

### Advanced Level

1. Derive the AdaBoost learner-weight formula.
2. Explain the AdaBoost sample-weight update formula.
3. Explain Gradient Boosting using negative gradients.
4. Compare AdaBoost and Gradient Boosting mathematically.
5. Explain the effect of `n_estimators`, `learning_rate`, and `max_depth`.
6. How can you prevent overfitting in boosting models?

---

## 22. 🚀 Mini Project: House Price Prediction Using Gradient Boosting

### Project Objective

Build a Regression Model to predict house prices using Gradient Boosting.

### Dataset

You can use a suitable house-price dataset or create a synthetic dataset for practice.

### Project Workflow

```text
Load Dataset
     |
     v
Explore Data
     |
     v
Handle Missing Values
     |
     v
Encode Categorical Features
     |
     v
Split Training and Testing Data
     |
     v
Train Gradient Boosting Model
     |
     v
Predict House Prices
     |
     v
Evaluate MSE and R2
     |
     v
Tune Hyperparameters
     |
     v
Compare with AdaBoost
     |
     v
Final Conclusion
```

### Project Requirements

- Use Pandas and NumPy.
- Perform Exploratory Data Analysis.
- Handle missing values.
- Encode categorical variables where needed.
- Split training and testing datasets.
- Train AdaBoost and Gradient Boosting.
- Evaluate using MSE and R2-score.
- Tune hyperparameters using GridSearchCV.
- Compare the models.
- Write the conclusion in README format.

---

## 23. ⚡ Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Ensemble Learning | Combine multiple models |
| Bagging | Independent training |
| Boosting | Sequential training |
| Weak Learner | Simple learner |
| Strong Learner | Combined powerful model |
| AdaBoost | Focuses on misclassified samples |
| Decision Stump | Tree with depth 1 |
| Sample Weight | Importance of a training sample |
| Learner Weight | Importance of a weak learner |
| Gradient Boosting | Learns using negative gradients |
| Residual | Actual minus predicted |
| Learning Rate | Controls each learner's contribution |
| n_estimators | Number of learners/stages |
| max_depth | Tree complexity |
| subsample | Fraction of samples used |

### Important Formulas

**Initial Sample Weight:**

$$w_i=\frac{1}{N}$$

**AdaBoost Weighted Error:**

$$
\epsilon_t=
\frac{\sum_i w_i I(y_i\neq h_t(x_i))}
{\sum_i w_i}
$$

**Learner Weight:**

$$
\alpha_t=\frac{1}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)
$$

**Sample Weight Update:**

$$
w_i^{new}=w_i^{old}\exp(-\alpha_t y_i h_t(x_i))
$$

**Residual:**

$$r_i=y_i-F_{m-1}(x_i)$$

**Gradient Boosting Update:**

$$F_m(x)=F_{m-1}(x)+\eta h_m(x)$$

---

## 24. 🧠 Memory Tricks

- **Ensemble** = Multiple models work together.
- **Bagging** = Models work independently.
- **Boosting** = Models learn one after another.
- **AdaBoost** = Focuses on previously misclassified samples.
- **Decision Stump** = One-level Decision Tree.
- **Gradient Boosting** = Learns from negative gradients.
- **Residual** = Actual minus Predicted.
- **Learning Rate** = Controls update size.
- **n_estimators** = Number of learners.

### One-Line Summary

**Boosting combines weak learners sequentially, with each new learner improving the existing ensemble. AdaBoost updates sample weights, while Gradient Boosting fits learners to negative gradients of a loss function.**

---

## 25. 📚 Official Learning Resources

1. [Scikit-learn: Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html)
2. [Scikit-learn: AdaBoostClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)
3. [Scikit-learn: AdaBoostRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostRegressor.html)
4. [Scikit-learn: GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)
5. [Scikit-learn: GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
6. [Scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

---

## 26. 🎯 Self-Assessment Checklist

- [ ] I understand Ensemble Learning.
- [ ] I understand Bagging and Boosting.
- [ ] I understand Weak Learners and Strong Learners.
- [ ] I understand AdaBoost.
- [ ] I can calculate weighted error.
- [ ] I can calculate learner weight.
- [ ] I understand sample weight updates.
- [ ] I understand Gradient Boosting.
- [ ] I can calculate residuals.
- [ ] I understand Learning Rate.
- [ ] I can implement AdaBoost.
- [ ] I can implement Gradient Boosting.
- [ ] I can tune boosting models.
- [ ] I can explain Boosting in an interview.

---

## ➡️ Next Chapter

**Chapter 19: Gradient Descent**

Topics:

- What is Gradient Descent?
- Cost Function.
- Derivatives and Slopes.
- Learning Rate.
- Batch Gradient Descent.
- Stochastic Gradient Descent.
- Mini-Batch Gradient Descent.
- Mathematical Calculations.
- Python Implementation.

Type `NEXT README` to continue to Chapter 19.
