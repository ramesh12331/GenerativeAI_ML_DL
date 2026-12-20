
# 📘 Chapter 19: Gradient Descent

## 🎯 Learning Objectives

After completing this chapter, you will understand:

- What Gradient Descent is.
- Why optimization is important in Machine Learning.
- What Cost Function and Loss Function mean.
- How derivatives and slopes work.
- How Gradient Descent updates model parameters.
- What Learning Rate means.
- Batch Gradient Descent.
- Stochastic Gradient Descent (SGD).
- Mini-Batch Gradient Descent.
- How to calculate Gradient Descent manually.
- How to implement Gradient Descent using Python and NumPy.
- How Gradient Descent is used in Linear Regression.

---

## 1. 🤖 What is Gradient Descent?

**Gradient Descent** is an optimization algorithm used to minimize a model's cost or loss function.

In Machine Learning, a model makes predictions. These predictions may contain errors.

Gradient Descent adjusts model parameters to reduce those errors.

### Simple Example

Imagine you are standing on a mountain and want to reach the lowest point in a valley.

You cannot see the entire valley, so you look at the slope beneath your feet.

- If the slope goes upward to the right, move left.
- If the slope goes upward to the left, move right.
- Continue taking small steps downhill.

This is the basic intuition behind Gradient Descent.

### Main Goal

$$\text{Minimize the Cost Function}$$

Gradient Descent repeatedly updates model parameters until it finds a lower-cost solution.

---

## 2. 🎯 Why Do We Need Gradient Descent?

Consider a Linear Regression model:

$$\hat{y}=wx+b$$

Where:

- `x` = Input feature.
- `w` = Weight.
- `b` = Bias.
- `ŷ` = Predicted output.

Initially, the model may choose incorrect values for `w` and `b`.

Example:

| Actual Value | Predicted Value | Error |
|---:|---:|---:|
| 10 | 8 | 2 |
| 20 | 15 | 5 |
| 30 | 25 | 5 |

Gradient Descent updates `w` and `b` to reduce prediction errors.

**Remember:**

- Model = Makes predictions.
- Cost Function = Measures prediction errors.
- Gradient Descent = Updates parameters to reduce the cost.

---

## 3. 📐 What is a Loss Function?

A Loss Function measures the error of a prediction.

It compares the actual value with the predicted value.

For one data point:

$$Error=y-\hat{y}$$

Where:

- `y` = Actual value.
- `ŷ` = Predicted value.

### Example

Actual value:

$$y=100$$

Predicted value:

$$\hat{y}=80$$

Error:

$$Error=100-80=20$$

The prediction error is 20.

### Common Loss Functions

| Loss Function | Main Use |
|---|---|
| Mean Squared Error (MSE) | Regression |
| Mean Absolute Error (MAE) | Regression |
| Binary Cross-Entropy | Binary Classification |
| Categorical Cross-Entropy | Multi-class Classification |
| Hinge Loss | Margin-based Classification |

---

## 4. 📊 What is a Cost Function?

A Cost Function measures the average or aggregate loss across a dataset.

For Mean Squared Error:

$$
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

For Linear Regression:

$$
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-(wx_i+b))^2
$$

Where:

- `J(w,b)` = Cost Function.
- `n` = Number of samples.
- `yᵢ` = Actual value.
- `xᵢ` = Input value.
- `w` = Weight.
- `b` = Bias.

**Difference:**

- Loss Function: Error for an individual sample or prediction.
- Cost Function: Aggregate error across multiple samples.

In practice, these terms are sometimes used interchangeably depending on the context.

---

## 5. 📉 Understanding Derivatives and Slopes

Gradient Descent uses derivatives to decide which direction to move model parameters.

### What is a Derivative?

A derivative measures how quickly a function changes when its input changes.

In simple words:

**Derivative = Rate of Change.**

### Example

Consider:

$$f(x)=x^2$$

Its derivative is:

$$f'(x)=2x$$

If:

$$x=3$$

Then:

$$f'(3)=2(3)=6$$

The slope at x = 3 is 6.

### Understanding the Slope

| Derivative | Meaning |
|---|---|
| Positive | Function increases as x increases |
| Negative | Function decreases as x increases |
| Zero | Stationary point; possibly a minimum, maximum, or flat point |

### Why is Derivative Important?

The derivative tells Gradient Descent how the cost changes when a parameter changes.

- Positive gradient: Move the parameter in the negative direction.
- Negative gradient: Move the parameter in the positive direction.
- Zero gradient: No first-order change in that direction.

---

## 6. ⛰️ Understanding the Cost Function Curve

Imagine a bowl-shaped Cost Function.

<text color="secondary" size="sm">Conceptual illustration: Gradient Descent moves toward the bottom of the curve.</text>

```text
Cost
 ^
 |  *
 |    *
 |      *
 |        *
 |          *
 |            *
 |              *
 |                *
 |________________________> Parameter
                  Minimum
```

The lowest point represents a minimum of the Cost Function.

Gradient Descent tries to move toward this point.

For a convex function, a local minimum is also a global minimum.

For a non-convex function, there may be multiple local minima and saddle points.

---

## 7. 📐 Gradient Descent Formula

The main Gradient Descent update rule is:

$$
\theta_{new}=\theta_{old}-\alpha\frac{\partial J}{\partial\theta}
$$

Where:

- `θ` = Model parameter.
- `α` = Learning Rate.
- `J` = Cost Function.
- `∂J/∂θ` = Gradient of the Cost Function with respect to the parameter.

For Linear Regression with weight `w` and bias `b`:

$$
w_{new}=w_{old}-\alpha\frac{\partial J}{\partial w}
$$

$$
b_{new}=b_{old}-\alpha\frac{\partial J}{\partial b}
$$

For the MSE Cost Function defined with `1/n`:

$$
\frac{\partial J}{\partial w}
=
-\frac{2}{n}\sum_{i=1}^{n}x_i(y_i-\hat{y}_i)
$$

$$
\frac{\partial J}{\partial b}
=
-\frac{2}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)
$$

These gradients tell us how to update the weight and bias.

---

## 8. 🎛️ What is Learning Rate?

Learning Rate controls how large each Gradient Descent update will be.

It is represented by:

$$\alpha$$

### Small Learning Rate

- Takes small steps.
- Training may be slow.
- Can provide more controlled updates.

### Large Learning Rate

- Takes large steps.
- May move past the minimum.
- Can oscillate or fail to converge.

### Learning Rate Comparison

| Learning Rate | Effect |
|---|---|
| 0.0001 | Very small updates |
| 0.001 | Small updates |
| 0.01 | Moderate updates |
| 0.1 | Larger updates |
| 1.0 | May be too large |

These are illustrative values. The appropriate learning rate depends on the problem and feature scaling.

**Memory Trick:**

- Too Small = Slow Learning.
- Too Large = Unstable Learning.
- Suitable = Stable Convergence.

---

## 9. 🧮 Gradient Descent Manual Calculation

Let's understand Gradient Descent using a simple function.

Given:

$$J(w)=(w-4)^2$$

Our goal is to find the value of `w` that minimizes the cost.

### Step 1: Find the Derivative

$$J(w)=(w-4)^2$$

Using the power rule:

$$\frac{dJ}{dw}=2(w-4)$$

### Step 2: Initialize Weight

Assume:

$$w=0$$

Learning Rate:

$$\alpha=0.1$$

### Step 3: Calculate Gradient

$$
\frac{dJ}{dw}=2(0-4)
$$

$$Gradient=-8$$

### Step 4: Update Weight

$$w_{new}=w_{old}-\alpha(Gradient)$$

$$w_{new}=0-0.1(-8)$$

$$w_{new}=0.8$$

### Step 5: Calculate New Cost

$$J(0.8)=(0.8-4)^2$$

$$J(0.8)=10.24$$

Initial Cost:

$$J(0)=16$$

New Cost:

$$J(0.8)=10.24$$

The cost decreased.

### Multiple Iterations

Using the same learning rate:

| Iteration | Weight | Gradient | Cost |
|---:|---:|---:|---:|
| 0 | 0.0000 | -8.0000 | 16.0000 |
| 1 | 0.8000 | -6.4000 | 10.2400 |
| 2 | 1.4400 | -5.1200 | 6.5536 |
| 3 | 1.9520 | -4.0960 | 4.1943 |
| 4 | 2.3616 | -3.2768 | 2.6844 |

The weight moves closer to 4, where the minimum cost is zero.

---

## 10. 🔄 Types of Gradient Descent

There are three commonly taught types:

1. Batch Gradient Descent.
2. Stochastic Gradient Descent.
3. Mini-Batch Gradient Descent.

### 10.1 Batch Gradient Descent

Batch Gradient Descent calculates the gradient using the entire training dataset before updating parameters.

**Formula:**

$$
\theta_{new}=\theta_{old}-\alpha\frac{1}{n}\sum_{i=1}^{n}\nabla_\theta L_i
$$

**Characteristics:**

- Uses the entire dataset for each update.
- Updates are generally stable.
- Can be slow for very large datasets.
- Requires processing the full dataset for each step.

### 10.2 Stochastic Gradient Descent (SGD)

SGD updates parameters using one randomly selected training sample at a time.

**Formula:**

$$
\theta_{new}=\theta_{old}-\alpha\nabla_\theta L_i
$$

**Characteristics:**

- Uses one sample per update.
- Updates are frequent.
- Can be noisy.
- May move around the minimum rather than settling exactly at it.
- Useful for large datasets and online learning.

### 10.3 Mini-Batch Gradient Descent

Mini-Batch Gradient Descent uses a small group of samples for each update.

**Formula:**

$$
\theta_{new}=
\theta_{old}
-\alpha\frac{1}{m}
\sum_{i=1}^{m}\nabla_\theta L_i
$$

Where `m` is the mini-batch size.

**Characteristics:**

- Uses a small batch of samples.
- More efficient than processing the full dataset for every update.
- Usually less noisy than SGD.
- Commonly used in Deep Learning.

### Comparison

| Feature | Batch GD | SGD | Mini-Batch GD |
|---|---|---|---|
| Samples per Update | Entire dataset | One sample | Small batch |
| Update Frequency | Low | High | Medium |
| Stability | Usually stable | Noisy | Moderately stable |
| Memory Usage | Higher | Low | Moderate |
| Large Dataset Suitability | Can be expensive | Good | Very good |
| Common Use | Traditional optimization | Online learning | Deep Learning |

---

## 11. 💻 Python Implementation: Gradient Descent Using NumPy

We will implement Gradient Descent manually.

### Step 1: Import NumPy

```python
import numpy as np
```

### Step 2: Create Dataset

```python
X = np.array([1, 2, 3, 4, 5], dtype=float)

y = np.array([2, 4, 6, 8, 10], dtype=float)
```

The relationship is:

$$y=2x$$

### Step 3: Initialize Parameters

```python
w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000

n = len(X)
```

### Step 4: Gradient Descent Loop

```python
for epoch in range(epochs):

    # Predictions
    y_pred = w * X + b

    # Calculate gradients
    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Calculate cost
    cost = np.mean((y - y_pred) ** 2)

    if epoch % 100 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Weight: {w:.4f}, "
            f"Bias: {b:.4f}, "
            f"Cost: {cost:.4f}"
        )
```

### Step 5: Final Parameters

```python
print("Final Weight:", w)
print("Final Bias:", b)
```

The final weight should move toward 2 and the bias toward 0.

The exact values depend on the learning rate and number of epochs.

### Step 6: Predict New Values

```python
new_X = np.array([6, 7, 8], dtype=float)

predictions = w * new_X + b

print("Predictions:", predictions)
```

The predictions should be close to:

```text
[12, 14, 16]
```

---

## 12. 📊 Visualize the Cost Function

We can visualize how the cost changes during training.

```python
import numpy as np
import matplotlib.pyplot as plt

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)

w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000
n = len(X)

cost_history = []

for epoch in range(epochs):

    y_pred = w * X + b

    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    w = w - learning_rate * dw
    b = b - learning_rate * db

    cost = np.mean((y - (w * X + b)) ** 2)
    cost_history.append(cost)

plt.plot(cost_history)

plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.title("Gradient Descent Cost Reduction")

plt.show()
```

**What should you observe?**

- Cost generally decreases during training.
- The curve becomes flatter as the model approaches a minimum.
- A suitable learning rate helps the model converge.

---

## 13. 🔬 Understanding Epoch, Iteration and Batch Size

These terms are important in Machine Learning and Deep Learning.

### Epoch

One complete pass through the entire training dataset.

### Iteration

One parameter update.

The number of iterations in an epoch depends on the batch size.

### Batch Size

The number of samples used in one update.

### Example

Suppose:

- Total samples = 1000.
- Batch size = 100.

Number of iterations per epoch:

$$Iterations=\frac{1000}{100}=10$$

Therefore:

- 1 Epoch = 10 Iterations.
- 10 Epochs = 100 Iterations.

This assumes all batches are processed, including the final batch.

---

## 14. ⚠️ Common Gradient Descent Problems

### 14.1 Learning Rate Too High

Problem:

- Cost may increase.
- Parameters may jump across the minimum.
- Training may become unstable.

Solution:

- Reduce learning rate.
- Monitor the cost curve.

### 14.2 Learning Rate Too Low

Problem:

- Training becomes slow.
- Many iterations may be required.

Solution:

- Try a larger learning rate.
- Use a learning rate schedule if appropriate.

### 14.3 Feature Scaling Problem

Features with very different scales can make optimization difficult.

Solution:

Use StandardScaler or another suitable scaling technique.

### 14.4 Local Minima and Saddle Points

Non-convex cost functions may contain local minima and saddle points.

Different initializations and optimization strategies can affect the final result.

---

## 15. 🎛️ Gradient Descent Variants and Scikit-learn

Scikit-learn provides several estimators that use gradient-based optimization.

### SGDRegressor

Used for regression with stochastic gradient-based optimization.

```python
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDRegressor(
        max_iter=1000,
        learning_rate="invscaling",
        eta0=0.01,
        random_state=42
    ))
])
```

### SGDClassifier

Used for classification with stochastic gradient-based optimization.

```python
from sklearn.linear_model import SGDClassifier

model = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDClassifier(
        max_iter=1000,
        random_state=42
    ))
])
```

**Important:** Scikit-learn estimators have their own optimization settings. They do not necessarily implement every Gradient Descent variant in exactly the same way as the simple NumPy examples.

---

## 16. ⚖️ Gradient Descent vs Other Optimization Methods

| Method | Main Idea |
|---|---|
| Gradient Descent | Uses gradients to update parameters |
| Stochastic Gradient Descent | Uses one sample per update |
| Mini-Batch Gradient Descent | Uses a small batch per update |
| Momentum | Uses previous update direction to accelerate learning |
| Adam | Adapts learning rates using gradient statistics |

Momentum and Adam are commonly used in Neural Networks and Deep Learning.

---

## 17. 🧠 Advantages of Gradient Descent

1. Works with many differentiable loss functions.
2. Can optimize models with many parameters.
3. Supports large-scale Machine Learning.
4. Forms the foundation of Neural Network training.
5. Has multiple variants for different datasets.
6. Can be combined with momentum and adaptive learning rates.

## 18. ❌ Disadvantages of Gradient Descent

1. Learning rate selection can be difficult.
2. Convergence can be slow.
3. Poor scaling can affect optimization.
4. Non-convex functions can have difficult optimization landscapes.
5. SGD updates can be noisy.
6. Poor initialization can affect training.

---

## 19. 🎤 Interview Questions and Answers

**Q1. What is Gradient Descent?**

Gradient Descent is an optimization algorithm used to minimize a model's Cost Function.

**Q2. Why is Gradient Descent used?**

It updates model parameters to reduce prediction errors.

**Q3. What is a Cost Function?**

It measures the aggregate prediction error of a model.

**Q4. What is a derivative?**

A derivative measures the rate of change of a function.

**Q5. What is a gradient?**

A gradient is a vector of partial derivatives with respect to model parameters.

**Q6. What is Learning Rate?**

It controls the size of each parameter update.

**Q7. What happens when the Learning Rate is too high?**

The optimization may overshoot the minimum or become unstable.

**Q8. What happens when the Learning Rate is too low?**

Training may become very slow.

**Q9. What is Batch Gradient Descent?**

It calculates gradients using the entire training dataset for each update.

**Q10. What is SGD?**

It updates parameters using one training sample at a time.

**Q11. What is Mini-Batch Gradient Descent?**

It updates parameters using a small group of training samples.

**Q12. What is an Epoch?**

One complete pass through the training dataset.

**Q13. What is an Iteration?**

One parameter update.

**Q14. Why is Feature Scaling useful?**

It helps features with different numerical ranges contribute more comparably to optimization.

---

## 20. 📝 Practice Questions

### Beginner Level

1. Define Gradient Descent.
2. What is a Loss Function?
3. What is a Cost Function?
4. What is a derivative?
5. What is Learning Rate?
6. What is an Epoch?

### Intermediate Level

1. Explain the Gradient Descent update formula.
2. Compare Batch GD and SGD.
3. Explain Mini-Batch Gradient Descent.
4. What happens when Learning Rate is too high?
5. Why is Feature Scaling important?

### Advanced Level

1. Derive the gradients for Linear Regression MSE.
2. Perform Gradient Descent manually for a quadratic function.
3. Explain why SGD updates are noisy.
4. Explain the role of momentum.
5. Compare Gradient Descent, Momentum and Adam.

---

## 21. 🚀 Mini Project: Linear Regression Using Gradient Descent

### Project Objective

Build a Linear Regression model from scratch using NumPy and Gradient Descent.

### Dataset

Use a simple dataset:

| Study Hours | Marks |
|---:|---:|
| 1 | 2 |
| 2 | 4 |
| 3 | 6 |
| 4 | 8 |
| 5 | 10 |

### Project Workflow

```text
Create Dataset
     |
     v
Initialize Weight and Bias
     |
     v
Make Predictions
     |
     v
Calculate Cost
     |
     v
Calculate Gradients
     |
     v
Update Weight and Bias
     |
     v
Repeat for Multiple Epochs
     |
     v
Plot Cost Curve
     |
     v
Predict New Values
```

### Project Requirements

- Use Python and NumPy.
- Implement Linear Regression without Scikit-learn.
- Calculate MSE.
- Calculate weight and bias gradients.
- Implement Gradient Descent.
- Store cost values across epochs.
- Plot the cost curve.
- Predict values for new inputs.
- Explain how the parameters change during training.

---

## 22. ⚡ Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Gradient Descent | Minimizes Cost Function |
| Loss Function | Individual prediction error |
| Cost Function | Aggregate prediction error |
| Derivative | Rate of change |
| Gradient | Partial derivatives |
| Learning Rate | Update size |
| Weight | Model parameter |
| Bias | Intercept parameter |
| Batch GD | Entire dataset per update |
| SGD | One sample per update |
| Mini-Batch GD | Small group per update |
| Epoch | One full dataset pass |
| Iteration | One parameter update |
| MSE | Mean Squared Error |
| Convergence | Reaching a stable minimum |

### Important Formulas

**Gradient Descent Update:**

$$\theta_{new}=\theta_{old}-\alpha\nabla J(\theta)$$

**Linear Regression:**

$$\hat{y}=wx+b$$

**MSE Cost Function:**

$$J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2$$

**Weight Gradient:**

$$
\frac{\partial J}{\partial w}
=
-\frac{2}{n}\sum_{i=1}^{n}x_i(y_i-\hat{y}_i)
$$

**Bias Gradient:**

$$
\frac{\partial J}{\partial b}
=
-\frac{2}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)
$$

**Iterations per Epoch:**

$$Iterations=\frac{Number\ of\ Samples}{Batch\ Size}$$

---

## 23. 🧠 Memory Tricks

- **Gradient Descent** = Move downhill to reduce cost.
- **Cost Function** = Measures model error.
- **Derivative** = Rate of change.
- **Gradient** = Direction and rate of parameter change.
- **Learning Rate** = Step size.
- **Batch GD** = All samples.
- **SGD** = One sample.
- **Mini-Batch GD** = Small group.
- **Epoch** = One full dataset pass.
- **Iteration** = One update.

### One-Line Summary

**Gradient Descent minimizes a model's Cost Function by repeatedly updating parameters in the opposite direction of the gradient.**

---

## 24. 📚 Official Learning Resources

1. [Scikit-learn: Stochastic Gradient Descent](https://scikit-learn.org/stable/modules/sgd.html)
2. [Scikit-learn: SGDRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDRegressor.html)
3. [Scikit-learn: SGDClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html)
4. [Scikit-learn: StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
5. [NumPy Documentation](https://numpy.org/doc/stable/)

---

## 25. 🎯 Self-Assessment Checklist

- [ ] I understand Gradient Descent.
- [ ] I understand Loss and Cost Functions.
- [ ] I understand derivatives and gradients.
- [ ] I can explain the update formula.
- [ ] I understand Learning Rate.
- [ ] I can calculate Gradient Descent manually.
- [ ] I understand Batch Gradient Descent.
- [ ] I understand Stochastic Gradient Descent.
- [ ] I understand Mini-Batch Gradient Descent.
- [ ] I understand Epoch and Iteration.
- [ ] I can implement Gradient Descent using NumPy.
- [ ] I can plot the Cost Function.
- [ ] I can explain Gradient Descent in an interview.

---

## ➡️ Next Chapter

**Chapter 20: KNN Algorithm – Detailed Implementation**

Topics:

- KNN Algorithm Revision.
- Distance Metrics.
- Euclidean Distance.
- Manhattan Distance.
- Minkowski Distance.
- Choosing the Best K.
- Feature Scaling.
- Weighted KNN.
- Practical Implementation.
- Hyperparameter Tuning.

Type `NEXT README` to continue to Chapter 20.
