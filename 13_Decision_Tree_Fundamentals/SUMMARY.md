# 🌳 Chapter 13 – Decision Tree Final Revision Sheet

## 1. Decision Tree – Quick Concepts

| Concept | Simple Meaning | Memory Trick |
|---|---|---|
| Decision Tree | Predicts using feature-based questions | Flowchart |
| Supervised Learning | Learns from labeled data | Input + Answer |
| Root Node | Starting point | Start |
| Decision Node | Checks a condition | Question |
| Branch | Connects nodes | Answer |
| Leaf Node | Final prediction | Result |
| Parent Node | Node being divided | Previous node |
| Child Node | Node created after splitting | New node |
| Split | Divides data into groups | Divide |
| Purity | Similar target values in a group | Clean group |

## 2. Types of Decision Trees

| Classification Tree | Regression Tree |
|---|---|
| Predicts categories | Predicts numerical values |
| Pass / Fail | House price |
| Spam / Not Spam | Salary |
| Uses Gini or Entropy | Uses squared-error-based criteria |
| `DecisionTreeClassifier` | `DecisionTreeRegressor` |

**Memory Trick:**
- Classification = Category.
- Regression = Number.

## 3. How Decision Trees Work

| Step | Action |
|---|---|
| 1 | Start with training data |
| 2 | Examine features |
| 3 | Select a suitable split |
| 4 | Divide data |
| 5 | Measure child-node quality |
| 6 | Repeat splitting |
| 7 | Stop at a stopping condition |
| 8 | Predict using leaf nodes |

**Memory Trick:** Data → Feature → Split → Evaluate → Repeat → Predict.

## 4. Gini Impurity

**Definition:** Measures how mixed the classes are inside a node.

### Formula

```text
Gini = 1 - SUM(pi^2)
```

Where:

- `pi` = Proportion of samples in class i.
- `n` = Number of classes.

### Manual Example

5 Yes and 5 No:

```text
P(Yes) = 5/10 = 0.5

P(No) = 5/10 = 0.5

Gini = 1 - (0.5^2 + 0.5^2)

Gini = 1 - (0.25 + 0.25)

Gini = 0.5
```

| Gini | Meaning |
|---|---|
| 0 | Completely pure |
| Higher | More class mixing |
| 0.5 | Binary classification maximum |

**Memory Trick:** Gini = Impurity.

## 5. Entropy

**Definition:** Measures uncertainty or impurity in a dataset.

### Formula

```text
Entropy = -SUM(pi * log2(pi))
```

### Manual Example

5 Yes and 5 No:

```text
P(Yes) = 0.5

P(No) = 0.5

Entropy = -[
    0.5 * log2(0.5)
    +
    0.5 * log2(0.5)
]

log2(0.5) = -1

Entropy = -[
    0.5 * (-1)
    +
    0.5 * (-1)
]

Entropy = 1
```

| Entropy | Meaning |
|---|---|
| 0 | Completely pure |
| Higher | Greater uncertainty |
| 1 | Binary classification maximum |

**Memory Trick:** Entropy = Uncertainty.

## 6. Information Gain

**Definition:** Measures how much entropy decreases after splitting a parent node.

### Formula

```text
Information Gain =
Parent Entropy - Weighted Child Entropy
```

### Weighted Child Entropy

```text
Weighted Entropy =
SUM((Nj / N) * Entropy(Child_j))
```

Where:

- `N` = Total parent samples.
- `Nj` = Number of samples in child j.

### Example

```text
Parent Entropy = 1

Weighted Child Entropy = 0.4

Information Gain = 1 - 0.4

Information Gain = 0.6
```

**Memory Trick:** Information Gain = Entropy Reduction.

## 7. Gini vs Entropy

| Gini Impurity | Entropy |
|---|---|
| Measures impurity | Measures uncertainty |
| Uses squared probabilities | Uses logarithms |
| Often computationally simpler | Uses logarithmic calculations |
| Minimum = 0 | Minimum = 0 |
| Binary maximum = 0.5 | Binary maximum = 1 |

**Important:** Both are commonly used for classification. Neither is universally better.

## 8. Best Feature Selection

| Classification | Regression |
|---|---|
| Gini Impurity | Squared Error |
| Entropy / Information Gain | Variance Reduction |

**Remember:** The tree selects the feature and split condition that best improves the child groups according to its selected criterion.

## 9. Regression Tree – Prediction

A Regression Tree predicts the average target value in a leaf.

Example:

```text
Group 1 = 35, 45, 55

Prediction = (35 + 45 + 55) / 3

Prediction = 45
```

```text
Group 2 = 65, 75

Prediction = (65 + 75) / 2

Prediction = 70
```

**Memory Trick:** Regression Tree = Leaf Average.

## 10. Overfitting vs Underfitting

| Overfitting | Underfitting |
|---|---|
| Learns noise | Misses patterns |
| Tree too deep | Tree too shallow |
| High training performance | Low training performance |
| Poor generalization | Poor learning |

### Solutions

| Hyperparameter | Purpose |
|---|---|
| `max_depth` | Controls maximum tree depth |
| `min_samples_split` | Minimum samples needed to split |
| `min_samples_leaf` | Minimum samples in a leaf |
| `max_leaf_nodes` | Limits leaf count |
| `ccp_alpha` | Controls pruning |

**Memory Trick:**
- Overfitting = Too complex.
- Underfitting = Too simple.

## 11. Important Hyperparameters

| Parameter | Meaning |
|---|---|
| `criterion` | Measures split quality |
| `splitter` | Split-selection strategy |
| `max_depth` | Maximum tree depth |
| `min_samples_split` | Minimum samples to split |
| `min_samples_leaf` | Minimum samples per leaf |
| `max_features` | Maximum features considered |
| `max_leaf_nodes` | Maximum number of leaves |
| `random_state` | Reproducibility |
| `ccp_alpha` | Cost-complexity pruning |

## 12. Pruning

**Definition:** Removing unnecessary branches to reduce tree complexity.

| Pre-pruning | Post-pruning |
|---|---|
| Stops excessive growth | Removes branches after growing |
| `max_depth` | `ccp_alpha` |
| `min_samples_leaf` | Cost-complexity pruning |
| `min_samples_split` | Post-training pruning |

**Memory Trick:** Pruning = Remove extra branches.

## 13. Decision Boundaries

| Concept | Meaning |
|---|---|
| Decision Boundary | Separates prediction regions |
| Feature Threshold | Condition used to divide data |
| Non-linear Boundary | Can contain multiple regions |

**Remember:** Decision Trees can learn non-linear decision boundaries.

## 14. Advantages vs Disadvantages

| Advantages | Disadvantages |
|---|---|
| Easy to understand | Can overfit |
| Easy to visualize | Can be unstable |
| Classification and regression | Greedy splitting |
| Learns non-linear patterns | Large trees are difficult to interpret |
| No scaling required | Feature importance can be biased |

## 15. Important Python Classes and Functions

| Class / Function | Purpose |
|---|---|
| `DecisionTreeClassifier()` | Classification model |
| `DecisionTreeRegressor()` | Regression model |
| `load_iris()` | Load Iris dataset |
| `train_test_split()` | Split data |
| `accuracy_score()` | Calculate accuracy |
| `confusion_matrix()` | Confusion matrix |
| `classification_report()` | Classification metrics |
| `plot_tree()` | Visualize tree |
| `export_text()` | Display tree rules |
| `mean_squared_error()` | Calculate MSE |
| `r2_score()` | Calculate R² |
| `feature_importances_` | Inspect impurity-based feature importance |

## 16. Feature Importance

**Definition:** Estimates how useful each feature was in reducing impurity across the tree.

Remember:

- Importance does not prove causation.
- High-cardinality features may receive biased importance.
- Permutation importance is another option.

## 17. Common Mistakes

| Mistake | Correct Approach |
|---|---|
| Scaling every feature unnecessarily | Standard trees do not require scaling |
| Always choosing a deep tree | Control complexity |
| Treating Gini and Entropy as identical | Understand their formulas |
| Thinking trees only classify | They also perform regression |
| Checking only training accuracy | Evaluate unseen data |
| Treating importance as causation | Importance is not causation |
| Always using accuracy | Consider F1, Precision and Recall for imbalanced data |

## 18. Interview Quick Answers

| Question | Short Answer |
|---|---|
| What is a Decision Tree? | Supervised algorithm using decision rules |
| What is Root Node? | Starting node |
| What is Leaf Node? | Final prediction node |
| What is Gini? | Class impurity |
| What is Entropy? | Uncertainty |
| What is Information Gain? | Reduction in entropy |
| What is Pruning? | Removing unnecessary branches |
| What is max_depth? | Maximum tree depth |
| Does a tree need scaling? | Usually no |
| Can a tree do regression? | Yes |
| What causes overfitting? | Excessive tree complexity |
| What is underfitting? | Tree too simple to learn patterns |

## 19. Last-Minute Memory Tricks

| Remember This | Meaning |
|---|---|
| Root = Start | First node |
| Decision Node = Question | Checks condition |
| Branch = Answer | Follows condition |
| Leaf = Result | Final prediction |
| Gini = Impurity | Class mixing |
| Entropy = Uncertainty | Uncertainty level |
| Information Gain = Reduction | Entropy decreases |
| Pruning = Remove | Cut extra branches |
| max_depth = Height | Tree complexity |
| Classification = Category | Predicts labels |
| Regression = Number | Predicts values |

## ⭐ Five Most Important Takeaways

1. Decision Trees support both classification and regression.
2. Root Node is the starting point; Leaf Node gives the final prediction.
3. Gini and Entropy measure classification impurity.
4. Information Gain measures the reduction in entropy.
5. Pruning and hyperparameters help control overfitting.

## 🔢 Formula Memory Sheet

```text
GINI IMPURITY

Gini = 1 - SUM(pi^2)
```

```text
ENTROPY

Entropy = -SUM(pi * log2(pi))
```

```text
WEIGHTED CHILD ENTROPY

Weighted Entropy =
SUM((Nj / N) * Entropy(Child_j))
```

```text
INFORMATION GAIN

Information Gain =
Parent Entropy - Weighted Child Entropy
```

## ✅ Self-Assessment Checklist

- [ ] I can explain Decision Trees.
- [ ] I can identify Root, Decision and Leaf Nodes.
- [ ] I understand Classification and Regression Trees.
- [ ] I can explain Gini Impurity.
- [ ] I can explain Entropy.
- [ ] I can explain Information Gain.
- [ ] I understand overfitting and underfitting.
- [ ] I know important hyperparameters.
- [ ] I understand pruning.
- [ ] I can implement and visualize a Decision Tree.

---

**🎓 Chapter 13 Complete – Decision Tree Fundamentals**

**Next: Chapter 14 – Decision Tree Mathematical Calculations and Implementation**