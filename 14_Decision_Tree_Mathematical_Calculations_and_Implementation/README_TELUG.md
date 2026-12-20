

# 🌳 అధ్యాయం 14: Decision Tree – Mathematical Calculations and Implementation

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు:

- Gini Impurity ను చేతితో లెక్కించడం.
- Weighted Gini లెక్కించడం.
- Entropy లెక్కించడం.
- Information Gain లెక్కించడం.
- వివిధ Splits ను పోల్చడం.
- Best Split ఎంచుకోవడం.
- Regression Tree లో Error లెక్కించడం.
- Scikit-learn తో Decision Tree నిర్మించడం.
- Model ను Visualize మరియు Evaluate చేయడం.

నేర్చుకుంటారు.

---

## 🧠 2. Quick Revision: Decision Tree

Decision Tree అనేది Features ఆధారంగా వరుసగా నిర్ణయాలు తీసుకుంటూ Prediction ఇచ్చే Supervised Machine Learning Algorithm.

ఇది రెండు రకాల సమస్యలను పరిష్కరిస్తుంది.

| రకం | Prediction |
|---|---|
| Classification Tree | Categories |
| Regression Tree | Numerical Values |

ముఖ్యమైన భాగాలు:

- Root Node – ప్రారంభ స్థానం.
- Decision Node – Condition ను పరిశీలిస్తుంది.
- Branch – Nodes ను కలుపుతుంది.
- Leaf Node – చివరి Prediction.
- Split – డేటాను విభజించడం.

---

## 📊 3. Dataset ను అర్థం చేసుకుందాం

ఒక Student Dataset తీసుకుందాం.

ఒక విద్యార్థి చదివే గంటల ఆధారంగా పరీక్షలో Pass అవుతాడా లేదా Predict చేయాలి.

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

మొత్తం Samples = 8.

- Pass = 6
- Fail = 2

మన లక్ష్యం: ఉత్తమ Split ను కనుగొనడం.

---

## 📐 4. Gini Impurity – Formula మరియు Calculation

### నిర్వచనం

ఒక Node లో ఉన్న Classes ఎంతవరకు కలిసిపోయి ఉన్నాయో కొలిచే పద్ధతిని Gini Impurity అంటారు.

ఒక Node లో ఒకే Class కు చెందిన Samples ఉంటే దానిని Pure Node అంటారు.

### Formula

$$
Gini = 1 - \sum_{i=1}^{n} p_i^2
$$

Binary Classification కోసం:

$$
Gini = 1 - (p_{Pass}^2 + p_{Fail}^2)
$$

ఇక్కడ:

- \(p_{Pass}\) = Pass Samples నిష్పత్తి.
- \(p_{Fail}\) = Fail Samples నిష్పత్తి.

### Step 1: Class Probabilities లెక్కించాలి

మొత్తం Samples = 8.

$$
p_{Pass} = \frac{6}{8} = 0.75
$$

$$
p_{Fail} = \frac{2}{8} = 0.25
$$

### Step 2: Gini Formula ఉపయోగించాలి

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

### దీని అర్థం

- Gini = 0 అయితే Node పూర్తిగా Pure.
- Gini ఎక్కువగా ఉంటే Classes ఎక్కువగా కలిసిపోయాయి.
- Binary Classification లో గరిష్ఠ Gini విలువ 0.5.

---

## ⚖️ 5. Weighted Gini Impurity

ఒక Parent Node ను Child Nodes గా విభజించినప్పుడు వాటి Gini విలువల Weighted Average లెక్కించాలి.

### Formula

$$
Weighted\ Gini =
\sum_{j=1}^{k}
\frac{N_j}{N}Gini(Child_j)
$$

ఇక్కడ:

- \(N\) = Parent లోని మొత్తం Samples.
- \(N_j\) = ఒక Child Node లోని Samples.
- \(k\) = Child Nodes సంఖ్య.

### ఉదాహరణ: Study Hours ≤ 2

ఇప్పుడు Dataset ను రెండు Groups గా విభజిద్దాం.

**Left Child:**

| Study Hours | Result |
|---:|---|
| 1 | Fail |
| 2 | Fail |

- Pass = 0
- Fail = 2

$$
Gini_{Left} = 1 - (0^2 + 1^2)
$$

$$
Gini_{Left} = 0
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
Gini_{Right} = 1 - (1^2 + 0^2)
$$

$$
Gini_{Right} = 0
$$

### ఇప్పుడు Weighted Gini లెక్కిద్దాం

$$
Weighted\ Gini =
\frac{2}{8}(0) + \frac{6}{8}(0)
$$

$$
Weighted\ Gini = 0
$$

<badge color="success">Perfectly pure split</badge>

ఈ Training Dataset లో Pass మరియు Fail Samples రెండూ వేర్వేరుగా విభజించబడ్డాయి.

---

## 📉 6. Gini Gain

Split చేసిన తర్వాత Impurity ఎంత తగ్గిందో తెలియజేసే కొలమానం Gini Gain.

### Formula

$$
Gini\ Gain =
Gini(Parent) - Weighted\ Gini(Children)
$$

మన ఉదాహరణలో:

$$
Gini\ Gain = 0.375 - 0
$$

$$
Gini\ Gain = 0.375
$$

**అర్థం:** Gini Gain ఎక్కువగా ఉంటే Impurity ఎక్కువగా తగ్గినట్లు.

గమనిక: Scikit-learn లో `criterion="gini"` ఉపయోగించినప్పుడు Gini ఆధారిత Impurity Reduction ను ఉపయోగించి Splits ను పరిశీలిస్తుంది.

---

## 🎲 7. Entropy – Formula మరియు Calculation

### నిర్వచనం

ఒక Classification Node లో ఎంత Uncertainty లేదా Impurity ఉందో కొలిచే పద్ధతిని Entropy అంటారు.

### Formula

$$
Entropy = -\sum_{i=1}^{n} p_i\log_2(p_i)
$$

Binary Classification కోసం:

$$
Entropy =
-[p_{Pass}\log_2(p_{Pass}) +
p_{Fail}\log_2(p_{Fail})]
$$

### Step 1: అదే Dataset ఉపయోగిద్దాం

- Pass = 6
- Fail = 2
- Total = 8

$$
p_{Pass} = 0.75
$$

$$
p_{Fail} = 0.25
$$

### Step 2: Formula ఉపయోగిద్దాం

$$
Entropy =
-[0.75\log_2(0.75) +
0.25\log_2(0.25)]
$$

మనకు తెలిసిన విలువలు:

$$
\log_2(0.75) \approx -0.4150
$$

$$
\log_2(0.25) = -2
$$

ఇప్పుడు Substitute చేద్దాం.

$$
Entropy =
-[0.75(-0.4150) + 0.25(-2)]
$$

$$
Entropy \approx 0.8113
$$

<badge color="success">Entropy ≈ 0.8113</badge>

### దీని అర్థం

- Entropy = 0 అయితే Node పూర్తిగా Pure.
- Entropy ఎక్కువగా ఉంటే Uncertainty ఎక్కువ.
- Binary Classification లో గరిష్ఠ Entropy విలువ 1.

---

## 📊 8. Weighted Entropy

Child Nodes లోని Entropy విలువలను వాటి Sample సంఖ్య ఆధారంగా Weighted Average చేయడాన్ని Weighted Entropy అంటారు.

### Formula

$$
Weighted\ Entropy =
\sum_{j=1}^{k}
\frac{N_j}{N}Entropy(Child_j)
$$

మన Study Hours ≤ 2 ఉదాహరణలో:

- Left Child లో Fail మాత్రమే ఉంది.
- Right Child లో Pass మాత్రమే ఉంది.

అందువల్ల:

$$
Entropy_{Left} = 0
$$

$$
Entropy_{Right} = 0
$$

ఇప్పుడు Weighted Entropy:

$$
Weighted\ Entropy =
\frac{2}{8}(0) + \frac{6}{8}(0)
$$

$$
Weighted\ Entropy = 0
$$

---

## 📈 9. Information Gain

### నిర్వచనం

Parent Node ను Child Nodes గా Split చేసిన తర్వాత Entropy ఎంత తగ్గిందో తెలియజేసేది Information Gain.

### Formula

$$
IG = Entropy(Parent) - Weighted\ Entropy(Children)
$$

మన విలువలను Substitute చేద్దాం.

$$
IG = 0.8113 - 0
$$

$$
IG = 0.8113
$$

<badge color="success">Information Gain ≈ 0.8113</badge>

**అర్థం:** Information Gain ఎక్కువగా ఉంటే Split వల్ల Uncertainty ఎక్కువగా తగ్గిందని అర్థం.

---

## 🧩 10. రెండు Splits ను పోల్చడం

Decision Tree అనేక Split Conditions ను పరిశీలించి సరైన Split ను ఎంచుకుంటుంది.

ఇప్పుడు Study Hours ≤ 3 అనే మరో Split ను పరిశీలిద్దాం.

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

### రెండు Splits మధ్య పోలిక

| Split | Weighted Gini | Gini Gain |
|---|---:|---:|
| Study Hours ≤ 2 | 0 | 0.375 |
| Study Hours ≤ 3 | 0.1667 | 0.2083 |

**Best Split: Study Hours ≤ 2**

ఎందుకంటే ఈ Split లో Weighted Gini తక్కువగా, Gini Gain ఎక్కువగా ఉంది.

---

## 🧠 11. Gini మరియు Entropy మధ్య తేడా

| Gini Impurity | Entropy |
|---|---|
| Impurity ను కొలుస్తుంది | Uncertainty ను కొలుస్తుంది |
| Squared Probabilities ఉపయోగిస్తుంది | Logarithms ఉపయోగిస్తుంది |
| Formula: \(1-\sum p_i^2\) | Formula: \(-\sum p_i\log_2 p_i\) |
| Binary గరిష్ఠ విలువ = 0.5 | Binary గరిష్ఠ విలువ = 1 |
| Child Impurity తక్కువగా ఉండటం మంచిది | Child Entropy తక్కువగా ఉండటం మంచిది |

### Memory Trick

- Gini: Probabilities ను Square చేయాలి.
- Entropy: Probability × Log Probability.
- Weighted Impurity: ప్రతి Child Impurity ను దాని Sample Proportion తో గుణించాలి.
- Gain: Parent Impurity నుంచి Weighted Child Impurity తీసివేయాలి.

---

## 🔢 12. Regression Tree – Mathematical Understanding

Regression Tree Numerical Values ను Predict చేస్తుంది.

ఇందులో సాధారణంగా Squared Error ఆధారిత Split Criterion ఉపయోగిస్తారు.

### Node Mean

$$
Mean = \frac{\sum y_i}{N}
$$

### Mean Squared Error

$$
MSE = \frac{1}{N}\sum_{i=1}^{N}(y_i-\bar y)^2
$$

ఇక్కడ:

- \(y_i\) = అసలు Target Value.
- \(\bar y\) = Target Values యొక్క Average.
- \(N\) = మొత్తం Samples.

### ఉదాహరణ

Target Values:

```text
10, 20, 30
```

ముందుగా Mean లెక్కిద్దాం.

$$
\bar y = \frac{10+20+30}{3} = 20
$$

ఇప్పుడు MSE:

$$
MSE = \frac{(10-20)^2+(20-20)^2+(30-20)^2}{3}
$$

$$
MSE = \frac{100+0+100}{3}
$$

$$
MSE \approx 66.67
$$

Regression Tree లో Child Nodes యొక్క Weighted Squared Error తగ్గేలా Split ఎంచుకుంటుంది.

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

### Code Explanation

1. `calculate_gini()` అనే Function తయారు చేశాం.
2. మొత్తం Samples సంఖ్యను తీసుకున్నాం.
3. ప్రతి Class యొక్క Probability లెక్కించాం.
4. ప్రతి Probability ను Square చేశాం.
5. వాటి మొత్తాన్ని 1 నుంచి తీసివేశాం.
6. Parent మరియు Child Gini విలువలను లెక్కించాం.
7. Weighted Gini మరియు Gini Gain లెక్కించాం.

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

## 🔬 16. Hyperparameters తో Experiments

`max_depth` మార్చి Model పనితీరును పరిశీలిద్దాం.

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

### ఏమి గమనించాలి?

- Tree చాలా చిన్నదిగా ఉంటే Underfitting జరగవచ్చు.
- Tree చాలా లోతుగా ఉంటే Overfitting జరగవచ్చు.
- సరైన Depth ఎంచుకుంటే కొత్త Data పై Model మెరుగ్గా పనిచేయవచ్చు.

ఒకే Test Split ఆధారంగా Model ఎంచుకోకూడదు. మరింత నమ్మదగిన Model Selection కోసం Cross Validation ఉపయోగించాలి.

---

## ❌ 17. సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన పద్ధతి |
|---|---|
| Gini లో Probability Square చేయడం మర్చిపోవడం | \(p_i^2\) ఉపయోగించాలి |
| Entropy లో Negative Sign మర్చిపోవడం | Formula ప్రారంభంలో Negative Sign ఉంటుంది |
| Child Impurity లను సాధారణ Average చేయడం | Weighted Average ఉపయోగించాలి |
| ఎక్కువ Weighted Gini ఉన్న Split ఎంచుకోవడం | తక్కువ Weighted Gini ఎంచుకోవాలి |
| తక్కువ Information Gain ఎంచుకోవడం | ఎక్కువ Information Gain ఉన్నది ఎంచుకోవాలి |
| Child Samples సంఖ్యను పట్టించుకోకపోవడం | Sample Proportion ఉపయోగించాలి |
| Training Data మాత్రమే Evaluate చేయడం | Unseen Data పై కూడా పరీక్షించాలి |
| Training Data లో Perfect Split వస్తే Model మంచిదని భావించడం | Generalization కూడా పరీక్షించాలి |

---

## 🎤 18. Interview Questions

**Q1. Gini Impurity అంటే ఏమిటి?**

ఒక Node లో Classes ఎంతవరకు కలిసిపోయి ఉన్నాయో కొలుస్తుంది.

**Q2. Gini Formula ఏమిటి?**

\(Gini = 1-\sum p_i^2\).

**Q3. Weighted Gini అంటే ఏమిటి?**

Child Nodes లోని Gini విలువల Sample-weighted Average.

**Q4. Gini Gain అంటే ఏమిటి?**

Parent Gini నుంచి Weighted Child Gini తీసివేయడం.

**Q5. Entropy అంటే ఏమిటి?**

Classification Node లోని Uncertainty ను కొలుస్తుంది.

**Q6. Information Gain అంటే ఏమిటి?**

Parent Entropy నుంచి Weighted Child Entropy తీసివేయడం.

**Q7. Gini ఉపయోగించినప్పుడు ఏ Split ఎంచుకోవాలి?**

తక్కువ Weighted Gini లేదా ఎక్కువ Gini Reduction ఉన్న Split.

**Q8. Information Gain ఉపయోగించినప్పుడు ఏ Split ఎంచుకోవాలి?**

ఎక్కువ Information Gain ఉన్న Split.

**Q9. Gini మరియు Entropy మధ్య తేడా ఏమిటి?**

ఇవి Classification Impurity ను కొలిచే రెండు వేర్వేరు పద్ధతులు.

**Q10. Regression Tree లో ఏ Criterion ఉపయోగిస్తారు?**

సాధారణంగా Squared Error ఆధారిత Criteria ఉపయోగిస్తారు.

---

## 🏋️ 19. Practice Exercises

### Exercise 1: Gini Calculation

ఒక Node లో:

- Yes = 4
- No = 6

లెక్కించండి:

1. Yes Probability.
2. No Probability.
3. Gini Impurity.

### Exercise 2: Entropy Calculation

ఒక Node లో:

- Pass = 3
- Fail = 3

Entropy లెక్కించండి.

### Exercise 3: Weighted Gini

Parent Node:

- Total = 10

Child Nodes:

- Left: 4 Samples, Gini = 0.25
- Right: 6 Samples, Gini = 0.40

Weighted Gini లెక్కించండి.

### Exercise 4: Information Gain

ఇచ్చినవి:

- Parent Entropy = 0.95
- Weighted Child Entropy = 0.40

Information Gain లెక్కించండి.

### Exercise 5: Best Split

| Split | Weighted Gini |
|---|---:|
| A | 0.30 |
| B | 0.15 |
| C | 0.25 |

Best Split ను గుర్తించండి.

---

## 🚀 20. Mini Project – Student Result Prediction

### లక్ష్యం

విద్యార్థి ఫలితాలను Predict చేయడానికి Decision Tree నిర్మించాలి.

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

### చేయాల్సిన పనులు

1. DataFrame Create చేయండి.
2. X మరియు y వేరు చేయండి.
3. Training మరియు Testing Data గా Split చేయండి.
4. Decision Tree Classifier Create చేయండి.
5. Model Train చేయండి.
6. Results Predict చేయండి.
7. Accuracy లెక్కించండి.
8. Confusion Matrix చూపించండి.
9. Tree ను Visualize చేయండి.
10. `max_depth` తో Experiments చేయండి.

---

## ⚡ 21. Quick Revision Table

| Concept | Formula / అర్థం |
|---|---|
| Gini | \(1-\sum p_i^2\) |
| Entropy | \(-\sum p_i\log_2 p_i\) |
| Weighted Gini | Child Gini యొక్క Weighted Average |
| Weighted Entropy | Child Entropy యొక్క Weighted Average |
| Gini Gain | Parent Gini − Weighted Child Gini |
| Information Gain | Parent Entropy − Weighted Child Entropy |
| Regression Mean | \(\sum y_i/N\) |
| MSE | \(\sum(y_i-\bar y)^2/N\) |

---

## 🧠 22. Memory Tricks

- 🟢 Gini = Square చేసి Subtract చేయాలి.
- 🎲 Entropy = Probability × Log.
- ⚖️ Weighted = Child Samples / Total Samples.
- 📉 Gini Gain = Parent − Child.
- 📈 Information Gain = Parent Entropy − Child Entropy.
- 🌳 Best Split = Impurity ఎక్కువగా తగ్గించేది.
- 🔢 Regression Leaf = Target Average.

### Four-Step Calculation Method

1. Class Probabilities లెక్కించాలి.
2. Parent Impurity లెక్కించాలి.
3. Child Impurities మరియు Weighted Impurity లెక్కించాలి.
4. Gain లెక్కించి Splits ను పోల్చాలి.

---

## 🔗 23. Official Resources

- [Scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
- [Plot Decision Tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html)

---

## ✅ 24. Self-Assessment Checklist

- [ ] Gini ను చేతితో లెక్కించగలను.
- [ ] Weighted Gini లెక్కించగలను.
- [ ] Gini Gain లెక్కించగలను.
- [ ] Entropy లెక్కించగలను.
- [ ] Weighted Entropy లెక్కించగలను.
- [ ] Information Gain లెక్కించగలను.
- [ ] రెండు Splits ను పోల్చగలను.
- [ ] Regression Tree MSE అర్థమైంది.
- [ ] Decision Tree Classifier నిర్మించగలను.
- [ ] Trained Tree ను Visualize చేయగలను.
- [ ] Interview లో Results వివరించగలను.

---

## 🎯 అధ్యాయం యొక్క చివరి సారాంశం

ఈ అధ్యాయంలో Decision Tree వెనుక ఉన్న ముఖ్యమైన Mathematical Concepts నేర్చుకున్నాం.

ముఖ్యమైన Calculations:

1. Gini Impurity.
2. Weighted Gini.
3. Gini Gain.
4. Entropy.
5. Weighted Entropy.
6. Information Gain.
7. Regression MSE.

**ముఖ్యమైన విషయం:** Decision Tree అనేది Child Nodes లో Impurity లేదా Error తగ్గేలా Splits ను ఎంచుకునే Algorithm.

**తదుపరి అధ్యాయం: Chapter 15 – Cross Validation**

