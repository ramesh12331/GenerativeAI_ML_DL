

# 🌳 అధ్యాయం 13: Decision Tree – Fundamentals

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు ఈ క్రింది విషయాలను అర్థం చేసుకుంటారు:

- Decision Tree అంటే ఏమిటి?
- Decision Tree ఎలా పనిచేస్తుంది?
- Root Node, Decision Node, Leaf Node అంటే ఏమిటి?
- Classification Tree మరియు Regression Tree మధ్య తేడా.
- Gini Impurity.
- Entropy.
- Information Gain.
- Decision Tree ఉత్తమ Feature ను ఎలా ఎంచుకుంటుంది?
- Overfitting మరియు Underfitting.
- ముఖ్యమైన Hyperparameters.
- Scikit-learn ఉపయోగించి Decision Tree Implementation.

---

## 🧠 2. Decision Tree అంటే ఏమిటి?

**Decision Tree** అనేది ఒక Supervised Machine Learning Algorithm.

ఇది Classification మరియు Regression రెండు రకాల సమస్యలను పరిష్కరించగలదు.

ఇది కొన్ని ప్రశ్నలను వరుసగా అడుగుతూ చివరికి ఒక Prediction ఇస్తుంది.

### 🌍 నిజ జీవిత ఉదాహరణ

మీరు క్రికెట్ ఆడాలా వద్దా అని నిర్ణయించుకోవాలనుకుంటున్నారు.

| పరిస్థితి | నిర్ణయం |
|---|---|
| వాతావరణం ఎండగా ఉందా? | ఉష్ణోగ్రత చూడాలి |
| ఉష్ణోగ్రత అనుకూలంగా ఉందా? | క్రికెట్ ఆడాలి |
| వర్షం పడుతోందా? | క్రికెట్ ఆడకూడదు |

ఇదే విధంగా Machine Learning లో Decision Tree డేటా నుంచి నిర్ణయాలు తీసుకోవడం నేర్చుకుంటుంది.

### 💡 సులభమైన నిర్వచనం

Features ఆధారంగా ప్రశ్నలు అడిగి, డేటాను చిన్న చిన్న భాగాలుగా విభజించి, చివరికి Prediction ఇచ్చే Tree ఆకారపు Machine Learning Model ను Decision Tree అంటారు.

---

## 🌳 3. Decision Tree నిర్మాణం

Decision Tree లో ముఖ్యమైన భాగాలు:

| Component | అర్థం |
|---|---|
| Root Node | చెట్టు ప్రారంభ స్థానం |
| Decision Node | ఒక Condition ను పరిశీలించే Node |
| Branch | రెండు Nodes మధ్య సంబంధం |
| Leaf Node | చివరి Prediction ఇచ్చే Node |
| Split | డేటాను విభజించడం |
| Parent Node | విభజనకు ముందు ఉన్న Node |
| Child Node | విభజన తర్వాత ఏర్పడే Node |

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

### 🔍 ఒక్కొక్క భాగాన్ని అర్థం చేసుకుందాం

- Root Node: Weather.
- Decision Node: Temperature.
- Branch: Sunny, Rainy, High, Normal.
- Leaf Node: Yes లేదా No.

**గుర్తుంచుకోండి:** Root Node అనేది ప్రారంభ స్థానం. Leaf Node అనేది చివరి Prediction.

---

## ⚙️ 4. Decision Tree ఎలా పనిచేస్తుంది?

Decision Tree మొత్తం Dataset ను చిన్న చిన్న Groups గా విభజిస్తూ పనిచేస్తుంది.

### Step-by-Step Process

1. మొదట Training Dataset తీసుకుంటుంది.
2. అందులో ఉన్న Features ను పరిశీలిస్తుంది.
3. సరైన Feature మరియు Split Condition ను ఎంచుకుంటుంది.
4. Dataset ను చిన్న Groups గా విభజిస్తుంది.
5. ఏర్పడిన Groups ఎంతవరకు ఒకే విధమైన Target Values కలిగి ఉన్నాయో పరిశీలిస్తుంది.
6. ప్రతి Group పై మళ్లీ Split చేస్తుంది.
7. ఆపాల్సిన Condition వచ్చే వరకు ఈ ప్రక్రియ కొనసాగుతుంది.
8. చివరికి Leaf Node ద్వారా Prediction ఇస్తుంది.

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

### 💡 ముఖ్యమైన విషయం

Decision Tree ఒకే రకమైన Target Values ఉన్న Groups ను సృష్టించడానికి ప్రయత్నిస్తుంది.

ఉదాహరణకు:

- Classification లో ఒక Group లో ఒకే Class ఉంటే దానిని Pure Node అంటారు.
- Regression లో ఒక Group లో Target Values ఒకేలా ఉంటే అది పూర్తిగా Pure Group అవుతుంది.

---

## 🧩 5. Decision Tree రకాలు

Decision Tree లో ప్రధానంగా రెండు రకాలు ఉంటాయి.

| రకం | ఉపయోగం | ఉదాహరణ |
|---|---|---|
| Classification Tree | Categories ను Predict చేస్తుంది | Spam / Not Spam |
| Regression Tree | సంఖ్యలను Predict చేస్తుంది | House Price |

### 5.1 Classification Tree

Classification Tree ఒక Category లేదా Class ను Predict చేస్తుంది.

ఉదాహరణలు:

- Yes / No
- Pass / Fail
- Spam / Not Spam
- Cat / Dog

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
```

### 5.2 Regression Tree

Regression Tree ఒక Numerical Value ను Predict చేస్తుంది.

ఉదాహరణలు:

- ఇంటి ధర.
- జీతం.
- ఉష్ణోగ్రత.
- ఉత్పత్తుల డిమాండ్.

```python
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor()
```

### 🔍 Classification vs Regression

| Feature | Classification Tree | Regression Tree |
|---|---|---|
| Output | Category | Number |
| ఉదాహరణ | Pass / Fail | Salary |
| Split Criteria | Gini, Entropy | Squared Error |
| Leaf Prediction | Class లేదా Class Probability | Target Average |
| Scikit-learn Class | DecisionTreeClassifier | DecisionTreeRegressor |

---

## 📐 6. ముఖ్యమైన Mathematical Concepts

Decision Tree డేటాను ఎలా విభజించాలో నిర్ణయించడానికి కొన్ని Mathematical Concepts ఉపయోగిస్తుంది.

Classification లో ముఖ్యంగా ఈ రెండు ఉపయోగిస్తారు:

1. Gini Impurity.
2. Entropy.

Information Gain అనేది Split చేసిన తర్వాత Entropy ఎంత తగ్గిందో తెలియజేస్తుంది.

### 6.1 Gini Impurity

ఒక Node లో ఉన్న Classes ఎంతవరకు కలిసిపోయి ఉన్నాయో కొలిచే పద్ధతిని Gini Impurity అంటారు.

**Formula:**

$$
Gini = 1 - \sum_{i=1}^{n} p_i^2
$$

ఇక్కడ:

- \(p_i\) = ఒక Class కు చెందిన Samples నిష్పత్తి.
- \(n\) = మొత్తం Classes సంఖ్య.

**ఉదాహరణ:**

ఒక Node లో:

- 5 Yes Samples.
- 5 No Samples.

మొత్తం Samples = 10.

$$
p(Yes) = \frac{5}{10} = 0.5
$$

$$
p(No) = \frac{5}{10} = 0.5
$$

ఇప్పుడు Formula లో Substitute చేద్దాం.

$$
Gini = 1 - (0.5^2 + 0.5^2)
$$

$$
Gini = 1 - 0.5
$$

$$
Gini = 0.5
$$

**దీని అర్థం:**

- Gini = 0 అయితే Node పూర్తిగా Pure గా ఉంటుంది.
- Gini ఎక్కువగా ఉంటే Classes ఎక్కువగా కలిసిపోయి ఉంటాయి.
- Binary Classification లో గరిష్ఠ Gini విలువ 0.5.

### 6.2 Entropy

ఒక Dataset లో ఎంత Uncertainty లేదా Impurity ఉందో కొలిచే పద్ధతిని Entropy అంటారు.

**Formula:**

$$
Entropy = -\sum_{i=1}^{n} p_i\log_2(p_i)
$$

ఇక్కడ:

- \(p_i\) = ఒక Class కు చెందిన Samples నిష్పత్తి.
- \(\log_2\) = Base 2 Logarithm.

**ఉదాహరణ:**

ఒక Node లో 5 Yes మరియు 5 No Samples ఉన్నాయి.

$$
Entropy = -[0.5\log_2(0.5) + 0.5\log_2(0.5)]
$$

$$
Entropy = 1
$$

**దీని అర్థం:**

- Entropy = 0 అయితే Node పూర్తిగా Pure గా ఉంటుంది.
- Entropy ఎక్కువగా ఉంటే Uncertainty ఎక్కువగా ఉంటుంది.
- Binary Classification లో గరిష్ఠ Entropy విలువ 1.

### 6.3 Information Gain

ఒక Parent Node ను Child Nodes గా విభజించినప్పుడు Entropy ఎంత తగ్గిందో తెలియజేసేది Information Gain.

**Formula:**

$$
IG = Entropy(Parent) - Weighted\ Entropy(Children)
$$

Weighted Child Entropy:

$$
Weighted\ Entropy =
\sum_{j=1}^{k}
\frac{N_j}{N}Entropy(Child_j)
$$

ఇక్కడ:

- \(N\) = Parent Node లోని మొత్తం Samples.
- \(N_j\) = Child Node లోని Samples.
- \(k\) = Child Nodes సంఖ్య.

**అర్థం:**

- Information Gain ఎక్కువగా ఉంటే Entropy ఎక్కువగా తగ్గిందని అర్థం.
- Information Gain ఆధారంగా Split ఎంచుకునేటప్పుడు ఎక్కువ విలువ ఉన్న Split ను ప్రాధాన్యంగా తీసుకుంటారు.

**గమనిక:** Gini, Entropy, Information Gain యొక్క పూర్తి Mathematical Calculations ను Chapter 14 లో నేర్చుకుందాం.

---

## 🎯 7. Decision Tree ఉత్తమ Feature ను ఎలా ఎంచుకుంటుంది?

Decision Tree అన్ని Features ను పరిశీలించి, డేటాను బాగా విభజించే Feature మరియు Split Condition ను ఎంచుకుంటుంది.

### Classification కోసం

సాధారణంగా ఉపయోగించే Criteria:

- Gini Impurity.
- Entropy / Information Gain.

### Regression కోసం

సాధారణంగా ఉపయోగించే Criteria:

- Squared Error.
- Variance Reduction.

Regression Tree లో ఒక Leaf Node సాధారణంగా ఆ Leaf లోని Training Samples యొక్క Target Mean ను Prediction గా ఇస్తుంది.

### ఉదాహరణ

ఒక విద్యార్థి పరీక్షలో Pass అవుతాడా లేదా Predict చేయాలి అనుకుందాం.

మన దగ్గర ఉన్న Features:

- Study Hours.
- Attendance.
- Previous Marks.

ఈ Features లో ఏది Pass మరియు Fail విద్యార్థులను బాగా వేరు చేస్తుందో Decision Tree పరిశీలిస్తుంది.

Dataset లో మొదట ఉన్న Feature నే ఎంచుకోదు.

---

## 🌱 8. Regression Tree – ప్రాథమిక అవగాహన

Regression Tree సంఖ్యలను Predict చేస్తుంది.

ఉదాహరణకు:

| Study Hours | Exam Score |
|---:|---:|
| 1 | 35 |
| 2 | 45 |
| 3 | 55 |
| 4 | 65 |
| 5 | 75 |

ఇప్పుడు Decision Tree Study Hours ఆధారంగా డేటాను Groups గా విభజిస్తుంది.

```text
          Study Hours <= 3
             /       \
           Yes        No
            |          |
        Predict 45  Predict 70
```

ఇక్కడ Predictions అనేవి ఆయా Groups లోని Scores యొక్క Average.

మొదటి Group:

$$
\frac{35+45+55}{3}=45
$$

రెండవ Group:

$$
\frac{65+75}{2}=70
$$

ఇది Regression Tree Leaf Prediction ఎలా పనిచేస్తుందో చూపించే సరళమైన ఉదాహరణ.

---

## ⚖️ 9. Overfitting మరియు Underfitting

### Overfitting

Decision Tree Training Data లోని ముఖ్యమైన Patterns తో పాటు Noise ను కూడా ఎక్కువగా నేర్చుకున్నప్పుడు Overfitting జరుగుతుంది.

లక్షణాలు:

- Training Accuracy చాలా ఎక్కువగా ఉంటుంది.
- Testing Accuracy తక్కువగా ఉండవచ్చు.
- Tree అవసరానికి మించి పెద్దదిగా మారుతుంది.

### Underfitting

Decision Tree చాలా సింపుల్ గా ఉండి ముఖ్యమైన Patterns ను కూడా నేర్చుకోలేకపోతే Underfitting జరుగుతుంది.

లక్షణాలు:

- Training Accuracy తక్కువగా ఉంటుంది.
- Testing Accuracy కూడా తక్కువగా ఉంటుంది.
- Tree లో Splits చాలా తక్కువగా ఉండవచ్చు.

### పోలిక

| Overfitting | Underfitting |
|---|---|
| Noise ను కూడా నేర్చుకుంటుంది | ముఖ్యమైన Patterns ను గుర్తించదు |
| Tree చాలా లోతుగా ఉండవచ్చు | Tree చాలా చిన్నదిగా ఉండవచ్చు |
| Training Performance ఎక్కువ | Training Performance తక్కువ |
| కొత్త Data పై సరిగ్గా పనిచేయకపోవచ్చు | కొత్త Data పై కూడా సరిగ్గా పనిచేయకపోవచ్చు |

### 💡 పరిష్కారం

Tree Complexity ను నియంత్రించడానికి:

- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_leaf_nodes`
- `ccp_alpha`

వంటి Parameters ఉపయోగిస్తారు.

---

## 🎛️ 10. ముఖ్యమైన Decision Tree Hyperparameters

Hyperparameters అనేవి Model ఎలా నిర్మించబడాలో నియంత్రించే Settings.

| Hyperparameter | అర్థం |
|---|---|
| `criterion` | Split Quality ను కొలుస్తుంది |
| `splitter` | Split ఎంచుకునే విధానం |
| `max_depth` | Tree గరిష్ఠ లోతు |
| `min_samples_split` | Node Split చేయడానికి కావలసిన కనీస Samples |
| `min_samples_leaf` | ప్రతి Leaf లో ఉండాల్సిన కనీస Samples |
| `max_features` | ఒక Split కోసం పరిశీలించే గరిష్ఠ Features |
| `max_leaf_nodes` | గరిష్ఠ Leaf Nodes సంఖ్య |
| `random_state` | Results పునరావృతం కావడానికి ఉపయోగపడుతుంది |
| `ccp_alpha` | Cost-Complexity Pruning ను నియంత్రిస్తుంది |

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

### ముఖ్యమైన Parameters వివరణ

**1. max_depth**

Tree ఎంత లోతు వరకు పెరగాలో నిర్ణయిస్తుంది.

- తక్కువ Depth: సులభమైన Tree.
- ఎక్కువ Depth: క్లిష్టమైన Tree.

**2. min_samples_split**

ఒక Node ను Split చేయడానికి కనీసం ఎన్ని Samples ఉండాలో నిర్ణయిస్తుంది.

**3. min_samples_leaf**

ప్రతి Leaf Node లో కనీసం ఎన్ని Samples ఉండాలో నిర్ణయిస్తుంది.

**4. criterion**

Classification కోసం సాధారణంగా `gini`, `entropy` ఉపయోగిస్తారు.

Regression కోసం `squared_error`, `absolute_error`, `friedman_mse`, `poisson` వంటి Criteria అందుబాటులో ఉన్నాయి. వీటి ఉపయోగం Model అవసరాలపై ఆధారపడి ఉంటుంది.

**5. ccp_alpha**

Cost-Complexity Pruning ను నియంత్రిస్తుంది. సాధారణంగా దీని విలువ పెరిగే కొద్దీ Tree చిన్నదిగా మారుతుంది.

---

## ✂️ 11. Pruning అంటే ఏమిటి?

Decision Tree లో అవసరం లేని Branches ను తొలగించడాన్ని Pruning అంటారు.

ఇది Tree Complexity ను తగ్గించడంలో మరియు కొత్త Data పై Model పనితీరును మెరుగుపరచడంలో సహాయపడవచ్చు.

| రకం | అర్థం |
|---|---|
| Pre-pruning | Tree ఎక్కువగా పెరగకుండా ముందే ఆపడం |
| Post-pruning | Tree నిర్మించిన తర్వాత అవసరం లేని Branches తొలగించడం |

ఉదాహరణలు:

- Pre-pruning: `max_depth`, `min_samples_leaf`.
- Post-pruning: Scikit-learn లో `ccp_alpha`.

---

## 📈 12. Decision Boundaries

Decision Tree Non-linear Decision Boundaries ను నేర్చుకోగలదు.

Linear Model లాగా ఒకే సరళ రేఖతో నిర్ణయం తీసుకోవాల్సిన అవసరం లేదు.

Features పై వివిధ Thresholds ఉపయోగించి Feature Space ను అనేక ప్రాంతాలుగా విభజించగలదు.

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

ఇక్కడ నిజమైన Decision Regions అనేవి Dataset మరియు Model నేర్చుకున్న Splits పై ఆధారపడి ఉంటాయి.

---

## 🆚 13. Gini vs Entropy

| Gini Impurity | Entropy |
|---|---|
| Impurity ను కొలుస్తుంది | Uncertainty ను కొలుస్తుంది |
| Squared Probabilities ఉపయోగిస్తుంది | Logarithms ఉపయోగిస్తుంది |
| సాధారణంగా గణన సులభం | Logarithmic Calculations ఉంటాయి |
| కనీస విలువ 0 | కనీస విలువ 0 |
| Binary Classes లో గరిష్ఠం 0.5 | Binary Classes లో గరిష్ఠం 1 |

**గుర్తుంచుకోండి:** రెండూ ఉపయోగకరమైన Criteria. అన్ని పరిస్థితుల్లో ఒకటే ఉత్తమమని చెప్పలేం. చాలాసార్లు రెండూ దగ్గరగా ఉన్న Trees ను ఇస్తాయి.

---

## ⭐ 14. Decision Tree Advantages

1. సులభంగా అర్థం చేసుకోవచ్చు.
2. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
3. Non-linear Relationships ను నేర్చుకోగలదు.
4. Feature Scaling అవసరం ఉండదు.
5. Data Preprocessing తక్కువగా అవసరమవుతుంది.
6. Feature Importance ను అంచనా వేయగలదు.

## ⚠️ 15. Decision Tree Disadvantages

1. Overfitting త్వరగా జరగవచ్చు.
2. Training Data లో చిన్న మార్పు వచ్చినా Tree మారవచ్చు.
3. Greedy Splitting వల్ల Global Optimal Tree వస్తుందని హామీ లేదు.
4. పెద్ద Trees అర్థం చేసుకోవడం కష్టంగా ఉంటుంది.
5. Impurity-based Feature Importance ఎక్కువ Cardinality ఉన్న Features వైపు మొగ్గు చూపవచ్చు.
6. Random Forest వంటి Ensemble Models కంటే Single Tree పనితీరు తక్కువగా ఉండవచ్చు.

---

## 🧪 16. Practical Implementation – Classification Tree

ఈ ఉదాహరణలో Scikit-learn లోని Iris Dataset ఉపయోగిస్తాము.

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

### Step 8: Visualize Decision Tree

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

**Expected Output:** Model Predictions, Accuracy, Confusion Matrix, Classification Report మరియు Decision Rules కనిపిస్తాయి. Accuracy అనేది Dataset Split మరియు Model Settings పై ఆధారపడి ఉంటుంది.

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

**గుర్తుంచుకోండి:**

- Classification: Categories ను Predict చేస్తుంది.
- Regression: Numerical Values ను Predict చేస్తుంది.

---

## 🔍 18. Feature Importance

Decision Tree లో ఏ Features Split సమయంలో ఎంతవరకు Impurity తగ్గించాయో ఒక అంచనాను ఇవ్వగలదు.

```python
importance = model.feature_importances_

print(importance)
```

Classification Model కోసం:

```python
for name, score in zip(iris.feature_names, model.feature_importances_):
    print(name, ":", score)
```

**ముఖ్యమైన విషయం:** Impurity-based Feature Importance అనేది ఒక Feature కారణమని నిరూపించదు. ఎక్కువ Cardinality ఉన్న Features కు Bias ఉండవచ్చు. Permutation Importance కూడా ఉపయోగకరమైన ప్రత్యామ్నాయం.

---

## ❌ 19. సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన అవగాహన |
|---|---|
| Decision Tree కు Scaling తప్పనిసరి | సాధారణంగా Scaling అవసరం లేదు |
| Deep Tree ఎప్పుడూ మంచిది | Deep Tree Overfitting కు దారితీయవచ్చు |
| Gini మరియు Entropy ఒకటే | రెండూ వేర్వేరు Impurity Measures |
| Decision Tree Classification మాత్రమే చేస్తుంది | Regression కూడా చేస్తుంది |
| Training Accuracy చాలు | కొత్త Data పై కూడా పరీక్షించాలి |
| Feature Importance అంటే కారణం | Importance అనేది Causation కాదు |
| అన్ని Datasets కు Accuracy సరిపోతుంది | Imbalanced Data లో Precision, Recall, F1 కూడా చూడాలి |

---

## 🎤 20. Interview Questions and Answers

**Q1. Decision Tree అంటే ఏమిటి?**

Features ఆధారంగా నిర్ణయాలు తీసుకుంటూ Prediction ఇచ్చే Supervised Machine Learning Algorithm.

**Q2. Decision Tree లో ఎన్ని ప్రధాన రకాలు ఉన్నాయి?**

Classification Tree మరియు Regression Tree.

**Q3. Root Node అంటే ఏమిటి?**

Decision Tree ప్రారంభమయ్యే Node.

**Q4. Leaf Node అంటే ఏమిటి?**

చివరి Prediction ఇచ్చే Node.

**Q5. Gini Impurity అంటే ఏమిటి?**

ఒక Node లో Classes ఎంతవరకు కలిసిపోయి ఉన్నాయో కొలిచే పద్ధతి.

**Q6. Entropy అంటే ఏమిటి?**

Dataset లోని Uncertainty ను కొలిచే పద్ధతి.

**Q7. Information Gain అంటే ఏమిటి?**

Split చేసిన తర్వాత Entropy ఎంత తగ్గిందో తెలియజేసే కొలమానం.

**Q8. Pruning అంటే ఏమిటి?**

అవసరం లేని Branches ను తొలగించి Tree Complexity తగ్గించడం.

**Q9. Decision Tree కు Feature Scaling అవసరమా?**

సాధారణంగా అవసరం లేదు.

**Q10. Decision Tree లో ప్రధానమైన Disadvantage ఏమిటి?**

Overfitting జరగవచ్చు మరియు Training Data లో మార్పులకు Model సులభంగా మారవచ్చు.

**Q11. max_depth అంటే ఏమిటి?**

Tree యొక్క గరిష్ఠ లోతు.

**Q12. Classification మరియు Regression Tree మధ్య తేడా ఏమిటి?**

Classification Categories ను Predict చేస్తుంది. Regression Numerical Values ను Predict చేస్తుంది.

---

## 🏋️ 21. Practice Questions

### Beginner Level

1. Decision Tree ను నిర్వచించండి.
2. Root Node మరియు Leaf Node వివరించండి.
3. Branch అంటే ఏమిటి?
4. Classification Tree వివరించండి.
5. Regression Tree వివరించండి.

### Intermediate Level

6. Gini Impurity అంటే ఏమిటి?
7. Entropy అంటే ఏమిటి?
8. Information Gain వివరించండి.
9. Overfitting అంటే ఏమిటి?
10. Pruning అంటే ఏమిటి?

### Practical Level

11. Iris Dataset Load చేయండి.
12. DecisionTreeClassifier ఉపయోగించి Model Train చేయండి.
13. `max_depth` ను 2 నుంచి 5 వరకు మార్చండి.
14. Training మరియు Testing Accuracy పోల్చండి.
15. `plot_tree()` ఉపయోగించి Tree ను Visualize చేయండి.

---

## 🚀 22. Mini Project – Student Pass Prediction

### లక్ష్యం

Study Hours మరియు Attendance ఆధారంగా విద్యార్థి Pass అవుతాడా లేదా Predict చేయాలి.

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

### చేయాల్సిన పనులు

1. Pandas DataFrame Create చేయండి.
2. Features మరియు Target వేరు చేయండి.
3. Training మరియు Testing Data గా Split చేయండి.
4. DecisionTreeClassifier Create చేయండి.
5. Model Train చేయండి.
6. Student Results Predict చేయండి.
7. Model ను Evaluate చేయండి.
8. Decision Tree ను Visualize చేయండి.

---

## ⚡ 23. Quick Revision

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Decision Tree | Tree ఆకారపు Prediction Model |
| Root Node | ప్రారంభ స్థానం |
| Decision Node | Condition ను పరిశీలిస్తుంది |
| Branch | ఒక మార్గం లేదా ఫలితం |
| Leaf Node | చివరి Prediction |
| Classification | Categories |
| Regression | Numbers |
| Gini | Impurity |
| Entropy | Uncertainty |
| Information Gain | Entropy తగ్గుదల |
| Pruning | అవసరం లేని Branches తొలగించడం |
| Overfitting | Noise కూడా నేర్చుకోవడం |
| Underfitting | ముఖ్యమైన Patterns గుర్తించకపోవడం |
| max_depth | Tree లోతును నియంత్రిస్తుంది |

---

## 🧠 24. Memory Tricks

- 🌳 Root = ప్రారంభం.
- ❓ Decision Node = ప్రశ్న.
- 🌿 Branch = సమాధానం లేదా మార్గం.
- 🍃 Leaf = చివరి Prediction.
- 📉 Gini = Impurity.
- 🎲 Entropy = Uncertainty.
- 📈 Information Gain = Entropy తగ్గుదల.
- ✂️ Pruning = అదనపు Branches తొలగించడం.
- 📏 max_depth = Tree ఎత్తు.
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

- [ ] Decision Tree అంటే ఏమిటో అర్థమైంది.
- [ ] Root, Decision, Leaf Nodes గుర్తించగలను.
- [ ] Classification మరియు Regression Trees అర్థమయ్యాయి.
- [ ] Gini Impurity అర్థమైంది.
- [ ] Entropy అర్థమైంది.
- [ ] Information Gain అర్థమైంది.
- [ ] Overfitting మరియు Underfitting అర్థమయ్యాయి.
- [ ] ముఖ్యమైన Hyperparameters తెలుసు.
- [ ] Pruning అర్థమైంది.
- [ ] Scikit-learn ఉపయోగించి Decision Tree నిర్మించగలను.
- [ ] Decision Tree ను Visualize చేయగలను.

---

## 🎯 అధ్యాయం యొక్క చివరి సారాంశం

Decision Tree అనేది Features ఆధారంగా వరుసగా నిర్ణయాలు తీసుకుంటూ Prediction ఇచ్చే Supervised Machine Learning Algorithm.

ఇది Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.

Classification లో Gini Impurity లేదా Entropy ఉపయోగించి Splits ను పరిశీలిస్తుంది. Information Gain అనేది Entropy ఎంత తగ్గిందో తెలియజేస్తుంది.

Regression లో సాధారణంగా Squared Error ఆధారిత Criteria ఉపయోగిస్తారు.

**తదుపరి అధ్యాయం: Chapter 14 – Decision Tree: Mathematical Calculations and Implementation**

తదుపరి అధ్యాయంలో Gini Calculations, Entropy Calculations, Information Gain, Weighted Impurity మరియు పూర్తి Decision Tree Implementation ను ఒక్కొక్క దశగా నేర్చుకుందాం.

