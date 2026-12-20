

# 📘 అధ్యాయం 12: K-Nearest Neighbors (KNN)

> 🎯 **లక్ష్యం:** KNN ఎలా పనిచేస్తుంది, దగ్గరలో ఉన్న డేటా పాయింట్ల ఆధారంగా ఎలా Prediction చేస్తుంది, Distance ఎలా లెక్కించాలి, NumPy మరియు Scikit-learn ఉపయోగించి ఎలా అమలు చేయాలి అనే విషయాలను నేర్చుకోవడం.

## 📚 విషయ సూచిక

1. నేర్చుకోవాల్సిన అంశాలు
2. KNN పరిచయం
3. KNN ఎలా పనిచేస్తుంది?
4. K అంటే ఏమిటి?
5. Distance Metrics
6. చేతితో KNN లెక్కింపు
7. Feature Scaling
8. Classification మరియు Regression
9. NumPy Implementation
10. Scikit-learn Implementation
11. Hyperparameter Tuning
12. ప్రయోజనాలు మరియు పరిమితులు
13. సాధారణ తప్పులు
14. Interview Questions
15. Practice Questions
16. Mini Project
17. Quick Revision
18. Memory Tricks
19. Self-Assessment

---

## 🎯 1. నేర్చుకోవాల్సిన అంశాలు

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు తెలుసుకోవాల్సినవి:

- K-Nearest Neighbors అంటే ఏమిటి?
- KNN ఎలా పనిచేస్తుంది?
- K విలువ అంటే ఏమిటి?
- వివిధ Distance Metrics.
- Feature Scaling ఎందుకు అవసరం?
- KNN Classification మరియు Regression.
- NumPy ఉపయోగించి KNN అమలు చేయడం.
- Scikit-learn ఉపయోగించి KNN Model నిర్మించడం.
- Cross-validation ద్వారా మంచి K విలువను ఎంచుకోవడం.

## 🧠 2. K-Nearest Neighbors (KNN) అంటే ఏమిటి?

**K-Nearest Neighbors (KNN)** అనేది ఒక Supervised Machine Learning Algorithm.

ఇది కొత్త Data Point వచ్చినప్పుడు, Training Dataset లో దానికి దగ్గరగా ఉన్న K Data Points ను పరిశీలించి Prediction చేస్తుంది.

### 💡 సులభమైన నిర్వచనం

**మనకు తెలియని కొత్త Data Point కు దగ్గరగా ఉన్న Data Points ను చూసి దాని ఫలితాన్ని నిర్ణయించే Algorithm నే KNN అంటారు.**

### 🍎 నిజ జీవిత ఉదాహరణ

ఒక పండును Apple లేదా Orange అని గుర్తించాలి అనుకుందాం.

కొత్త పండు వివరాలు:

- Weight = 150 grams
- Color score = 7

ఇప్పటికే ఉన్న పండ్ల Dataset లో ఈ కొత్త పండుకు దగ్గరగా ఉన్న పండ్లను KNN గుర్తిస్తుంది.

ఆ దగ్గరలో ఉన్న పండ్లలో ఏ రకం ఎక్కువగా ఉందో చూసి కొత్త పండును ఆ రకంగా Prediction చేస్తుంది.

### 📖 ముఖ్యమైన నిర్వచనాలు

| పదం | అర్థం |
|---|---|
| Supervised Learning | Label ఉన్న Training Data ద్వారా నేర్చుకోవడం. |
| K | పరిశీలించే దగ్గరి Data Points సంఖ్య. |
| Neighbors | కొత్త Data Point కు దగ్గరగా ఉన్న Points. |
| Distance | రెండు Data Points మధ్య దూరం. |
| Classification | ఒక Category లేదా Class ను Prediction చేయడం. |
| Regression | ఒక Numerical Value ను Prediction చేయడం. |
| Non-parametric | ముందుగానే ఒక నిర్దిష్ట Mathematical Relationship ను ఊహించదు. |
| Instance-based | గత Training Examples ను ఉపయోగించి Prediction చేస్తుంది. |
| Lazy Learner | Training సమయంలో పెద్ద Model ను నిర్మించకుండా Data ను నిల్వచేసి Prediction సమయంలో ఎక్కువ లెక్కలు చేస్తుంది. |

### ⭐ ముఖ్యమైన విషయాలు

KNN అనేది:

- Supervised Algorithm.
- Non-parametric Algorithm.
- Instance-based Algorithm.
- Lazy Learning Algorithm.
- Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.

## ⚙️ 3. KNN ఎలా పనిచేస్తుంది?

KNN ఈ క్రింది దశలను అనుసరిస్తుంది:

1. Training Dataset ను నిల్వ చేస్తుంది.
2. K విలువను ఎంచుకుంటుంది.
3. కొత్త Data Point ను తీసుకుంటుంది.
4. కొత్త Point మరియు Training Points మధ్య Distance లెక్కిస్తుంది.
5. Distance ఆధారంగా Sort చేస్తుంది.
6. దగ్గరగా ఉన్న K Neighbors ను ఎంచుకుంటుంది.
7. Voting లేదా Averaging ద్వారా Prediction చేస్తుంది.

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

### 🍎 సులభమైన ఉదాహరణ

కొత్త Data Point కు దగ్గరగా ఉన్న Neighbors:

| Neighbor | Class |
|---|---|
| Neighbor 1 | Apple |
| Neighbor 2 | Orange |
| Neighbor 3 | Apple |
| Neighbor 4 | Apple |
| Neighbor 5 | Orange |

K = 5 అనుకుందాం.

- Apple = 3 Votes.
- Orange = 2 Votes.

**Prediction = Apple**

అంటే ఎక్కువ Votes వచ్చిన Class ను KNN ఎంచుకుంటుంది.

## 🔢 4. K అంటే ఏమిటి?

**K అంటే Prediction చేయడానికి పరిశీలించే దగ్గరి Neighbors సంఖ్య.**

ఉదాహరణకు:

- K = 1 → దగ్గరలో ఉన్న ఒక Point ను మాత్రమే పరిశీలిస్తుంది.
- K = 3 → దగ్గరలో ఉన్న మూడు Points ను పరిశీలిస్తుంది.
- K = 5 → దగ్గరలో ఉన్న ఐదు Points ను పరిశీలిస్తుంది.
- K = 7 → దగ్గరలో ఉన్న ఏడు Points ను పరిశీలిస్తుంది.

### 📊 K విలువ మారితే ఏమవుతుంది?

| K Value | ప్రవర్తన | సమస్య |
|---|---|---|
| K = 1 | దగ్గరలో ఉన్న ఒక Point మాత్రమే ఉపయోగిస్తుంది | Noise వల్ల Overfitting రావచ్చు |
| Small K | స్థానిక Pattern ను ఎక్కువగా అనుసరిస్తుంది | High Variance |
| Medium K | ఎక్కువ Neighbors ను పరిశీలిస్తుంది | మంచి ప్రారంభ ఎంపిక కావచ్చు |
| Large K | ఎక్కువ Points ను పరిశీలిస్తుంది | Underfitting రావచ్చు |
| Very Large K | Dataset లోని చాలా Points ప్రభావం చూపుతాయి | స్థానిక Patterns ను పట్టించుకోకపోవచ్చు |

### 🎯 Bias మరియు Variance

- Small K → సాధారణంగా Low Bias, High Variance.
- Large K → సాధారణంగా High Bias, Low Variance.

**ముఖ్యమైన విషయం:** అన్ని Dataset లకు ఒకే Best K ఉండదు. Validation లేదా Cross-validation ఉపయోగించి ఎంచుకోవాలి.

### ⚠️ Odd K ఎప్పుడూ మంచిదేనా?

అవసరం లేదు.

Binary Classification లో Odd K ఉపయోగించడం వల్ల Voting Tie వచ్చే అవకాశం తగ్గుతుంది. కానీ Multiple Classes ఉన్నప్పుడు Tie రాకుండా ఉంటుందని హామీ లేదు.

### 💡 గుర్తుంచుకునే చిట్కా

- Small K = చిన్న పరిధి.
- Large K = పెద్ద పరిధి.
- K చాలా తక్కువ = Noise ప్రభావం ఎక్కువ.
- K చాలా ఎక్కువ = సాధారణీకరణ ఎక్కువ.

## 📐 5. Distance Metrics

Distance Metrics అనేవి రెండు Data Points మధ్య ఎంత దూరం ఉందో లెక్కించడానికి ఉపయోగపడతాయి.

### 5.1 Euclidean Distance

**Euclidean Distance అంటే రెండు Points మధ్య ఉన్న సరళరేఖ దూరం.**

Formula:

$$
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

రెండు Dimensions ఉన్నప్పుడు:

$$
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
$$

ఉదాహరణ:

Point A = (2, 3)

Point B = (5, 7)

$$
d=\sqrt{(5-2)^2+(7-3)^2}
$$

$$
d=\sqrt{3^2+4^2}
$$

$$
d=\sqrt{9+16}=\sqrt{25}
$$

$$
\boxed{d=5}
$$

### 5.2 Manhattan Distance

**Manhattan Distance అంటే Coordinates మధ్య Absolute Differences మొత్తాన్ని లెక్కించడం.**

Formula:

$$
d(x,y)=\sum_{i=1}^{n}|x_i-y_i|
$$

ఉదాహరణ:

A = (2, 3)

B = (5, 7)

$$
d=|5-2|+|7-3|
$$

$$
d=3+4
$$

$$
\boxed{d=7}
$$

### 5.3 Minkowski Distance

Minkowski Distance అనేది Generalized Distance Formula.

$$
d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
$$

ఇక్కడ:

- p = 1 → Manhattan Distance.
- p = 2 → Euclidean Distance.

### 5.4 Hamming Distance

రెండు Binary లేదా Categorical Vectors లో ఎన్ని స్థానాల్లో తేడా ఉందో లెక్కిస్తుంది.

ఉదాహరణ:

```text
A = 1 0 1 1
B = 1 1 0 1
```

తేడా ఉన్న స్థానాలు = 2.

**Hamming Distance = 2.**

### 📊 Distance Comparison

| Metric | అర్థం | ఉపయోగం |
|---|---|---|
| Euclidean | సరళరేఖ దూరం | Numerical Data |
| Manhattan | Absolute Differences మొత్తం | Grid లాంటి కదలికలు మరియు Numerical Data |
| Minkowski | Generalized Distance | వివిధ Distance లెక్కలు |
| Hamming | భిన్నమైన స్థానాల సంఖ్య | Binary లేదా Categorical Vectors |

## 🔢 6. చేతితో KNN లెక్కింపు

ఇప్పుడు ఒక పూర్తి Classification సమస్యను పరిష్కరిద్దాం.

### 📋 Dataset

| Point | X | Y | Class |
|---|---:|---:|---|
| A | 1 | 1 | Red |
| B | 2 | 2 | Red |
| C | 3 | 1 | Red |
| D | 6 | 5 | Blue |
| E | 7 | 7 | Blue |

కొత్త Data Point:

$$
Q=(4,3)
$$

ఎంచుకున్న K విలువ:

$$
K=3
$$

### Step 1: Euclidean Distances లెక్కించడం

Formula:

$$
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
$$

Q నుండి A వరకు:

$$
d(Q,A)=\sqrt{(4-1)^2+(3-1)^2}
$$

$$
=\sqrt{9+4}=\sqrt{13}=3.606
$$

Q నుండి B వరకు:

$$
d(Q,B)=\sqrt{(4-2)^2+(3-2)^2}
$$

$$
=\sqrt{4+1}=\sqrt{5}=2.236
$$

Q నుండి C వరకు:

$$
d(Q,C)=\sqrt{(4-3)^2+(3-1)^2}
$$

$$
=\sqrt{1+4}=\sqrt{5}=2.236
$$

Q నుండి D వరకు:

$$
d(Q,D)=\sqrt{(4-6)^2+(3-5)^2}
$$

$$
=\sqrt{4+4}=\sqrt{8}=2.828
$$

Q నుండి E వరకు:

$$
d(Q,E)=\sqrt{(4-7)^2+(3-7)^2}
$$

$$
=\sqrt{9+16}=\sqrt{25}=5
$$

### Step 2: Distance ఆధారంగా Sort చేయడం

| Point | Distance | Class |
|---|---:|---|
| B | 2.236 | Red |
| C | 2.236 | Red |
| D | 2.828 | Blue |
| A | 3.606 | Red |
| E | 5.000 | Blue |

### Step 3: K = 3 Neighbors ఎంచుకోవడం

దగ్గరగా ఉన్న మూడు Points:

- B → Red
- C → Red
- D → Blue

### Step 4: Majority Voting

| Class | Votes |
|---|---:|
| Red | 2 |
| Blue | 1 |

$$
\boxed{\text{Prediction = Red}}
$$

**చివరి సమాధానం:** కొత్త Data Point Q అనేది Red Class కు చెందుతుంది.

## 📏 7. Feature Scaling ఎందుకు అవసరం?

ఒక Dataset లో ఈ రెండు Features ఉన్నాయని అనుకుందాం:

| Feature | Values |
|---|---|
| Age | 18–60 |
| Salary | 20,000–100,000 |

Salary విలువలు Age కంటే చాలా పెద్దవిగా ఉన్నాయి.

Distance లెక్కించేటప్పుడు Salary ఎక్కువ ప్రభావం చూపుతుంది.

దీని వల్ల Age Feature ప్రభావం తగ్గిపోవచ్చు.

**Feature Scaling ద్వారా Numerical Features ను ఒకే విధమైన Scale లోకి తీసుకువస్తాము.**

### 7.1 Standardization

Formula:

$$
z=\frac{x-\mu}{\sigma}
$$

ఇక్కడ:

- x = అసలు విలువ.
- μ = Mean.
- σ = Standard Deviation.
- z = Standardized Value.

### 7.2 Min-Max Normalization

Formula:

$$
X_{scaled}=\frac{X-X_{min}}{X_{max}-X_{min}}
$$

సాధారణంగా విలువలను 0 నుండి 1 మధ్యకు మారుస్తుంది.

### 📊 StandardScaler vs MinMaxScaler

| StandardScaler | MinMaxScaler |
|---|---|
| Mean మరియు Standard Deviation ఉపయోగిస్తుంది | Minimum మరియు Maximum ఉపయోగిస్తుంది |
| Mean సుమారు 0 అవుతుంది | Minimum 0 అవుతుంది |
| Standard Deviation సుమారు 1 అవుతుంది | Maximum 1 అవుతుంది |
| 0–1 పరిధికి పరిమితం కాదు | సాధారణంగా 0–1 పరిధిలోకి మారుస్తుంది |

### ⚠️ ముఖ్యమైన నియమం

**Scaler ను Training Data పై మాత్రమే Fit చేయాలి.**

Data Leakage నివారించడానికి Scikit-learn Pipeline ఉపయోగించాలి.

## 🧠 8. KNN Classification vs KNN Regression

KNN రెండు రకాల సమస్యలను పరిష్కరించగలదు.

### 8.1 KNN Classification

Majority Voting ద్వారా Category ను Prediction చేస్తుంది.

ఉదాహరణ:

- Red
- Red
- Blue

Prediction = Red.

Formula:

$$
\hat{y}=\operatorname{mode}(y_1,y_2,\ldots,y_K)
$$

### 8.2 KNN Regression

దగ్గరగా ఉన్న Neighbors యొక్క Target Values సగటును తీసుకొని Numerical Value ను Prediction చేస్తుంది.

ఉదాహరణ:

| Neighbor | House Price |
|---|---:|
| 1 | 20 Lakhs |
| 2 | 25 Lakhs |
| 3 | 30 Lakhs |

$$
\hat{y}=\frac{20+25+30}{3}
$$

$$
\boxed{\hat{y}=25\text{ Lakhs}}
$$

Formula:

$$
\hat{y}=\frac{1}{K}\sum_{i=1}^{K}y_i
$$

ఇది Uniform Weights ఉపయోగించే KNN Regression విధానం.

### 📊 తేడాలు

| KNN Classification | KNN Regression |
|---|---|
| Categories ను Prediction చేస్తుంది | Numbers ను Prediction చేస్తుంది |
| Majority Voting ఉపయోగిస్తుంది | Average ఉపయోగిస్తుంది |
| ఉదాహరణ: Apple లేదా Orange | ఉదాహరణ: House Price |
| `KNeighborsClassifier` | `KNeighborsRegressor` |

## 💻 9. NumPy ఉపయోగించి KNN Implementation

Scikit-learn ఉపయోగించకుండా NumPy తో ఒక సాధారణ KNN Classifier ను నిర్మిద్దాం.

### 🧾 Python Code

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

### 📤 Expected Output

```text
Distances: [3.60555128 2.23606798 2.23606798 2.82842712 5.        ]

Nearest labels: ['Red' 'Red' 'Blue']

Prediction: Red
```

### 🔍 Code Explanation

| Code | వివరణ |
|---|---|
| `np.array()` | Training Data ను తయారు చేస్తుంది. |
| `new_point` | కొత్త Data Point ను నిల్వ చేస్తుంది. |
| `np.sqrt()` | Square Root లెక్కిస్తుంది. |
| `np.sum()` | Squared Differences మొత్తాన్ని లెక్కిస్తుంది. |
| `axis=1` | ప్రతి Row కు Distance లెక్కిస్తుంది. |
| `np.argsort()` | Distance ఆధారంగా Indices ను Sort చేస్తుంది. |
| `[:k]` | దగ్గరలో ఉన్న K Neighbors ను ఎంచుకుంటుంది. |
| `np.unique()` | ప్రత్యేక Classes మరియు వాటి Counts ను గుర్తిస్తుంది. |
| `np.argmax()` | ఎక్కువ Votes వచ్చిన Class ను ఎంచుకుంటుంది. |

**గమనిక:** ఈ ప్రారంభ స్థాయి Code లో Uniform Voting ఉపయోగించాము. Advanced Tie-breaking లేదా Distance Weighting ఇందులో లేదు.

## 💻 10. Scikit-learn ఉపయోగించి KNN – Iris Dataset

ఇప్పుడు ఒక Practical Machine Learning Model నిర్మిద్దాం.

### Step 1: Libraries Import చేయడం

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

### Step 2: Dataset Load చేయడం

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)
print("Target Classes:", iris.target_names)
```

**Expected Output:**

```text
Dataset Shape: (150, 4)
Target Classes: ['setosa' 'versicolor' 'virginica']
```

### Step 3: Dataset Split చేయడం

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

**Expected Output:**

```text
Training Data: (120, 4)
Testing Data: (30, 4)
```

### Step 4: KNN Pipeline తయారు చేయడం

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
```

**Pipeline ఎందుకు ఉపయోగిస్తాము?**

- StandardScaler Features ను Scale చేస్తుంది.
- KNeighborsClassifier Classification చేస్తుంది.
- Scaler Training Data పైనే Fit అవుతుంది.
- Test Data కు Training Scaler నే ఉపయోగిస్తాము.

### Step 5: Model Train చేయడం

```python
model.fit(X_train, y_train)
```

### Step 6: Predictions చేయడం

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
print("Actual:", y_test)
```

### Step 7: Model Evaluate చేయడం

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

**ముఖ్యమైన విషయం:** Dataset Split, K విలువ మరియు Model Settings ఆధారంగా Evaluation Metrics మారవచ్చు. నిజమైన ఫలితాల కోసం Code ను Run చేయాలి.

## ⚙️ 11. ముఖ్యమైన KNN Hyperparameters

Hyperparameters ద్వారా KNN Model ప్రవర్తనను నియంత్రించవచ్చు.

| Parameter | అర్థం |
|---|---|
| `n_neighbors` | Neighbors సంఖ్య (K). |
| `weights` | Neighbors ప్రభావం ఎలా ఉండాలి. |
| `metric` | Distance Metric. |
| `p` | Minkowski Distance Power. |
| `algorithm` | Neighbor Search Algorithm. |

### 11.1 Uniform Weights

```python
KNeighborsClassifier(
    n_neighbors=5,
    weights="uniform"
)
```

ఎంచుకున్న ప్రతి Neighbor కు సమానమైన Voting Weight ఉంటుంది.

### 11.2 Distance Weights

```python
KNeighborsClassifier(
    n_neighbors=5,
    weights="distance"
)
```

దగ్గరగా ఉన్న Neighbors కు ఎక్కువ ప్రాధాన్యత ఉంటుంది.

### 11.3 Distance Parameters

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

## 🎯 12. Best K Value ఎలా ఎంచుకోవాలి?

K విలువను ఇష్టానుసారం ఎంచుకోకూడదు.

వివిధ K Values ను ప్రయత్నించి Validation Performance ను పోల్చాలి.

### 📊 Manual K Tuning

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

### 📈 K Values ను Visualize చేయడం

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

### ముఖ్యమైన నియమాలు

- Training Data ను Model Training కోసం ఉపయోగించాలి.
- K Values పోల్చడానికి Cross-validation ఉపయోగించాలి.
- Test Dataset ను చివరి Evaluation వరకు పక్కన ఉంచాలి.
- Training Accuracy మాత్రమే చూసి Best K ను నిర్ణయించకూడదు.

## ⚡ 13. KNN ప్రయోజనాలు

1. సులభంగా అర్థం చేసుకోవచ్చు.
2. సులభంగా అమలు చేయవచ్చు.
3. క్లిష్టమైన Training Process అవసరం లేదు.
4. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
5. Nonlinear Decision Boundaries ను గుర్తించగలదు.
6. చిన్న Dataset లలో బాగా పనిచేయవచ్చు.

## ⚠️ 14. KNN పరిమితులు

1. పెద్ద Dataset లలో Prediction నెమ్మదిగా ఉండవచ్చు.
2. Training Data ను నిల్వ చేయాలి.
3. Feature Scaling పై ఆధారపడుతుంది.
4. Noise మరియు అవసరం లేని Features ప్రభావం చూపుతాయి.
5. ఎక్కువ Dimensions ఉన్నప్పుడు Performance తగ్గవచ్చు.
6. సరైన K విలువను ఎంచుకోవడం కష్టమవచ్చు.
7. Class Imbalance వల్ల Majority Voting ప్రభావితమవుతుంది.

### 🧠 Computational Complexity

ఇక్కడ:

- n = Training Samples సంఖ్య.
- d = Features సంఖ్య.

సాధారణ Brute-force Implementation కోసం:

| Operation | సుమారు Complexity |
|---|---|
| Training Data నిల్వ | O(nd) Memory |
| ఒక Query కు Distances లెక్కించడం | O(nd) |
| అన్ని Distances Sort చేయడం | O(n log n) |
| దగ్గరి Neighbors ఎంచుకోవడం | ఉపయోగించే Selection Method పై ఆధారపడుతుంది |

KNN లో సాధారణంగా Training సమయంలో ఎక్కువ Computation ఉండదు. కానీ Prediction సమయంలో Training Examples తో Distances లెక్కించాల్సి ఉంటుంది.

Scikit-learn లో KD-tree మరియు Ball-tree వంటి ఇతర Neighbor Search పద్ధతులు కూడా ఉన్నాయి.

## ⚠️ 15. KNN లో సాధారణ తప్పులు

| తప్పు | సరైన విధానం |
|---|---|
| Features ను Scale చేయకపోవడం | StandardScaler లేదా MinMaxScaler ఉపయోగించాలి. |
| K ను ఇష్టానుసారం ఎంచుకోవడం | Cross-validation ఉపయోగించాలి. |
| K ఎంచుకోవడానికి Test Data ఉపయోగించడం | Training Data మరియు Validation ఉపయోగించాలి. |
| అవసరం లేని Features ఉంచడం | ఉపయోగకరమైన Features మాత్రమే ఎంచుకోవాలి. |
| K = 1 ను పరీక్షించకుండా ఉపయోగించడం | వివిధ K Values పోల్చాలి. |
| Class Imbalance పట్టించుకోకపోవడం | సరైన Metrics మరియు Distance Weighting పరిశీలించాలి. |
| Dataset Split కు ముందు Scaling చేయడం | ముందుగా Split చేసి Pipeline లో Scaling చేయాలి. |
| Categorical Data కు తగని Distance ఉపయోగించడం | సరైన Encoding మరియు Distance Metric ఎంచుకోవాలి. |

### 🚨 Curse of Dimensionality

Features సంఖ్య పెరిగే కొద్దీ High-dimensional Space లో Data Points మరింత విస్తరించి పలుచబడతాయి.

దీని వల్ల Nearest Neighbors మధ్య Distance లెక్కలు తక్కువ సమాచారాన్ని ఇవ్వవచ్చు.

**సాధ్యమైన పరిష్కారాలు:**

- Feature Selection.
- Dimensionality Reduction.
- సరైన Preprocessing.
- అవసరం లేని Features తొలగించడం.

## 🎤 16. Interview Questions and Answers

**Q1. KNN అంటే ఏమిటి?**

KNN అనేది కొత్త Data Point కు దగ్గరగా ఉన్న K Training Examples ఆధారంగా Prediction చేసే Supervised Machine Learning Algorithm.

**Q2. KNN Supervised లేదా Unsupervised?**

KNN ఒక Supervised Learning Algorithm.

**Q3. K అంటే ఏమిటి?**

Prediction సమయంలో పరిశీలించే Neighbors సంఖ్య.

**Q4. KNN లో Feature Scaling ఎందుకు అవసరం?**

KNN Distance Calculations ఉపయోగిస్తుంది. పెద్ద Numerical Range ఉన్న Features Distance పై ఎక్కువ ప్రభావం చూపుతాయి.

**Q5. Euclidean Distance అంటే ఏమిటి?**

రెండు Points మధ్య ఉన్న సరళరేఖ దూరం.

**Q6. K చాలా తక్కువగా ఉంటే ఏమవుతుంది?**

Model Noise కు ఎక్కువగా స్పందించి Overfitting రావచ్చు.

**Q7. K చాలా ఎక్కువగా ఉంటే ఏమవుతుంది?**

Model చాలా సాధారణీకరించబడి Underfitting రావచ్చు.

**Q8. KNN Regression చేయగలదా?**

అవును. దగ్గరగా ఉన్న Neighbors యొక్క Target Values సగటుతో Numerical Value ను Prediction చేస్తుంది.

**Q9. KNN Parametric Algorithm నా?**

కాదు. ఇది Non-parametric Algorithm.

**Q10. KNN ను Lazy Learner అని ఎందుకు అంటారు?**

Training సమయంలో సంప్రదాయ Model ను నిర్మించదు. Data ను నిల్వచేసి Prediction సమయంలో ఎక్కువ లెక్కలు చేస్తుంది.

**Q11. Curse of Dimensionality అంటే ఏమిటి?**

Features సంఖ్య ఎక్కువగా ఉన్నప్పుడు Distance ఆధారంగా పోల్చడం తక్కువ ఉపయోగకరంగా మారే సమస్య.

**Q12. Uniform మరియు Distance Weights మధ్య తేడా ఏమిటి?**

Uniform Weights లో అన్ని Neighbors కు సమాన ప్రాధాన్యత ఉంటుంది. Distance Weights లో దగ్గరగా ఉన్న Neighbors కు ఎక్కువ ప్రాధాన్యత ఉంటుంది.

## ✍️ 17. Practice Questions

### 🟢 Beginner Level

1. KNN ను నిర్వచించండి.
2. K అంటే ఏమిటి?
3. KNN Supervised లేదా Unsupervised?
4. Euclidean Distance అంటే ఏమిటి?
5. Feature Scaling ఎందుకు అవసరం?

### 🟡 Intermediate Level

6. A(2, 3), B(5, 7) మధ్య Euclidean Distance లెక్కించండి.
7. Majority Voting ఎలా పనిచేస్తుందో వివరించండి.
8. KNN Classification మరియు Regression మధ్య తేడా వివరించండి.
9. K పెరిగితే ఏమవుతుంది?
10. Manhattan మరియు Euclidean Distance మధ్య తేడా వివరించండి.

### 🔴 Advanced Level

11. Curse of Dimensionality వివరించండి.
12. Cross-validation ద్వారా K ను ఎలా ఎంచుకోవచ్చు?
13. Uniform మరియు Distance Weighting వివరించండి.
14. Preprocessing ను Pipeline లో ఎందుకు ఉంచాలి?
15. KNN Prediction Time Complexity వివరించండి.

## 🚀 18. Mini Project: Iris Flower Classification Using KNN

### 🎯 Project Goal

Iris Flower Measurements ఉపయోగించి పువ్వు జాతిని Prediction చేసే Machine Learning Model నిర్మించడం.

### 📋 Dataset వివరాలు

Iris Dataset లో:

- 150 Observations.
- 4 Numerical Features.
- 3 Flower Classes ఉంటాయి.

Features:

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

Target Classes:

- Setosa
- Versicolor
- Virginica

### 💻 Complete Project Code

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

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

# Build KNN pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform"
    ))
])

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

# Confusion matrix visualization
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=iris.target_names
)

plt.title("KNN - Iris Classification")
plt.show()

# Predict a new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("Predicted Flower:", iris.target_names[prediction[0]])
```

### 📤 Expected Result

ఈ Program ద్వారా:

- Model Accuracy.
- Classification Report.
- Confusion Matrix.
- కొత్త పువ్వు కోసం Predicted Species లభిస్తాయి.

Model Settings లేదా Dataset Split మార్చినప్పుడు Metrics మారవచ్చు.

### 🧪 Project Tasks

1. K = 1, 3, 5, 7, 9 ప్రయత్నించండి.
2. Euclidean మరియు Manhattan Distances పోల్చండి.
3. Uniform మరియు Distance Weights పోల్చండి.
4. వివిధ K Values కు Cross-validation Accuracy Graph రూపొందించండి.
5. KNN మరియు Logistic Regression పోల్చండి.

## 📝 19. Quick Revision

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| KNN | దగ్గరి Neighbors ఆధారంగా Prediction |
| Learning Type | Supervised |
| Algorithm Type | Non-parametric |
| Learning Style | Lazy Learning |
| K | Neighbors సంఖ్య |
| Classification | Majority Voting |
| Regression | Target Values Average |
| Euclidean | సరళరేఖ దూరం |
| Manhattan | Absolute Differences |
| Minkowski | Generalized Distance |
| Feature Scaling | Distance Calculations కు ముఖ్యం |
| Small K | Overfitting రావచ్చు |
| Large K | Underfitting రావచ్చు |
| Best K | Cross-validation ద్వారా ఎంచుకోవాలి |
| Pipeline | Data Leakage నివారిస్తుంది |

## 🧠 20. Memory Tricks

| ప్రశ్న | సులభంగా గుర్తుంచుకునే విధానం |
|---|---|
| KNN అంటే ఏమిటి? | దగ్గరలో ఉన్న స్నేహితులను చూడటం |
| K అంటే ఏమిటి? | స్నేహితుల సంఖ్య |
| Classification? | ఎక్కువ Votes వచ్చినదే విజేత |
| Regression? | Average తీసుకోవాలి |
| Euclidean? | సరళరేఖ దూరం |
| Manhattan? | నగరంలోని వీధుల దూరం |
| Small K? | ఎక్కువ Sensitivity |
| Large K? | ఎక్కువ Generalization |
| Scaling? | Features విలువలను సమాన స్థాయికి తీసుకురావడం |
| Lazy Learner? | Data నిల్వచేసి, తర్వాత లెక్కించడం |

### ⭐ ముఖ్యమైన Formula Revision

**Euclidean Distance**

$$
d=\sqrt{\sum (x_i-y_i)^2}
$$

**Manhattan Distance**

$$
d=\sum |x_i-y_i|
$$

**KNN Classification**

$$
\hat{y}=\operatorname{mode}(y_1,\ldots,y_K)
$$

**KNN Regression**

$$
\hat{y}=\frac{1}{K}\sum_{i=1}^{K}y_i
$$

## 🔗 21. Official Learning Resources

1. [Scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
2. [KNeighborsClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
3. [KNeighborsRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
4. [StandardScaler Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

## ✅ 22. Self-Assessment

తదుపరి అధ్యాయానికి వెళ్లే ముందు ఈ అంశాలను తనిఖీ చేసుకోండి:

- [ ] KNN అంటే ఏమిటో వివరించగలను.
- [ ] Euclidean మరియు Manhattan Distances లెక్కించగలను.
- [ ] K విలువ Model Performance పై చూపే ప్రభావం తెలుసు.
- [ ] Feature Scaling ఎందుకు అవసరమో తెలుసు.
- [ ] NumPy ఉపయోగించి KNN అమలు చేయగలను.
- [ ] Scikit-learn ఉపయోగించి KNN Model నిర్మించగలను.
- [ ] Cross-validation ద్వారా K ఎంచుకోగలను.

### 🎯 చివరి సారాంశం

**KNN అనేది కొత్త Data Point కు దగ్గరగా ఉన్న K Neighbors ఆధారంగా Prediction చేసే Algorithm. Classification లో Majority Voting ఉపయోగిస్తుంది. Regression లో Average ఉపయోగిస్తుంది. Distance Calculation మరియు Feature Scaling ఈ Algorithm లో చాలా ముఖ్యమైనవి.**

---

**అధ్యాయం 12 – K-Nearest Neighbors (KNN) పూర్తయింది.**

