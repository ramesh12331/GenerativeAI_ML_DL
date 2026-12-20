# 📗 అధ్యాయం 12: K-Nearest Neighbors (KNN)

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు ఈ విషయాలను అర్థం చేసుకోగలగాలి:

- KNN అంటే ఏమిటి?
- KNN అల్గారిథమ్ ఎలా పనిచేస్తుంది?
- K విలువ అంటే ఏమిటి?
- Distance Metrics అంటే ఏమిటి?
- Feature Scaling ఎందుకు అవసరం?
- KNN Classification మరియు Regression మధ్య తేడా.
- NumPy ఉపయోగించి KNN అమలు చేయడం.
- Scikit-learn ఉపయోగించి KNN మోడల్ తయారు చేయడం.
- సరైన K విలువను ఎలా ఎంచుకోవాలి?

---

## 🧠 2. K-Nearest Neighbors (KNN) అంటే ఏమిటి?

**K-Nearest Neighbors (KNN)** అనేది ఒక Supervised Machine Learning అల్గారిథమ్.

ఇది కొత్త Data Point కు Prediction ఇవ్వడానికి Training Dataset లో ఉన్న దానికి దగ్గరగా ఉన్న K Data Points ను పరిశీలిస్తుంది.

సులభంగా చెప్పాలంటే:

**కొత్త Data Point కు దగ్గరగా ఉన్న ఉదాహరణలను చూసి, వాటి ఆధారంగా Prediction ఇవ్వడమే KNN.**

### 🍎 చిన్న ఉదాహరణ

మన దగ్గర Apples మరియు Oranges అనే రెండు రకాల పండ్లు ఉన్నాయని అనుకుందాం.

ఒక కొత్త పండు ఉంది.

దాని వివరాలు:

- Weight = 150 grams.
- Color Score = 7.

ఈ కొత్త పండు Apple లేదా Orange అని తెలుసుకోవాలి.

KNN ఏమి చేస్తుంది?

1. ఇప్పటికే ఉన్న పండ్ల వివరాలను పరిశీలిస్తుంది.
2. కొత్త పండుకు దగ్గరగా ఉన్న పండ్లను గుర్తిస్తుంది.
3. దగ్గరగా ఉన్న పండ్లలో ఏ రకం ఎక్కువగా ఉందో చూస్తుంది.
4. అదే రకాన్ని Prediction గా ఇస్తుంది.

### 📖 ముఖ్యమైన నిర్వచనాలు

| పదం | అర్థం |
|---|---|
| Supervised Learning | Label ఉన్న Data ద్వారా నేర్చుకోవడం. |
| K | పరిశీలించే దగ్గరి Data Points సంఖ్య. |
| Neighbors | కొత్త Data Point కు దగ్గరగా ఉన్న Points. |
| Distance | రెండు Data Points మధ్య దూరం. |
| Classification | ఒక Category ను అంచనా వేయడం. |
| Regression | ఒక Numerical Value ను అంచనా వేయడం. |
| Non-parametric | ముందుగానే ఒక నిర్దిష్ట గణిత రూపాన్ని ఊహించుకోని విధానం. |
| Instance-based | Training Examples ను ఉపయోగించి Prediction ఇవ్వడం. |

### ⭐ ముఖ్యమైన విషయం

KNN అనేది:

- Supervised Algorithm.
- Non-parametric Algorithm.
- Instance-based Algorithm.
- Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.

---

## ⚙️ 3. KNN ఎలా పనిచేస్తుంది?

KNN ఈ క్రింది దశలను అనుసరిస్తుంది.

1. Training Dataset ను తీసుకుంటుంది.
2. K విలువను ఎంచుకుంటుంది.
3. కొత్త Data Point ను తీసుకుంటుంది.
4. కొత్త Point మరియు Training Points మధ్య Distance లెక్కిస్తుంది.
5. Distance ఆధారంగా Points ను క్రమబద్ధీకరిస్తుంది.
6. దగ్గరగా ఉన్న K Neighbors ను ఎంచుకుంటుంది.
7. Voting లేదా Averaging ద్వారా Prediction ఇస్తుంది.

### 🔄 KNN Workflow

```text
       Training Dataset
                |
                v
           K Value
                |
                v
        New Data Point
                |
                v
       Distance Calculation
                |
                v
       Distance Sorting
                |
                v
       K Nearest Neighbors
                |
                v
       Voting / Averaging
                |
                v
           Prediction
```

### 🧠 సులభమైన ఉదాహరణ

ఒక కొత్త Data Point కు దగ్గరగా ఉన్న ఐదు Points వివరాలు:

| Neighbor | Class |
|---|---|
| Neighbor 1 | Apple |
| Neighbor 2 | Orange |
| Neighbor 3 | Apple |
| Neighbor 4 | Apple |
| Neighbor 5 | Orange |

ఇక్కడ K = 5.

- Apple = 3 Votes.
- Orange = 2 Votes.

అందువల్ల:

**Prediction = Apple**

Classification లో ఎక్కువ Votes వచ్చిన Class ను ఎంచుకుంటుంది.

---

## 🔢 4. K అంటే ఏమిటి?

**K అనేది Prediction కోసం పరిశీలించే దగ్గరి Neighbors సంఖ్య.**

ఉదాహరణలు:

- K = 1 → దగ్గరగా ఉన్న ఒక Point ను మాత్రమే పరిశీలిస్తుంది.
- K = 3 → దగ్గరగా ఉన్న మూడు Points ను పరిశీలిస్తుంది.
- K = 5 → దగ్గరగా ఉన్న ఐదు Points ను పరిశీలిస్తుంది.
- K = 7 → దగ్గరగా ఉన్న ఏడు Points ను పరిశీలిస్తుంది.

### 📊 K విలువ మారితే ఏమవుతుంది?

| K విలువ | ప్రవర్తన | సమస్య |
|---|---|---|
| K = 1 | దగ్గరలోని ఒక Point ఆధారంగా Prediction | Noise కు ఎక్కువగా ప్రభావితమవుతుంది |
| చిన్న K | స్థానిక Patterns ను ఎక్కువగా అనుసరిస్తుంది | Overfitting వచ్చే అవకాశం |
| మధ్యస్థ K | ఎక్కువ Neighbors ను పరిశీలిస్తుంది | ఉపయోగకరమైన ప్రారంభ ఎంపిక కావచ్చు |
| పెద్ద K | ఎక్కువ Points ను పరిశీలిస్తుంది | Underfitting వచ్చే అవకాశం |
| చాలా పెద్ద K | Dataset లోని ఎక్కువ భాగం ప్రభావం చూపుతుంది | స్థానిక Patterns ను పట్టించుకోకపోవచ్చు |

### 🎯 Bias మరియు Variance

- చిన్న K → సాధారణంగా Low Bias, High Variance.
- పెద్ద K → సాధారణంగా High Bias, Low Variance.

**ముఖ్యమైన విషయం:** అన్ని సందర్భాల్లో ఉత్తమమైన K ఒకటే ఉండదు. Validation లేదా Cross Validation ద్వారా సరైన K ను ఎంచుకోవాలి.

### 💡 గుర్తుంచుకునే చిట్కా

- Small K = చిన్న పరిధి.
- Large K = పెద్ద పరిధి.
- చాలా చిన్న K = Noise ప్రభావం ఎక్కువ.
- చాలా పెద్ద K = Prediction ఎక్కువగా Generalize అవుతుంది.

### ⚠️ Odd K ఎప్పుడూ మంచిదేనా?

అవసరం లేదు.

Binary Classification లో Odd K ఉపయోగించడం వల్ల Voting Tie వచ్చే అవకాశం తగ్గుతుంది. కానీ Multiple Classes ఉన్నప్పుడు Tie రావడం సాధ్యమే.

---

## 📐 5. KNN లో Distance Metrics

రెండు Data Points మధ్య ఎంత దూరం ఉందో తెలుసుకోవడానికి Distance Metrics ఉపయోగిస్తాం.

### 5.1 Euclidean Distance

**రెండు Points మధ్య ఉన్న సరళరేఖ దూరాన్ని Euclidean Distance అంటారు.**

Formula:

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

రెండు Dimensions కోసం:

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

ఉదాహరణ:

Point A = (2, 3)

Point B = (5, 7)

\[
d=\sqrt{(5-2)^2+(7-3)^2}
\]

\[
d=\sqrt{3^2+4^2}
\]

\[
d=\sqrt{9+16}
\]

\[
\boxed{d=5}
\]

### 5.2 Manhattan Distance

**ప్రతి Coordinate మధ్య ఉన్న Absolute Difference లను కలిపితే Manhattan Distance వస్తుంది.**

Formula:

\[
d(x,y)=\sum_{i=1}^{n}|x_i-y_i|
\]

ఉదాహరణ:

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

Minkowski అనేది Generalized Distance Formula.

\[
d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
\]

ఇక్కడ:

- p = 1 అయితే Manhattan Distance.
- p = 2 అయితే Euclidean Distance.

### 5.4 Hamming Distance

రెండు Binary లేదా Categorical Vectors లో ఎన్ని స్థానాల్లో విలువలు భిన్నంగా ఉన్నాయో లెక్కించేదే Hamming Distance.

ఉదాహరణ:

```text
A = 1 0 1 1
B = 1 1 0 1
```

భిన్నంగా ఉన్న స్థానాలు = 2.

Hamming Distance = 2.

### 📊 Distance Metrics పోలిక

| Metric | అర్థం | ఉపయోగం |
|---|---|---|
| Euclidean | సరళరేఖ దూరం | Numerical Data |
| Manhattan | Absolute Differences మొత్తం | Numerical Data |
| Minkowski | సాధారణీకరించిన Distance | వివిధ Distance లెక్కలు |
| Hamming | భిన్నమైన స్థానాల సంఖ్య | Binary లేదా Categorical Vectors |

---

## 🔢 6. KNN Manual Calculation

ఇప్పుడు ఒక పూర్తి ఉదాహరణను పరిష్కరిద్దాం.

### ఇచ్చిన Dataset

| Point | X | Y | Class |
|---|---:|---:|---|
| A | 1 | 1 | Red |
| B | 2 | 2 | Red |
| C | 3 | 1 | Red |
| D | 6 | 5 | Blue |
| E | 7 | 7 | Blue |

కొత్త Data Point:

\[
Q=(4,3)
\]

ఎంచుకున్న K విలువ:

\[
K=3
\]

### Step 1: Euclidean Distance లెక్కించాలి

Formula:

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

Q మరియు A మధ్య దూరం:

\[
d(Q,A)=\sqrt{(4-1)^2+(3-1)^2}
\]

\[
=\sqrt{9+4}=\sqrt{13}=3.606
\]

Q మరియు B మధ్య దూరం:

\[
d(Q,B)=\sqrt{(4-2)^2+(3-2)^2}
\]

\[
=\sqrt{4+1}=\sqrt{5}=2.236
\]

Q మరియు C మధ్య దూరం:

\[
d(Q,C)=\sqrt{(4-3)^2+(3-1)^2}
\]

\[
=\sqrt{1+4}=\sqrt{5}=2.236
\]

Q మరియు D మధ్య దూరం:

\[
d(Q,D)=\sqrt{(4-6)^2+(3-5)^2}
\]

\[
=\sqrt{4+4}=\sqrt{8}=2.828
\]

Q మరియు E మధ్య దూరం:

\[
d(Q,E)=\sqrt{(4-7)^2+(3-7)^2}
\]

\[
=\sqrt{9+16}=\sqrt{25}=5
\]

### Step 2: Distances ను క్రమబద్ధీకరించాలి

| Point | Distance | Class |
|---|---:|---|
| B | 2.236 | Red |
| C | 2.236 | Red |
| D | 2.828 | Blue |
| A | 3.606 | Red |
| E | 5.000 | Blue |

### Step 3: K = 3 Neighbors ఎంచుకోవాలి

దగ్గరగా ఉన్న మూడు Points:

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

**చివరి సమాధానం:** కొత్త Data Point Q అనేది Red Class కు చెందుతుంది.

---

## 📏 7. KNN లో Feature Scaling ఎందుకు అవసరం?

ఒక Dataset లో ఈ రెండు Features ఉన్నాయని అనుకుందాం.

| Feature | Values |
|---|---|
| Age | 18–60 |
| Salary | 20,000–100,000 |

ఇక్కడ Salary విలువలు Age విలువల కంటే చాలా పెద్దవిగా ఉన్నాయి.

Distance Calculation సమయంలో Salary ఎక్కువ ప్రభావం చూపవచ్చు.

దీని వల్ల Age Feature ప్రభావం తగ్గిపోవచ్చు.

**Feature Scaling అనేది Numerical Features ను పోల్చదగిన Scale లోకి మార్చే ప్రక్రియ.**

### 7.1 Standardization

Formula:

\[
z=\frac{x-\mu}{\sigma}
\]

ఇక్కడ:

- x = అసలు విలువ.
- μ = Mean.
- σ = Standard Deviation.
- z = Standardized Value.

### 7.2 Min-Max Normalization

Formula:

\[
X_{scaled}=\frac{X-X_{min}}{X_{max}-X_{min}}
\]

సాధారణంగా ఈ పద్ధతి విలువలను 0 నుంచి 1 మధ్యకు మారుస్తుంది.

### 📊 StandardScaler మరియు MinMaxScaler

| StandardScaler | MinMaxScaler |
|---|---|
| Mean మరియు Standard Deviation ఉపయోగిస్తుంది | Minimum మరియు Maximum ఉపయోగిస్తుంది |
| Mean సుమారుగా 0 అవుతుంది | Minimum 0 అవుతుంది |
| Standard Deviation సుమారుగా 1 అవుతుంది | Maximum 1 అవుతుంది |
| విలువలు తప్పనిసరిగా 0–1 మధ్య ఉండవు | సాధారణంగా 0–1 మధ్యకు మారుస్తుంది |

### ⚠️ ముఖ్యమైన నియమం

Scaler ను Training Data పైన మాత్రమే Fit చేయాలి.

Data Leakage నివారించడానికి Scikit-learn Pipeline ఉపయోగించాలి.

---

## 🧠 8. KNN Classification మరియు KNN Regression

KNN రెండు రకాల సమస్యలను పరిష్కరించగలదు.

### 8.1 KNN Classification

Majority Voting ఉపయోగించి Category ను Prediction చేస్తుంది.

ఉదాహరణ:

- Red
- Red
- Blue

Prediction = Red.

Formula:

\[
\hat{y}=\operatorname{mode}(y_1,y_2,\ldots,y_K)
\]

### 8.2 KNN Regression

దగ్గరగా ఉన్న Neighbors యొక్క Target Values ను Average చేసి Numerical Prediction ఇస్తుంది.

ఉదాహరణ:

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

ఇది Uniform Weights ఉపయోగించే KNN Regression విధానం.

### 📊 తేడా

| KNN Classification | KNN Regression |
|---|---|
| Categories ను అంచనా వేస్తుంది | Numerical Values ను అంచనా వేస్తుంది |
| Majority Voting | Averaging |
| Apple లేదా Orange | House Price |
| `KNeighborsClassifier` | `KNeighborsRegressor` |

---

## 💻 9. NumPy ఉపయోగించి KNN ను మొదటి నుంచి తయారు చేయడం

ఇప్పుడు Scikit-learn ఉపయోగించకుండా NumPy తో ఒక చిన్న KNN Classifier తయారు చేద్దాం.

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

### 🔍 Code వివరణ

| Code | వివరణ |
|---|---|
| `np.array()` | Training Data ను Array గా తయారు చేస్తుంది. |
| `new_point` | కొత్త Data Point ను నిల్వ చేస్తుంది. |
| `np.sqrt()` | Square Root లెక్కిస్తుంది. |
| `np.sum()` | Squared Differences ను కలుపుతుంది. |
| `axis=1` | ప్రతి Row కు విడిగా లెక్కిస్తుంది. |
| `np.argsort()` | Distance ఆధారంగా Indices ను క్రమబద్ధీకరిస్తుంది. |
| `[:k]` | దగ్గరగా ఉన్న K Neighbors ను ఎంచుకుంటుంది. |
| `np.unique()` | ప్రత్యేక Classes మరియు వాటి Counts ను కనుగొంటుంది. |
| `np.argmax()` | ఎక్కువ Votes వచ్చిన Class ను ఎంచుకుంటుంది. |

**గమనిక:** ఇది ప్రారంభ స్థాయి కోసం తయారు చేసిన ఉదాహరణ. ఇందులో అన్ని Tie పరిస్థితులకు ప్రత్యేక పరిష్కారం లేదా Distance Weighting లేదు.

---

## 💻 10. Scikit-learn ఉపయోగించి KNN – Iris Dataset

ఇప్పుడు ఒక Practical Machine Learning Model తయారు చేద్దాం.

### Step 1: Libraries Import చేయాలి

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

### Step 2: Dataset Load చేయాలి

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)
print("Target Classes:", iris.target_names)
```

Expected Output:

```text
Dataset Shape: (150, 4)
Target Classes: ['setosa' 'versicolor' 'virginica']
```

### Step 3: Dataset Split చేయాలి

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

Expected Output:

```text
Training Data: (120, 4)
Testing Data: (30, 4)
```

### Step 4: KNN Pipeline తయారు చేయాలి

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
```

**Pipeline ఎందుకు ఉపయోగిస్తున్నాం?**

- StandardScaler Features ను Scale చేస్తుంది.
- KNeighborsClassifier Classification చేస్తుంది.
- Scaler Training Data పైన మాత్రమే Fit అవుతుంది.
- Test Data ను Training Scaler తో Transform చేస్తుంది.

### Step 5: Model Train చేయాలి

```python
model.fit(X_train, y_train)
```

### Step 6: Predictions చేయాలి

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
print("Actual:", y_test)
```

### Step 7: Model Evaluate చేయాలి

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

**ముఖ్యమైన విషయం:** ఖచ్చితమైన Metric Values అనేవి Dataset Split, K Value మరియు Model Settings పై ఆధారపడి ఉంటాయి. మీ Code Run చేసినప్పుడు వచ్చే ఫలితాలే మీ Actual Results.

---

## ⚙️ 11. KNN లో ముఖ్యమైన Hyperparameters

Hyperparameters అనేవి KNN Model ఎలా పనిచేయాలో నియంత్రించే Settings.

| Parameter | అర్థం |
|---|---|
| `n_neighbors` | ఎన్ని Neighbors తీసుకోవాలి (K). |
| `weights` | Neighbors కు ఎంత ప్రాధాన్యత ఇవ్వాలి. |
| `metric` | ఏ Distance Metric ఉపయోగించాలి. |
| `p` | Minkowski Distance లో Power. |
| `algorithm` | Neighbors ను వెతికే విధానం. |

### 11.1 Uniform Weights

```python
KNeighborsClassifier(
    n_neighbors=5,
    weights="uniform"
)
```

ఇందులో ఎంచుకున్న అన్ని Neighbors కు సమానమైన ప్రాధాన్యత ఉంటుంది.

### Distance Weights

```python
KNeighborsClassifier(
    n_neighbors=5,
    weights="distance"
)
```

ఇందులో దగ్గరగా ఉన్న Neighbors కు ఎక్కువ ప్రాధాన్యత ఉంటుంది.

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

## 🎯 12. సరైన K విలువను ఎలా ఎంచుకోవాలి?

K విలువను ఊహించి ఎంచుకోకూడదు.

వివిధ K Values ను పరీక్షించి Validation Performance ను పోల్చాలి.

### Manual K Tuning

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

### 📊 K Values ను Visualize చేయడం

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

- Model Training కోసం Training Data ఉపయోగించాలి.
- K Values పోల్చడానికి Cross Validation ఉపయోగించాలి.
- చివరి Evaluation వరకు Test Dataset ను పక్కన ఉంచాలి.
- Training Accuracy ఒక్కటే చూసి K ను ఎంచుకోకూడదు.

---

## ⚡ 13. KNN ప్రయోజనాలు

1. అర్థం చేసుకోవడం సులభం.
2. అమలు చేయడం సులభం.
3. క్లిష్టమైన Training ప్రక్రియ అవసరం లేదు.
4. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
5. Nonlinear Decision Boundaries ను గుర్తించగలదు.
6. చిన్న Datasets పై బాగా పనిచేయగలదు.

## ⚠️ 14. KNN నష్టాలు

1. పెద్ద Datasets లో Prediction నెమ్మదిగా ఉండవచ్చు.
2. Training Data ను నిల్వ చేయాలి.
3. Feature Scaling పై ఆధారపడి ఉంటుంది.
4. Noise మరియు అవసరం లేని Features ప్రభావం చూపవచ్చు.
5. ఎక్కువ Dimensions ఉన్నప్పుడు పనితీరు తగ్గవచ్చు.
6. సరైన K ఎంచుకోవడం కష్టంగా ఉండవచ్చు.
7. Class Imbalance వల్ల Majority Voting ప్రభావితమవుతుంది.

### 🧠 Computational Complexity

ఇక్కడ:

- n = Training Samples సంఖ్య.
- d = Features సంఖ్య.

సాధారణ Brute-force విధానంలో:

| Operation | సుమారు Complexity |
|---|---|
| Training Data నిల్వ | O(nd) Memory |
| ఒక కొత్త Point కు Distance లెక్కింపు | O(nd) |
| అన్ని Distances ను Sort చేయడం | O(n log n) |
| Neighbors ఎంచుకోవడం | ఉపయోగించే Selection విధానంపై ఆధారపడి ఉంటుంది |

KNN లో సాధారణ Training Computation తక్కువగా ఉంటుంది. కానీ Prediction సమయంలో ప్రతి కొత్త Point కు Training Examples తో Distance లెక్కించాల్సి రావచ్చు.

Scikit-learn లో KD-tree మరియు Ball-tree వంటి ఇతర Search Methods కూడా ఉన్నాయి.

---

## ⚠️ 15. KNN లో సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన విధానం |
|---|---|
| Features ను Scale చేయకపోవడం | StandardScaler లేదా MinMaxScaler ఉపయోగించాలి. |
| K ను ఊహించి ఎంచుకోవడం | Cross Validation ఉపయోగించాలి. |
| K ఎంచుకోవడానికి Test Data ఉపయోగించడం | Training Data లోనే Validation చేయాలి. |
| అవసరం లేని Features ను పట్టించుకోకపోవడం | ఉపయోగకరమైన Features ఎంచుకోవాలి. |
| K = 1 ను పరీక్షించకుండా ఉపయోగించడం | వివిధ K Values ను పోల్చాలి. |
| Class Imbalance ను పట్టించుకోకపోవడం | తగిన Metrics మరియు Distance Weights పరిశీలించాలి. |
| Train-Test Split కు ముందు Scaling చేయడం | ముందుగా Split చేసి Pipeline ఉపయోగించాలి. |
| Categorical Data కు అనుకూలం కాని Distance ఉపయోగించడం | సరైన Encoding మరియు Distance Metric ఎంచుకోవాలి. |

### 🚨 Curse of Dimensionality

Features సంఖ్య పెరిగే కొద్దీ High-dimensional Space లో Data Points చాలా విస్తరించి ఉంటాయి.

దీని వల్ల రెండు Points మధ్య Distance ఆధారంగా వాటి దగ్గరితనాన్ని గుర్తించడం తక్కువ ఉపయోగకరంగా మారవచ్చు.

**పరిష్కారాలు:**

- Feature Selection.
- Dimensionality Reduction.
- అవసరమైన Features మాత్రమే ఉపయోగించడం.
- సరైన Data Preprocessing.

---

## 🎤 16. Interview Questions and Answers

**Q1. KNN అంటే ఏమిటి?**

KNN అనేది కొత్త Data Point కు దగ్గరగా ఉన్న K Training Examples ఆధారంగా Prediction ఇచ్చే Supervised Machine Learning Algorithm.

**Q2. KNN Supervised లేదా Unsupervised?**

KNN అనేది Supervised Learning Algorithm.

**Q3. K అంటే ఏమిటి?**

Prediction సమయంలో పరిశీలించే దగ్గరి Neighbors సంఖ్య.

**Q4. KNN లో Feature Scaling ఎందుకు అవసరం?**

KNN Distance ఆధారంగా పనిచేస్తుంది. పెద్ద Numerical Range ఉన్న Features Distance పై ఎక్కువ ప్రభావం చూపవచ్చు.

**Q5. Euclidean Distance అంటే ఏమిటి?**

రెండు Points మధ్య ఉన్న సరళరేఖ దూరం.

**Q6. K చాలా చిన్నగా ఉంటే ఏమవుతుంది?**

Noise కు ఎక్కువగా ప్రభావితమై Overfitting వచ్చే అవకాశం ఉంటుంది.

**Q7. K చాలా పెద్దగా ఉంటే ఏమవుతుంది?**

Model ఎక్కువగా Generalize అయి Underfitting వచ్చే అవకాశం ఉంటుంది.

**Q8. KNN Regression చేయగలదా?**

అవును. దగ్గరగా ఉన్న Points Target Values ను Average చేసి Numerical Prediction ఇస్తుంది.

**Q9. KNN Parametric Algorithm నా?**

కాదు. KNN ఒక Non-parametric Algorithm.

**Q10. KNN ను Lazy Learner అని ఎందుకు అంటారు?**

Training సమయంలో సంప్రదాయ Model ను పూర్తిగా Fit చేయకుండా Examples ను నిల్వ చేసి, Prediction సమయంలో ఎక్కువ Computation చేస్తుంది.

**Q11. Curse of Dimensionality అంటే ఏమిటి?**

Features సంఖ్య ఎక్కువైనప్పుడు Distance ఆధారంగా దగ్గరితనాన్ని గుర్తించడం కష్టమయ్యే సమస్యలను సూచిస్తుంది.

**Q12. Uniform మరియు Distance Weights మధ్య తేడా ఏమిటి?**

Uniform లో అన్ని Neighbors కు సమాన ప్రాధాన్యత ఉంటుంది. Distance Weights లో దగ్గరగా ఉన్న Neighbors కు ఎక్కువ ప్రాధాన్యత ఉంటుంది.

---

## ✍️ 17. Practice Questions

### Beginner Level

1. KNN అంటే ఏమిటి?
2. K విలువ అంటే ఏమిటి?
3. KNN Supervised లేదా Unsupervised?
4. Euclidean Distance అంటే ఏమిటి?
5. Feature Scaling ఎందుకు అవసరం?

### Intermediate Level

6. A(2, 3) మరియు B(5, 7) మధ్య Euclidean Distance లెక్కించండి.
7. Majority Voting ఎలా పనిచేస్తుంది?
8. KNN Classification మరియు Regression మధ్య తేడా వివరించండి.
9. K విలువ పెరిగితే ఏమవుతుంది?
10. Manhattan మరియు Euclidean Distance మధ్య తేడా ఏమిటి?

### Advanced Level

11. Curse of Dimensionality వివరించండి.
12. K ఎంచుకోవడానికి Cross Validation ఎలా ఉపయోగపడుతుంది?
13. Uniform మరియు Distance Weighting వివరించండి.
14. Preprocessing ను Pipeline లో ఎందుకు ఉంచాలి?
15. KNN Prediction Time Complexity వివరించండి.

---

## 🚀 18. Mini Project: Iris Flower Classification Using KNN

### 🎯 Project Goal

Iris పువ్వుల కొలతల ఆధారంగా వాటి Species ను అంచనా వేసే Machine Learning Model తయారు చేయాలి.

### Dataset Features

- Sepal Length.
- Sepal Width.
- Petal Length.
- Petal Width.

### Target Classes

- Setosa.
- Versicolor.
- Virginica.

### Project Workflow

```text
Load Dataset
     |
     v
Explore Dataset
     |
     v
Separate X and y
     |
     v
Train-Test Split
     |
     v
Feature Scaling
     |
     v
Train KNN Model
     |
     v
Tune K Value
     |
     v
Evaluate Model
     |
     v
Predict New Flower
```

### Project Requirements

- Data పరిశీలనకు Pandas ఉపయోగించాలి.
- Visualization కోసం Matplotlib ఉపయోగించాలి.
- Feature Scaling కోసం StandardScaler ఉపయోగించాలి.
- Classification కోసం KNeighborsClassifier ఉపయోగించాలి.
- K ఎంపికకు Cross Validation ఉపయోగించాలి.
- Accuracy, Precision, Recall, F1-score మరియు Confusion Matrix తో Evaluation చేయాలి.

### ఈ Project ద్వారా నేర్చుకునేవి

పూర్తి KNN Classification Model ను తయారు చేయడం, Evaluate చేయడం మరియు వివరించడం నేర్చుకుంటారు.

---

## 🔁 19. Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| KNN | K-Nearest Neighbors |
| Learning Type | Supervised |
| Algorithm Type | Non-parametric |
| Learning Style | Instance-based / Lazy Learner |
| K | Neighbors సంఖ్య |
| Classification | Majority Voting |
| Regression | Target Values Average |
| Euclidean | సరళరేఖ దూరం |
| Manhattan | Absolute Differences మొత్తం |
| Minkowski | Generalized Distance |
| Feature Scaling | చాలా ముఖ్యమైనది |
| Small K | Noise ప్రభావం ఎక్కువ |
| Large K | Smooth Predictions |
| Hyperparameter Tuning | Cross Validation |
| Main Limitation | పెద్ద Dataset లో Prediction నెమ్మదిగా ఉండవచ్చు |

### 💡 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **K = ఎన్ని Neighbors?**
- **Distance = ఎంత దగ్గరగా ఉన్నాయి?**
- **Voting = ఏ Class గెలిచింది?**
- **Average = Regression Prediction.**
- **Scaling = సరైన Distance Calculation.**
- **Small K = ఎక్కువ Sensitivity.**
- **Large K = Smooth Prediction.**

### 🧠 ఒక్క వాక్యంలో KNN

**KNN అనేది కొత్త Data Point కు దగ్గరగా ఉన్న K Neighbors ను గుర్తించి, Classification కోసం Majority Voting మరియు Regression కోసం Averaging ఉపయోగించే Supervised Machine Learning Algorithm.**

---

## 📚 20. Official Learning Resources

1. [Scikit-learn – Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
2. [KNeighborsClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
3. [KNeighborsRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
4. [StandardScaler Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

---

## ✅ 21. Self-Assessment

తదుపరి అధ్యాయానికి వెళ్లే ముందు ఈ విషయాలు మీకు వచ్చాయో లేదో పరీక్షించుకోండి.

- [ ] KNN అంటే ఏమిటో వివరించగలనా?
- [ ] Euclidean మరియు Manhattan Distances లెక్కించగలనా?
- [ ] K విలువ మారితే ఏమవుతుందో వివరించగలనా?
- [ ] Feature Scaling ఎందుకు అవసరమో చెప్పగలనా?
- [ ] NumPy ఉపయోగించి KNN అమలు చేయగలనా?
- [ ] Scikit-learn ఉపయోగించి KNN Model తయారు చేయగలనా?
- [ ] Cross Validation ఉపయోగించి K విలువను ఎంచుకోగలనా?
- [ ] KNN Classification మరియు Regression మధ్య తేడా చెప్పగలనా?

### 🎯 అధ్యాయం 12 పూర్తయింది!

**తదుపరి అధ్యాయం: Chapter 13 – Decision Tree: Fundamentals**

ఈ అధ్యాయంలోని ముఖ్యమైన Concepts, Formulas మరియు Practical Implementation అర్థమైన తర్వాత మాత్రమే తదుపరి అధ్యాయానికి వెళ్లండి.