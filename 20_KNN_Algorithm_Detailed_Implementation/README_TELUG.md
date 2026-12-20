
# 📘 అధ్యాయం 20: KNN Algorithm – Detailed Implementation

## 🎯 ఈ అధ్యాయంలో మీరు నేర్చుకునేవి

ఈ అధ్యాయం పూర్తయ్యేసరికి మీరు:

- KNN లోపల ఎలా పనిచేస్తుందో అర్థం చేసుకుంటారు.
- Distance లను చేతితో లెక్కించడం నేర్చుకుంటారు.
- Euclidean Distance తెలుసుకుంటారు.
- Manhattan Distance తెలుసుకుంటారు.
- Minkowski Distance తెలుసుకుంటారు.
- Hamming Distance తెలుసుకుంటారు.
- సరైన K విలువను ఎలా ఎంచుకోవాలో నేర్చుకుంటారు.
- K చాలా తక్కువగా లేదా ఎక్కువగా ఉంటే ఏమవుతుందో తెలుసుకుంటారు.
- Weighted KNN నేర్చుకుంటారు.
- Feature Scaling ప్రాముఖ్యత తెలుసుకుంటారు.
- KNN Classification మరియు Regression అమలు చేస్తారు.
- NumPy ఉపయోగించి మొదటి నుంచి KNN తయారు చేస్తారు.
- Scikit-learn ఉపయోగించి KNN అమలు చేస్తారు.
- GridSearchCV ద్వారా Hyperparameter Tuning చేస్తారు.

---

## 1. 🤖 K-Nearest Neighbors అంటే ఏమిటి?

**K-Nearest Neighbors (KNN)** అనేది Supervised Machine Learning Algorithm.

ఇది Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.

కొత్త Data Point వచ్చినప్పుడు దానికి దగ్గరగా ఉన్న K Training Data Points ను పరిశీలించి Prediction చేస్తుంది.

దగ్గరలో ఉన్న Samples ను గుర్తించడానికి Distance Calculations ఉపయోగిస్తుంది.

### సులభమైన ఉదాహరణ

ఒక పండు Apple లేదా Orange అని గుర్తించాలి అనుకుందాం.

మన దగ్గర రెండు Features ఉన్నాయి:

- Weight.
- Size.

ఇప్పుడు కొత్త పండు వచ్చింది.

KNN ఆ పండుకు దగ్గరగా ఉన్న పాత పండులను గుర్తించి వాటి Labels ఆధారంగా కొత్త పండు ఏ తరగతికి చెందుతుందో నిర్ణయిస్తుంది.

### KNN ఎలా పనిచేస్తుంది?

1. Training Dataset ను Store చేస్తుంది.
2. K విలువను ఎంచుకుంటాము.
3. కొత్త Point మరియు Training Points మధ్య Distances లెక్కిస్తుంది.
4. Distances ను Sort చేస్తుంది.
5. దగ్గరలో ఉన్న K Neighbors ను ఎంచుకుంటుంది.
6. Classification కోసం Majority Voting చేస్తుంది.
7. Regression కోసం Average లెక్కిస్తుంది.

### KNN Workflow

```text id="5c3wz1"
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

## 2. 🧠 KNN ను Lazy Learning Algorithm అని ఎందుకు అంటారు?

KNN ను **Lazy Learning Algorithm** అంటారు.

ఎందుకంటే Training సమయంలో ఇది సాధారణ Predictive Model ను నిర్మించదు.

బదులుగా Training Data ను Store చేసుకుంటుంది.

కొత్త Prediction అవసరమైనప్పుడు ఎక్కువ Calculations చేస్తుంది.

### లక్షణాలు

- సాధారణ Model Fitting ప్రక్రియ ఉండదు.
- Training Samples ను Store చేస్తుంది.
- Prediction సమయంలో Distance Calculations అవసరం.
- Training సాధారణంగా వేగంగా ఉంటుంది.
- పెద్ద Dataset లో Prediction నెమ్మదిగా ఉండవచ్చు.

### Instance-Based Learning

KNN ను Instance-Based Learning అని కూడా అంటారు.

ఎందుకంటే ఇది గత Training Examples ను ఉపయోగించి కొత్త Predictions చేస్తుంది.

---

## 3. 🎯 K Value అంటే ఏమిటి?

Prediction కోసం ఎన్ని దగ్గరి Neighbors ను ఉపయోగించాలో K నిర్ణయిస్తుంది.

ఉదాహరణకు K = 3 అనుకుందాం.

అప్పుడు దగ్గరలో ఉన్న మూడు Data Points ను ఎంచుకుంటుంది.

వాటి Labels:

```text id="r27iv2"
Apple
Apple
Orange
```

Majority Voting ప్రకారం:

```text id="j8o6v9"
Prediction = Apple
```

### K మార్చినప్పుడు ఏమవుతుంది?

| K Value | సాధారణ ప్రభావం |
|---|---|
| K = 1 | ఒక్క Sample పై ఎక్కువ ఆధారపడుతుంది |
| Small K | Flexible Decision Boundary |
| Large K | Smooth Decision Boundary |
| Very Large K | Underfitting రావచ్చు |

### Small K

ప్రయోజనాలు:

- Local Patterns గుర్తించగలదు.
- Flexible గా పనిచేస్తుంది.

లోపాలు:

- Noise ప్రభావం ఎక్కువ.
- Overfitting రావచ్చు.

### Large K

ప్రయోజనాలు:

- Individual Noisy Samples ప్రభావం తగ్గుతుంది.
- Predictions Smooth గా ఉంటాయి.

లోపాలు:

- Local Patterns ను పట్టించుకోకపోవచ్చు.
- Underfitting రావచ్చు.

**గుర్తుంచుకునే చిట్కా:**

- Small K = ఎక్కువ Flexibility, ఎక్కువ Variance.
- Large K = Smooth Predictions, ఎక్కువ Bias వచ్చే అవకాశం.

---

## 4. 📐 KNN లో Distance Metrics

రెండు Data Points మధ్య ఎంత దూరం ఉందో Distance Metrics ద్వారా తెలుసుకుంటాము.

KNN దగ్గరలో ఉన్న Neighbors ను గుర్తించడానికి వీటిని ఉపయోగిస్తుంది.

ముఖ్యమైన Distance Metrics:

1. Euclidean Distance.
2. Manhattan Distance.
3. Minkowski Distance.
4. Hamming Distance.

---

## 5. 📏 Euclidean Distance

Euclidean Distance అనేది రెండు Points మధ్య ఉండే సరళ రేఖ దూరం.

KNN లో సాధారణంగా ఉపయోగించే Distance Metric ఇది.

### 2D Formula

$$
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
$$

### Multiple Dimensions Formula

$$
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

### ఉదాహరణ

రెండు Points తీసుకుందాం:

A = (2, 3)

B = (5, 7)

Step 1: Differences లెక్కించండి.

$$5-2=3$$

$$7-3=4$$

Step 2: వాటిని Square చేయండి.

$$3^2=9$$

$$4^2=16$$

Step 3: కలపండి.

$$9+16=25$$

Step 4: Square Root తీసుకోండి.

$$d=\sqrt{25}=5$$

**Final Answer: 5**

---

## 6. 🚶 Manhattan Distance

Manhattan Distance అనేది Coordinate Axes వెంట ప్రయాణించే మొత్తం దూరాన్ని లెక్కిస్తుంది.

దీనిని City Block Distance లేదా Taxicab Distance అని కూడా అంటారు.

### Formula

$$
d(x,y)=\sum_{i=1}^{n}|x_i-y_i|
$$

### ఉదాహరణ

A = (2, 3)

B = (5, 7)

Step 1: Absolute Differences లెక్కించండి.

$$|5-2|=3$$

$$|7-3|=4$$

Step 2: కలపండి.

$$d=3+4=7$$

**Final Answer: 7**

### Euclidean మరియు Manhattan మధ్య తేడా

| Euclidean | Manhattan |
|---|---|
| సరళ రేఖ దూరం | Coordinate Axes వెంట దూరం |
| Squared Differences ఉపయోగిస్తుంది | Absolute Differences ఉపయోగిస్తుంది |
| Square Root తీసుకుంటుంది | Square Root అవసరం లేదు |
| Geometric Spaces లో సాధారణంగా ఉపయోగిస్తారు | Grid లాంటి కదలికలకు ఉపయోగపడుతుంది |

---

## 7. 📐 Minkowski Distance

Minkowski Distance అనేది Generalized Distance Metric.

ఇందులో Euclidean మరియు Manhattan Distances ప్రత్యేక సందర్భాలుగా ఉంటాయి.

### Formula

$$
d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
$$

ఇక్కడ:

- `x`, `y` = రెండు Data Points.
- `p` = Distance Order.
- `n` = Dimensions సంఖ్య.

### P విలువల ఆధారంగా

| P Value | Distance |
|---:|---|
| 1 | Manhattan Distance |
| 2 | Euclidean Distance |
| 3 | p = 3 ఉన్న Minkowski Distance |

### ఉదాహరణ

A = (2, 3)

B = (5, 7)

p = 3 అయితే:

$$
d=(|5-2|^3+|7-3|^3)^{1/3}
$$

$$d=(3^3+4^3)^{1/3}$$

$$d=(27+64)^{1/3}$$

$$d=\sqrt[3]{91}\approx4.50$$

---

## 8. 🔤 Hamming Distance

Hamming Distance అనేది సమాన పొడవు ఉన్న రెండు Strings లేదా Categorical Sequences లో ఎన్ని స్థానాల్లో తేడా ఉందో లెక్కిస్తుంది.

### ఉదాహరణ

```text id="53m8vs"
A = 10110
B = 10011
```

ప్రతి Position పోల్చండి:

| Position | A | B | Difference ఉందా? |
|---:|---:|---:|---|
| 1 | 1 | 1 | లేదు |
| 2 | 0 | 0 | లేదు |
| 3 | 1 | 0 | ఉంది |
| 4 | 1 | 1 | లేదు |
| 5 | 0 | 1 | ఉంది |

మొత్తం Differences:

$$d=2$$

Hamming Distance = 2.

**గమనిక:** Scikit-learn లోని సాధారణ `KNeighborsClassifier` లో Euclidean, Manhattan వంటి Metrics లాగా Hamming Distance ఒక సాధారణ Named Choice గా అందుబాటులో ఉండదు. అవసరమైతే అనుకూలమైన Custom Distance Configuration ద్వారా ఉపయోగించవచ్చు.

---

## 9. 🧮 Distance Metrics ను చేతితో పోల్చడం

ఈ రెండు Points తీసుకుందాం:

A = (1, 2)

B = (4, 6)

| Distance | Calculation | Result |
|---|---|---:|
| Euclidean | √(3² + 4²) | 5 |
| Manhattan | 3 + 4 | 7 |
| Minkowski p=3 | (3³ + 4³)^(1/3) | 4.50 |

వేర్వేరు Distance Metrics వేర్వేరు Neighbor Rankings ఇవ్వవచ్చు.

కాబట్టి సరైన Metric ఎంచుకోవడం ముఖ్యం.

---

## 10. ⚠️ KNN లో Feature Scaling ఎందుకు అవసరం?

KNN అనేది Distance ఆధారంగా పనిచేసే Algorithm.

పెద్ద Numerical Range ఉన్న Features Distance Calculations పై ఎక్కువ ప్రభావం చూపవచ్చు.

### ఉదాహరణ

| Person | Age | Salary |
|---|---:|---:|
| A | 20 | 20000 |
| B | 25 | 50000 |
| C | 30 | 90000 |

Age విలువలు 20 నుంచి 30 వరకు ఉన్నాయి.

Salary విలువలు 20,000 నుంచి 90,000 వరకు ఉన్నాయి.

Scaling చేయకపోతే Salary Distance పై ఎక్కువ ప్రభావం చూపవచ్చు.

### StandardScaler

Formula:

$$z=\frac{x-\mu}{\sigma}$$

ఇక్కడ:

- `x` = అసలు విలువ.
- `μ` = Mean.
- `σ` = Standard Deviation.
- `z` = Standardized Value.

### MinMaxScaler

Formula:

$$
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
$$

ఇది Values ను సాధారణంగా 0 నుంచి 1 మధ్యకు మారుస్తుంది.

**ముఖ్యమైన విషయం:** Scaler ను Training Data పై మాత్రమే Fit చేయాలి. Data Leakage నివారించడానికి Pipeline ఉపయోగించాలి.

---

## 11. 🎯 సరైన K ను ఎలా ఎంచుకోవాలి?

K విలువను సరైన విధంగా ఎంచుకోవడం KNN Performance కు చాలా ముఖ్యం.

సాధారణంగా ప్రారంభ సూచనగా:

$$K=\sqrt{N}$$

ఇక్కడ `N` అనేది Training Samples సంఖ్య.

ఇది ఒక Heuristic మాత్రమే. ఉత్తమ K ఇదేనని హామీ లేదు.

### KNN కోసం Elbow Method

1. కొన్ని K Values ఎంచుకోవాలి.
2. ప్రతి K కోసం KNN Train చేయాలి.
3. Validation Error లెక్కించాలి.
4. K మరియు Error మధ్య Graph తయారు చేయాలి.
5. Error ఎలా మారుతుందో గమనించాలి.
6. Validation లేదా Cross Validation ఆధారంగా సరైన K ఎంచుకోవాలి.

### Python Code

```python id="gqewpd"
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

**ముఖ్యమైన విషయం:** ఇది Test Set ఉపయోగించి చేసే సాధారణ ప్రయోగం మాత్రమే. చివరి K ఎంపిక కోసం Training Data పై Cross Validation ఉపయోగించాలి. Final Evaluation కోసం Test Set ను ఒక్కసారి మాత్రమే ఉపయోగించాలి.

---

## 12. ⚖️ Weighted KNN

సాధారణ KNN లో ఎంచుకున్న అన్ని Neighbors కు సమాన Voting Importance ఉంటుంది.

Weighted KNN లో దగ్గరగా ఉన్న Neighbors కు ఎక్కువ ప్రాధాన్యత ఇస్తారు.

### ఉదాహరణ

K = 3 అనుకుందాం.

| Neighbor | Class | Distance |
|---|---|---:|
| A | Apple | 1 |
| B | Orange | 2 |
| C | Orange | 5 |

సాధారణ Voting:

- Apple = 1 Vote.
- Orange = 2 Votes.

Prediction = Orange.

Weighted KNN లో దగ్గరలో ఉన్న Neighbor కు ఎక్కువ Weight ఇస్తారు.

సాధారణంగా ఉపయోగించే Inverse Distance సూత్రం:

$$w_i=\frac{1}{d_i}$$

ఇక్కడ `dᵢ` అనేది Neighbor Distance.

ఉదాహరణ:

| Neighbor | Class | Distance | Weight |
|---|---|---:|---:|
| A | Apple | 1 | 1.00 |
| B | Orange | 2 | 0.50 |
| C | Orange | 5 | 0.20 |

Weighted Votes:

- Apple = 1.00.
- Orange = 0.70.

Prediction = Apple.

దగ్గరగా ఉన్న Sample ఫలితంపై ఎక్కువ ప్రభావం చూపుతుందని ఇది తెలియజేస్తుంది.

**గమనిక:** Scikit-learn లో `weights="distance"` Inverse-Distance Weighting ను ఉపయోగిస్తుంది. Distance సున్నా అయినప్పుడు ప్రత్యేకమైన Handling ఉంటుంది.

---

## 13. 💻 Scikit-learn ఉపయోగించి KNN Classification

### Step 1: Libraries Import చేయడం

```python id="2vyu3f"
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

### Step 2: Dataset Load చేయడం

```python id="4l6kji"
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", X.shape)
print("Target:", y.shape)
```

Expected Output:

```text id="wq1y9p"
Features: (150, 4)
Target: (150,)
```

### Step 3: Dataset Split చేయడం

```python id="2dr2v5"
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: KNN Pipeline తయారు చేయడం

```python id="b1s6qc"
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean"
    ))
])
```

### Step 5: Model Training

```python id="2hkl2r"
knn_model.fit(X_train, y_train)
```

### Step 6: Prediction

```python id="s4eg1q"
y_pred = knn_model.predict(X_test)
```

### Step 7: Evaluation

```python id="m8l6j0"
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

## 14. 🧪 NumPy ఉపయోగించి మొదటి నుంచి KNN తయారు చేయడం

ఇప్పుడు Scikit-learn KNN Estimator ఉపయోగించకుండా మనమే KNN Algorithm తయారు చేద్దాం.

### Step 1: NumPy Import చేయడం

```python id="k8z5jd"
import numpy as np
```

### Step 2: Dataset తయారు చేయడం

```python id="2z2v0b"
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

### Step 3: Euclidean Distance Function తయారు చేయడం

```python id="9o6v1m"
def euclidean_distance(point1, point2):

    return np.sqrt(np.sum((point1 - point2) ** 2))
```

### Step 4: KNN Prediction Function తయారు చేయడం

```python id="z6r2lx"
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

### Step 5: కొత్త Data Predict చేయడం

```python id="7u2u5r"
new_point = np.array([2, 2])

prediction = knn_predict(
    X_train,
    y_train,
    new_point,
    k=3
)

print("Predicted Class:", prediction)
```

Expected Output:

```text id="4z8r0v"
Predicted Class: A
```

### Code ఎలా పనిచేస్తుంది?

- `euclidean_distance()` రెండు Points మధ్య Distance లెక్కిస్తుంది.
- Loop ద్వారా కొత్త Point నుంచి అన్ని Training Points వరకు Distances లెక్కిస్తాము.
- `sort()` ద్వారా దగ్గరి నుంచి దూరం వరకు అమర్చుతాము.
- `distances[:k]` ద్వారా K దగ్గరి Neighbors ను ఎంచుకుంటాము.
- `np.unique()` ద్వారా Class Labels సంఖ్యను లెక్కిస్తాము.
- `np.argmax()` ద్వారా ఎక్కువగా ఉన్న Class ను ఎంచుకుంటాము.

---

## 15. 📈 KNN Regression

KNN ను Continuous Numerical Values Predict చేయడానికి కూడా ఉపయోగించవచ్చు.

KNN Regression లో K దగ్గరి Neighbors Target Values యొక్క Average ను సాధారణంగా Prediction గా ఉపయోగిస్తారు.

### Formula

$$
\hat{y}=\frac{1}{K}\sum_{i=1}^{K}y_i
$$

### ఉదాహరణ

K = 3 అనుకుందాం.

దగ్గరలో ఉన్న ఇళ్ల ధరలు:

```text id="r4w6nc"
100000
120000
140000
```

Prediction:

$$
\hat{y}=\frac{100000+120000+140000}{3}
$$

$$\hat{y}=120000$$

Predicted House Price = 120000.

### Scikit-learn Implementation

```python id="u4r6sp"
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

## 16. 🎛️ KNN ముఖ్యమైన Hyperparameters

| Parameter | అర్థం |
|---|---|
| `n_neighbors` | దగ్గరి Neighbors సంఖ్య |
| `weights` | Uniform లేదా Distance-based Voting |
| `algorithm` | Neighbor Search Algorithm |
| `leaf_size` | Tree Search లో Leaf Size |
| `metric` | Distance Metric |
| `p` | Minkowski Distance Power |

### Common Algorithms

| Algorithm | అర్థం |
|---|---|
| `auto` | సరైన Search Algorithm ను ఎంచుకుంటుంది |
| `ball_tree` | Ball Tree ఉపయోగిస్తుంది |
| `kd_tree` | KD Tree ఉపయోగిస్తుంది |
| `brute` | Distances ను నేరుగా లెక్కిస్తుంది |

### Metric Examples

```python id="3l8q7m"
KNeighborsClassifier(metric="euclidean")
```

```python id="v3n8kd"
KNeighborsClassifier(metric="manhattan")
```

```python id="u1q7wx"
KNeighborsClassifier(metric="minkowski", p=3)
```

---

## 17. 🔧 GridSearchCV ఉపయోగించి Hyperparameter Tuning

GridSearchCV వివిధ Parameter Combinations ను Cross Validation ద్వారా పరీక్షిస్తుంది.

```python id="p6l2qx"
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

**గమనిక:** ఈ Parameter Grid లో `p` అనేది Minkowski Distance ను నియంత్రిస్తుంది. `metric="minkowski"` ఉన్నప్పుడు ఇది ముఖ్యంగా పనిచేస్తుంది. Euclidean మరియు Manhattan Metrics ను అదే విధంగా మార్చదు.

మరింత స్పష్టమైన Search కోసం ప్రతి Metric కు విడిగా Parameter Grids తయారు చేయవచ్చు.

---

## 18. ⏱️ Time మరియు Space Complexity

ఇక్కడ:

- `N` = Training Samples సంఖ్య.
- `D` = Features సంఖ్య.
- `K` = Neighbors సంఖ్య.

### Training Complexity

KNN ప్రధానంగా Training Data ను Store చేస్తుంది.

సాధారణ Storage మరియు Setup Cost:

$$O(ND)$$

### Prediction Complexity

Brute-force Search లో Distance Calculations కోసం:

$$O(ND)$$

అన్ని Distances ను Sort చేయడానికి:

$$O(N\log N)$$

పూర్తి Sorting చేయకుండా Partial Selection ఉపయోగించే విధానాలు కూడా ఉన్నాయి.

### Space Complexity

Training Data ను Store చేయడానికి:

$$O(ND)$$

### ముఖ్యమైన విషయం

KNN Training తక్కువ ఖర్చుతో జరుగుతుంది. కానీ Prediction సమయంలో కొత్త Sample ను Training Data లోని Samples తో పోల్చాల్సి ఉంటుంది కాబట్టి ఎక్కువ సమయం పట్టవచ్చు.

నిజమైన Performance అనేది Search Algorithm, Features సంఖ్య, Dataset Size మరియు Data Distribution పై ఆధారపడి ఉంటుంది.

---

## 19. ⚖️ KNN vs ఇతర Algorithms

| అంశం | KNN | Logistic Regression | Decision Tree |
|---|---|---|---|
| Learning Type | Supervised | Supervised | Supervised |
| Model Type | Instance-Based | Parametric | Tree-Based |
| Training | Data Store చేస్తుంది | Coefficients నేర్చుకుంటుంది | Decision Rules నేర్చుకుంటుంది |
| Prediction | Distance-based | Equation-based | Rule-based |
| Feature Scaling | ముఖ్యమైనది | సాధారణంగా ఉపయోగకరం | సాధారణంగా అవసరం లేదు |
| Interpretability | మధ్యస్థం | ఎక్కువ | చిన్న Trees లో ఎక్కువ |
| Large Dataset | Prediction నెమ్మదిగా ఉండవచ్చు | సాధారణంగా సమర్థవంతం | Tree Size పై ఆధారపడుతుంది |

---

## 20. ⚠️ KNN లో సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన విధానం |
|---|---|
| K ను యాదృచ్ఛికంగా ఎంచుకోవడం | వేర్వేరు K Values Validate చేయాలి |
| Features Scale చేయకపోవడం | StandardScaler ఉపయోగించాలి |
| సరిపోని Metric ఉపయోగించడం | Distance Metrics పోల్చాలి |
| చాలా చిన్న K ఉపయోగించడం | Noise మరియు Overfitting పరిశీలించాలి |
| చాలా పెద్ద K ఉపయోగించడం | Underfitting పరిశీలించాలి |
| Class Imbalance పట్టించుకోకపోవడం | సరైన Evaluation Metrics ఉపయోగించాలి |
| అన్ని Data పై Scaler Fit చేయడం | Pipeline ఉపయోగించాలి |
| Training Data మాత్రమే Evaluate చేయడం | Unseen Test Data ఉపయోగించాలి |
| Training Samples కంటే పెద్ద K ఉపయోగించడం | K ను Training Samples సంఖ్యలోపే ఉంచాలి |

---

## 21. 🧠 KNN ప్రయోజనాలు

1. అర్థం చేసుకోవడం మరియు అమలు చేయడం సులభం.
2. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
3. క్లిష్టమైన Training Procedure అవసరం లేదు.
4. Non-linear Decision Boundaries ను గుర్తించగలదు.
5. వివిధ Distance Metrics ఉపయోగించవచ్చు.
6. చిన్న Dataset లకు ఉపయోగకరంగా ఉంటుంది.

## 22. ❌ KNN లోపాలు

1. పెద్ద Dataset లపై Prediction నెమ్మదిగా ఉండవచ్చు.
2. Training Data ను Store చేయాలి.
3. Feature Scaling పై ఆధారపడుతుంది.
4. ఉపయోగం లేని Features ప్రభావం చూపవచ్చు.
5. K మరియు Distance Metric ఎంపికపై Performance ఆధారపడి ఉంటుంది.
6. ఎక్కువ Dimensions ఉన్న Data లో ఇబ్బంది పడవచ్చు.
7. Class Imbalance ప్రభావం ఉండవచ్చు.

---

## 23. 🎤 Interview Questions and Answers

**Q1. KNN అంటే ఏమిటి?**

దగ్గరలో ఉన్న Training Samples ఆధారంగా Prediction చేసే Supervised Machine Learning Algorithm.

**Q2. KNN ను Lazy Learning అని ఎందుకు అంటారు?**

Training Data ను Store చేసి, Prediction సమయంలో ఎక్కువ Calculations చేస్తుంది కాబట్టి.

**Q3. K అంటే ఏమిటి?**

Prediction కోసం ఉపయోగించే దగ్గరి Neighbors సంఖ్య.

**Q4. Euclidean Distance అంటే ఏమిటి?**

రెండు Points మధ్య ఉండే సరళ రేఖ దూరం.

**Q5. Manhattan Distance అంటే ఏమిటి?**

Absolute Coordinate Differences ను కలిపి లెక్కించే దూరం.

**Q6. Minkowski Distance అంటే ఏమిటి?**

Manhattan మరియు Euclidean Distances ను కలిగి ఉండే Generalized Distance Metric.

**Q7. KNN లో Feature Scaling ఎందుకు అవసరం?**

పెద్ద Numerical Range ఉన్న Features Distance Calculations పై ఎక్కువ ప్రభావం చూపవచ్చు కాబట్టి.

**Q8. K చాలా తక్కువగా ఉంటే ఏమవుతుంది?**

Model Noise కు సున్నితంగా మారి Overfitting రావచ్చు.

**Q9. K చాలా ఎక్కువగా ఉంటే ఏమవుతుంది?**

Model చాలా Smooth గా మారి Underfitting రావచ్చు.

**Q10. Weighted KNN అంటే ఏమిటి?**

దగ్గరగా ఉన్న Neighbors కు ఎక్కువ ప్రాధాన్యత ఇచ్చే KNN విధానం.

**Q11. KNN ను Regression కోసం ఉపయోగించవచ్చా?**

అవును. దగ్గరి Neighbors Target Values యొక్క Average లేదా Weighted Average ఉపయోగించి Prediction చేస్తుంది.

**Q12. KNN లో ప్రధానమైన లోపం ఏమిటి?**

పెద్ద Dataset లలో Prediction చేయడానికి ఎక్కువ Computation అవసరం కావచ్చు.

---

## 24. 📝 Practice Questions

### Beginner Level

1. KNN ను నిర్వచించండి.
2. KNN ను Lazy Learning అని ఎందుకు అంటారు?
3. K అంటే ఏమిటి?
4. Euclidean Distance అంటే ఏమిటి?
5. Manhattan Distance అంటే ఏమిటి?
6. Weighted KNN అంటే ఏమిటి?

### Intermediate Level

1. (2, 3) మరియు (5, 7) మధ్య Euclidean Distance లెక్కించండి.
2. (2, 3) మరియు (5, 7) మధ్య Manhattan Distance లెక్కించండి.
3. Minkowski Distance వివరించండి.
4. K చాలా తక్కువగా ఉంటే ఏమవుతుంది?
5. Feature Scaling ఎందుకు అవసరం?
6. KNN Regression వివరించండి.

### Advanced Level

1. NumPy ఉపయోగించి మొదటి నుంచి KNN అమలు చేయండి.
2. Euclidean మరియు Manhattan Distance Rankings పోల్చండి.
3. GridSearchCV K ను ఎలా ఎంచుకుంటుందో వివరించండి.
4. KNN Time Complexity వివరించండి.
5. KNN లో Class Imbalance ను ఎలా నిర్వహించవచ్చు?
6. Curse of Dimensionality KNN పై ఎలా ప్రభావం చూపుతుందో వివరించండి.

---

## 25. 🚀 Mini Project: Customer Classification Using KNN

### Project లక్ష్యం

Customer Features ఆధారంగా వారిని వేర్వేరు Categories లోకి వర్గీకరించే KNN Model తయారు చేయాలి.

### Dataset

Numerical Features మరియు Classification Target ఉన్న Customer Dataset ఉపయోగించండి.

### Project Workflow

```text id="p3b6tw"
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

- Python ఉపయోగించాలి.
- Pandas మరియు NumPy ఉపయోగించాలి.
- Exploratory Data Analysis చేయాలి.
- Missing Values నిర్వహించాలి.
- అవసరమైతే Categorical Features Encode చేయాలి.
- StandardScaler ఉపయోగించాలి.
- KNN Classification అమలు చేయాలి.
- Euclidean మరియు Manhattan Metrics పోల్చాలి.
- వేర్వేరు K Values పరీక్షించాలి.
- GridSearchCV ఉపయోగించాలి.
- Accuracy, Precision, Recall, F1-score మరియు Confusion Matrix తో Evaluate చేయాలి.
- README లో మీ పరిశీలనలు రాయాలి.

---

## 26. ⚡ Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| KNN | దగ్గరి Neighbors ఆధారంగా Prediction |
| Lazy Learning | Data Store చేసి తరువాత Prediction |
| K | Neighbors సంఖ్య |
| Euclidean | సరళ రేఖ దూరం |
| Manhattan | Absolute Coordinate Differences |
| Minkowski | Generalized Distance |
| Hamming | స్థానాల మధ్య Differences లెక్కించడం |
| Weighted KNN | దగ్గరి Points కు ఎక్కువ Weight |
| Small K | ఎక్కువ Sensitivity, Overfitting రావచ్చు |
| Large K | Smooth Predictions, Underfitting రావచ్చు |
| StandardScaler | Features Standardize చేస్తుంది |
| MinMaxScaler | Features ను ఒక Range లోకి మారుస్తుంది |
| KNeighborsClassifier | Classification |
| KNeighborsRegressor | Regression |
| GridSearchCV | Hyperparameter Tuning |

### ముఖ్యమైన సూత్రాలు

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

**ప్రారంభ K అంచనా:**

$$K\approx\sqrt{N}$$

---

## 27. 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **KNN** = దగ్గరి Samples ను గుర్తించి Prediction చేయడం.
- **K** = Neighbors సంఖ్య.
- **Euclidean** = సరళ రేఖ దూరం.
- **Manhattan** = City Block దూరం.
- **Minkowski** = General Distance Formula.
- **Hamming** = Differences సంఖ్య.
- **Weighted KNN** = దగ్గరి Points కు ఎక్కువ ప్రాధాన్యత.
- **Small K** = ఎక్కువ Sensitivity.
- **Large K** = Smooth Predictions.
- **Scaling** = Distance Calculations కు ముఖ్యమైనది.

### ఒక్క వాక్యంలో KNN

**KNN అనేది ఎంచుకున్న Distance Metric ఆధారంగా దగ్గరలో ఉన్న K Training Samples యొక్క Labels లేదా Target Values ఉపయోగించి కొత్త Data Point కు Prediction చేసే Algorithm.**

---

## 28. 📚 Official Learning Resources

1. [Scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
2. [KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
3. [KNeighborsRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
4. [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
5. [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

---

## 29. 🎯 Self-Assessment Checklist

- [ ] KNN అర్థమైంది.
- [ ] Lazy Learning అర్థమైంది.
- [ ] K Values గురించి వివరించగలను.
- [ ] Euclidean Distance లెక్కించగలను.
- [ ] Manhattan Distance లెక్కించగలను.
- [ ] Minkowski Distance అర్థమైంది.
- [ ] Hamming Distance అర్థమైంది.
- [ ] Weighted KNN అర్థమైంది.
- [ ] Feature Scaling అర్థమైంది.
- [ ] Validation ఉపయోగించి K ఎంచుకోగలను.
- [ ] Scikit-learn తో KNN అమలు చేయగలను.
- [ ] NumPy తో మొదటి నుంచి KNN తయారు చేయగలను.
- [ ] KNN Regression అమలు చేయగలను.
- [ ] GridSearchCV ద్వారా KNN Tune చేయగలను.
- [ ] Interview లో KNN వివరించగలను.

---

## ➡️ తదుపరి అధ్యాయం

**అధ్యాయం 21: Clustering**

ఈ అధ్యాయంలో నేర్చుకునేవి:

- Clustering అంటే ఏమిటి?
- Supervised vs Unsupervised Learning.
- K-Means Clustering.
- Centroids.
- Clustering లో Euclidean Distance.
- Elbow Method.
- Silhouette Score.
- Hierarchical Clustering.
- DBSCAN.
- Python Practical Implementation.

అధ్యాయం 21 ప్రారంభించడానికి `NEXT README` అని టైప్ చేయండి.
