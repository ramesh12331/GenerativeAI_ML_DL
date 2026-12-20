

# 🔄 అధ్యాయం 15: Cross Validation in Machine Learning

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు:

- Cross Validation అంటే ఏమిటి?
- Cross Validation ఎందుకు అవసరం?
- Train-Test Split మరియు Cross Validation మధ్య తేడా.
- K-Fold Cross Validation.
- Stratified K-Fold Cross Validation.
- Leave-One-Out Cross Validation.
- Repeated K-Fold.
- Time Series Cross Validation.
- Scikit-learn తో Cross Validation Implementation.
- Data Leakage ను ఎలా నివారించాలి?
- ఉత్తమ Machine Learning Model ను ఎలా ఎంచుకోవాలి?

నేర్చుకుంటారు.

---

## 🧠 2. Cross Validation అంటే ఏమిటి?

**Cross Validation** అనేది Machine Learning Model కొత్త Data పై ఎంత బాగా పనిచేస్తుందో అంచనా వేయడానికి ఉపయోగించే Model Evaluation Technique.

ఇది Dataset ను అనేక Training మరియు Validation భాగాలుగా విభజిస్తుంది.

ప్రతి సారి వేర్వేరు భాగాలతో Model ను Train చేసి Evaluate చేస్తుంది.

### 💡 సులభమైన నిర్వచనం

Dataset ను అనేక Train-Validation విభజనలుగా మార్చి Model పనితీరును అనేకసార్లు పరీక్షించే పద్ధతిని Cross Validation అంటారు.

### 🌍 నిజ జీవిత ఉదాహరణ

మీ దగ్గర 100 మంది విద్యార్థులు ఉన్నారు అనుకుందాం.

వారి జ్ఞానాన్ని పరీక్షించడానికి ఒకే Group ను కాకుండా, అనేక Groups గా విభజించి పరీక్షలు నిర్వహిస్తారు.

ప్రతి Group కు పరీక్షలో పాల్గొనే అవకాశం ఉంటుంది.

దీని ద్వారా మొత్తం విద్యార్థుల పనితీరుపై మంచి అవగాహన వస్తుంది.

---

## ❓ 3. Cross Validation ఎందుకు అవసరం?

ఒక Model Train చేసి 95% Accuracy వచ్చింది అనుకుందాం.

అంటే వెంటనే ఆ Model చాలా మంచిదని చెప్పగలమా?

అవసరం లేదు.

ఎందుకంటే మనం Dataset ను ఎలా Split చేశామనే దానిపై Result ఆధారపడి ఉండవచ్చు.

### ఒకే Train-Test Split లో సమస్యలు

1. Test Data లో సులభమైన Samples ఉండవచ్చు.
2. Test Data లో కష్టమైన Samples ఉండవచ్చు.
3. Random Split మార్చితే Accuracy మారవచ్చు.
4. చిన్న Dataset లో ఒకే Test Set అన్ని Patterns ను చూపించకపోవచ్చు.

Cross Validation అనేక Splits పై Model ను Evaluate చేయడంలో సహాయపడుతుంది.

### ప్రయోజనాలు

- Model Evaluation మరింత నమ్మదగినదిగా ఉంటుంది.
- Models ను పోల్చడానికి ఉపయోగపడుతుంది.
- Hyperparameter Tuning కు ఉపయోగపడుతుంది.
- Model పనితీరులో మార్పులను గుర్తించవచ్చు.
- పరిమిత Training Data ను మెరుగ్గా ఉపయోగించుకోవచ్చు.

---

## 📊 4. Train-Test Split vs Cross Validation

| Train-Test Split | Cross Validation |
|---|---|
| సాధారణంగా ఒక Split | అనేక Splits |
| ఒక ప్రధాన Evaluation | అనేక Evaluation Scores |
| వేగంగా పూర్తవుతుంది | ఎక్కువ Computation అవసరం |
| Final Evaluation కు ఉపయోగపడుతుంది | Model Selection కు ఉపయోగపడుతుంది |
| ఒక Split పై ఆధారపడి ఉంటుంది | అనేక Folds పై పనితీరును పరిశీలిస్తుంది |

### Train-Test Split ఉదాహరణ

మన దగ్గర 100 Records ఉన్నాయని అనుకుందాం.

- Training Data = 80 Records.
- Testing Data = 20 Records.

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

### ముఖ్యమైన తేడా

Cross Validation ఉపయోగిస్తున్నామంటే Final Independent Test Set అవసరం లేదని కాదు.

మంచి Workflow:

1. Final Test Set ను వేరుగా ఉంచాలి.
2. మిగిలిన Training Data పై Cross Validation చేయాలి.
3. సరైన Model మరియు Hyperparameters ఎంచుకోవాలి.
4. పూర్తి Training Portion తో Selected Model ను Train చేయాలి.
5. చివరగా ఎప్పుడూ ఉపయోగించని Test Set పై Evaluate చేయాలి.

---

## 🔄 5. K-Fold Cross Validation అంటే ఏమిటి?

K-Fold Cross Validation లో Dataset ను K సమాన పరిమాణానికి దగ్గరగా ఉండే Folds గా విభజిస్తారు.

Model ను మొత్తం K సార్లు Train చేస్తారు.

ప్రతి Iteration లో:

- ఒక Fold ను Validation కోసం ఉపయోగిస్తారు.
- మిగిలిన K−1 Folds ను Training కోసం ఉపయోగిస్తారు.

ప్రతి Fold ఒకసారి Validation కోసం ఉపయోగించబడుతుంది.

### ఉదాహరణ: 5-Fold Cross Validation

మన దగ్గర 100 Records ఉన్నాయని అనుకుందాం.

K = 5 అయితే:

- ప్రతి Fold లో సుమారు 20 Records ఉంటాయి.
- Training లో సుమారు 80 Records ఉంటాయి.
- Validation లో సుమారు 20 Records ఉంటాయి.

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

1. Dataset ను K Folds గా విభజించాలి.
2. మొదటి Fold ను Validation కోసం తీసుకోవాలి.
3. మిగిలిన Folds తో Model Train చేయాలి.
4. Validation Score లెక్కించాలి.
5. ప్రతి Fold కోసం ఇదే ప్రక్రియ చేయాలి.
6. చివరగా Average Score లెక్కించాలి.

---

## 📐 6. Cross Validation Score Calculation

5-Fold Cross Validation లో ఈ Accuracy Scores వచ్చాయని అనుకుందాం.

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

Folds మధ్య Scores ఎంత మారుతున్నాయో తెలుసుకోవడానికి Standard Deviation ఉపయోగపడుతుంది.

Population Standard Deviation:

$$
\sigma =
\sqrt{
\frac{\sum_{i=1}^{K}(Score_i-\mu)^2}{K}
}
$$

ఇక్కడ:

- \(Score_i\) = ప్రతి Fold Score.
- \(\mu\) = Mean Score.
- \(K\) = మొత్తం Folds సంఖ్య.

**అర్థం:**

- Mean Score ఎక్కువగా ఉండటం సాధారణంగా మంచిది.
- Standard Deviation తక్కువగా ఉంటే Scores మరింత స్థిరంగా ఉన్నాయని అర్థం.
- Models ను పోల్చేటప్పుడు రెండింటినీ పరిశీలించాలి.

---

## 🎯 7. Stratified K-Fold Cross Validation

### Stratified K-Fold అంటే ఏమిటి?

Stratified K-Fold అనేది Original Classification Dataset లో ఉన్న Class Proportions ను ప్రతి Fold లో కూడా సుమారుగా అలాగే ఉంచే పద్ధతి.

ఇది ముఖ్యంగా Imbalanced Classification Dataset లో ఉపయోగపడుతుంది.

### ఉదాహరణ Dataset

ఒక Dataset లో:

- Pass Samples = 90.
- Fail Samples = 10.

మొత్తం = 100.

సాధారణ K-Fold ఉపయోగించినప్పుడు ప్రతి Fold లో Class Proportions వేర్వేరుగా ఉండవచ్చు.

Stratified K-Fold ఉపయోగిస్తే Original Class Distribution ను ప్రతి Fold లో సాధ్యమైనంతవరకు అలాగే ఉంచడానికి ప్రయత్నిస్తుంది.

### ఉదాహరణ: 5 Folds

ప్రతి Fold లో సుమారుగా:

- Pass = 18.
- Fail = 2.

### పోలిక

| K-Fold | Stratified K-Fold |
|---|---|
| K Folds గా విభజిస్తుంది | K Folds గా విభజిస్తుంది |
| Class Proportions ను ప్రత్యేకంగా కాపాడదు | Class Proportions ను సుమారుగా కాపాడుతుంది |
| సాధారణ Dataset Splitting | Classification కు ముఖ్యంగా ఉపయోగపడుతుంది |
| Class Distribution మారవచ్చు | Class Balance కాపాడటానికి సహాయపడుతుంది |

**గుర్తుంచుకోండి:** Classification లో Class Proportions ముఖ్యమైనప్పుడు Stratification ఉపయోగించాలి.

---

## 🔁 8. Repeated K-Fold Cross Validation

Repeated K-Fold అనేది K-Fold Cross Validation ను వేర్వేరు Random Splits తో అనేకసార్లు చేయడం.

ఉదాహరణ:

- 5 Folds.
- 3 Repeats.

మొత్తం Model Evaluations:

$$
5 \times 3 = 15
$$

ఇది మరిన్ని Split Configurations పై Model పనితీరును పరిశీలించడానికి ఉపయోగపడుతుంది.

ఎక్కువ Evaluation అవసరమైనప్పుడు, Computation సమయం అందుబాటులో ఉన్నప్పుడు ఉపయోగించవచ్చు.

---

## 🎯 9. Leave-One-Out Cross Validation (LOOCV)

LOOCV అనేది Cross Validation లో ఒక ప్రత్యేక పద్ధతి.

Dataset లో N Samples ఉంటే:

- ఒక Sample ను Validation కోసం ఉపయోగిస్తారు.
- మిగిలిన N−1 Samples ను Training కోసం ఉపయోగిస్తారు.
- ఈ ప్రక్రియ N సార్లు జరుగుతుంది.

### ఉదాహరణ

మన దగ్గర 5 Records ఉన్నాయని అనుకుందాం.

| Iteration | Training Samples | Validation Sample |
|---|---:|---|
| 1 | 4 | Record 1 |
| 2 | 4 | Record 2 |
| 3 | 4 | Record 3 |
| 4 | 4 | Record 4 |
| 5 | 4 | Record 5 |

మొత్తం Evaluations:

$$
Number\ of\ Fits = N
$$

### ప్రయోజనాలు

- ప్రతి Iteration లో దాదాపు అన్ని Samples Training కు ఉపయోగపడతాయి.
- చాలా చిన్న Datasets కు ఉపయోగపడుతుంది.

### నష్టాలు

- పెద్ద Dataset లో Computation ఎక్కువగా ఉంటుంది.
- Validation Estimates లో Variance ఎక్కువగా ఉండవచ్చు.

---

## ⏳ 10. Time Series Cross Validation

Time Series Data సాధారణ Dataset లాగా ఉండదు.

ఉదాహరణలు:

- Stock Prices.
- Daily Sales.
- Temperature Measurements.
- Website Traffic.

Time Series లో భవిష్యత్తు Data ను ఉపయోగించి గతాన్ని Predict చేయకూడదు.

అందువల్ల Forecasting కోసం సాధారణ Random K-Fold సాధారణంగా సరైన ఎంపిక కాదు.

### ఉదాహరణ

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

### ముఖ్యమైన నియమం

Forecasting Model ను Evaluate చేసేటప్పుడు కాలక్రమాన్ని తప్పనిసరిగా పాటించాలి.

Scikit-learn లో దీనికోసం `TimeSeriesSplit` అందుబాటులో ఉంది.

---

## 🧩 11. Cross Validation రకాలు – పోలిక

| Method | ముఖ్యమైన ఉపయోగం |
|---|---|
| K-Fold | సాధారణ Model Evaluation |
| Stratified K-Fold | Class Proportions ఉన్న Classification |
| Repeated K-Fold | అనేక Randomized Evaluations |
| Leave-One-Out | చిన్న Datasets |
| TimeSeriesSplit | కాలానికి సంబంధించిన Data |
| Group K-Fold | ఒకే Group కు సంబంధించిన Data |

### Group K-Fold అంటే ఏమిటి?

ఒకే Group కు చెందిన Samples Training మరియు Validation రెండింటిలో కలిసిపోకుండా చూసే పద్ధతి Group K-Fold.

ఉదాహరణ:

ఒక Dataset లో ఒకే Customer కు సంబంధించిన అనేక Records ఉన్నాయని అనుకుందాం.

ఆ Customer కు చెందిన అన్ని Records ఒకే Fold లో ఉండాలి.

దీనివల్ల ఒకే Customer కు సంబంధించిన సమాచారం Training మరియు Validation రెండింటిలో ఉండటం వల్ల వచ్చే తప్పుదారి పట్టించే Evaluation తగ్గుతుంది.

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

ఖచ్చితమైన Scores అనేవి Dataset Split మరియు Model Settings పై ఆధారపడి ఉంటాయి.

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

గమనిక: RepeatedKFold Class Proportions ను కాపాడదు. Classification లో Stratification అవసరమైతే `RepeatedStratifiedKFold` ఉపయోగించాలి.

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

Iris Dataset లో మొత్తం 150 Model Evaluations జరుగుతాయి.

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

ఇది కాలక్రమాన్ని పాటిస్తూ Training మరియు Testing భాగాలను సృష్టిస్తుంది.

---

## 🛡️ 18. Data Leakage అంటే ఏమిటి?

Training సమయంలో Model కు తెలియకూడని సమాచారం Training Process లోకి రావడాన్ని Data Leakage అంటారు.

దీనివల్ల Validation లేదా Test Scores వాస్తవానికి మించిన స్థాయిలో కనిపించవచ్చు.

### ఉదాహరణ

Cross Validation చేయడానికి ముందు మొత్తం Dataset పై Scaling చేశారని అనుకుందాం.

అప్పుడు Validation Fold కూడా Scaling Parameters ను ప్రభావితం చేసింది.

ఇది Data Leakage కు ఒక ఉదాహరణ.

### తప్పు Workflow

```text
Complete Dataset
       |
       v
Scale Entire Dataset
       |
       v
Cross Validation
```

### సరైన Workflow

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

### Pipeline ఉపయోగించడం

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

ఈ Pipeline ప్రతి Training Fold లో Scaling ను విడిగా Fit చేస్తుంది.

---

## 🏆 19. Cross Validation తో Model Comparison

Cross Validation ఉపయోగించి అనేక Models ను ఒకే Folds ఆధారంగా పోల్చవచ్చు.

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

### ఏమి పోల్చాలి?

- Mean Cross Validation Score.
- Standard Deviation.
- Computation Time.
- Model Complexity.
- Independent Test Set పై Performance.

అత్యధిక Mean Score మాత్రమే చూసి వెంటనే Model ను ఎంచుకోకూడదు.

---

## 🎛️ 20. Cross Validation తో Hyperparameter Tuning

Cross Validation తో GridSearchCV ను ఉపయోగించవచ్చు.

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

GridSearchCV అనేది ఇచ్చిన Hyperparameter Combinations ను Cross Validation ద్వారా పరిశీలిస్తుంది.

చాలా ఎక్కువ Tuning చేసిన తర్వాత కూడా నిష్పక్షపాత Final Evaluation కావాలంటే, ఎప్పుడూ ఉపయోగించని Test Set పై Selected Model ను Evaluate చేయాలి. అవసరమైతే Nested Cross Validation కూడా ఉపయోగించవచ్చు.

---

## ❌ 21. సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన పద్ధతి |
|---|---|
| Tuning కోసం Test Data ను పదేపదే ఉపయోగించడం | Final Test Set ను వేరుగా ఉంచాలి |
| Forecasting కు Random K-Fold ఉపయోగించడం | TimeSeriesSplit ఉపయోగించాలి |
| Class Imbalance ను పట్టించుకోకపోవడం | Stratified K-Fold పరిశీలించాలి |
| Cross Validation కు ముందు Scaling చేయడం | Pipeline ఉపయోగించాలి |
| ఒకే Group Training మరియు Validation లో ఉండటం | GroupKFold ఉపయోగించాలి |
| Mean Score మాత్రమే చూడడం | Variability మరియు Final Test Performance చూడాలి |
| అవసరం లేకుండా చాలా Folds ఉపయోగించడం | Accuracy మరియు Computation మధ్య సమతుల్యత పాటించాలి |

---

## 🎤 22. Interview Questions and Answers

**Q1. Cross Validation అంటే ఏమిటి?**

అనేక Train-Validation Splits ఉపయోగించి Model ను Evaluate చేసే పద్ధతి.

**Q2. K-Fold Cross Validation అంటే ఏమిటి?**

Dataset ను K Folds గా విభజించి, ప్రతి Fold ను ఒకసారి Validation కోసం ఉపయోగించడం.

**Q3. 5-Fold Cross Validation అంటే ఏమిటి?**

Dataset ను ఐదు Folds గా విభజించి ఐదు Evaluations చేయడం.

**Q4. Stratified K-Fold అంటే ఏమిటి?**

ప్రతి Fold లో Class Proportions ను సుమారుగా అలాగే ఉంచే పద్ధతి.

**Q5. LOOCV అంటే ఏమిటి?**

ప్రతి Iteration లో ఒక Sample ను Validation కోసం ఉపయోగించే పద్ధతి.

**Q6. TimeSeriesSplit అంటే ఏమిటి?**

కాలక్రమాన్ని పాటిస్తూ Data ను Train మరియు Validation భాగాలుగా విభజించడం.

**Q7. Data Leakage అంటే ఏమిటి?**

Training సమయంలో తెలియకూడని సమాచారం Model Training ను ప్రభావితం చేయడం.

**Q8. Train-Test Split మరియు Cross Validation మధ్య తేడా ఏమిటి?**

Train-Test Split సాధారణంగా ఒక Split ను Evaluate చేస్తుంది. Cross Validation అనేక Splits ను Evaluate చేస్తుంది.

**Q9. GridSearchCV అంటే ఏమిటి?**

Cross Validation ఉపయోగించి Hyperparameter Combinations ను పరిశీలించే Scikit-learn Tool.

**Q10. Stratified K-Fold ఎందుకు ఉపయోగిస్తారు?**

ప్రతి Fold లో Class Proportions ను సుమారుగా ఒకేలా ఉంచడానికి.

---

## 🏋️ 23. Practice Exercises

### Beginner Level

1. Cross Validation నిర్వచించండి.
2. Train-Test Split వివరించండి.
3. K-Fold అంటే ఏమిటి?
4. Fold అంటే ఏమిటి?
5. Stratified K-Fold అంటే ఏమిటి?

### Intermediate Level

6. LOOCV వివరించండి.
7. Repeated K-Fold వివరించండి.
8. TimeSeriesSplit వివరించండి.
9. Data Leakage అంటే ఏమిటి?
10. Pipeline ఎందుకు ఉపయోగిస్తారు?

### Practical Level

11. 5-Fold Cross Validation Implement చేయండి.
12. Stratified K-Fold Implement చేయండి.
13. LOOCV Implement చేయండి.
14. Decision Tree మరియు Random Forest ను Cross Validation తో పోల్చండి.
15. GridSearchCV ఉపయోగించి సరైన Hyperparameters కనుగొనండి.

---

## 🚀 24. Mini Project – Compare Machine Learning Models

### లక్ష్యం

Cross Validation ఉపయోగించి అనేక Classification Models ను పోల్చాలి.

### Dataset

Iris Dataset ఉపయోగించండి.

### Models

1. Logistic Regression.
2. Decision Tree.
3. Random Forest.
4. K-Nearest Neighbors.

### చేయాల్సిన పనులు

1. Iris Dataset Load చేయండి.
2. Stratified K-Fold Create చేయండి.
3. Cross Validation ఉపయోగించి ప్రతి Model ను Train చేయండి.
4. Fold Scores లెక్కించండి.
5. Mean Accuracy లెక్కించండి.
6. Standard Deviation లెక్కించండి.
7. Models ను పోల్చండి.
8. ఒక Candidate Model ను ఎంచుకోండి.
9. వేరుగా ఉంచిన Test Set పై Evaluate చేయండి.

### Final Comparison Table

| Model | Mean CV Accuracy | Standard Deviation |
|---|---:|---:|
| Logistic Regression | Calculate | Calculate |
| Decision Tree | Calculate | Calculate |
| Random Forest | Calculate | Calculate |
| KNN | Calculate | Calculate |

---

## ⚡ 25. Quick Revision Table

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Cross Validation | అనేక Train-Validation Evaluations |
| K-Fold | K Folds |
| 5-Fold | ఐదు Evaluations |
| Stratified K-Fold | Class Proportions కాపాడుతుంది |
| Repeated K-Fold | K-Fold ను మళ్లీ చేస్తుంది |
| LOOCV | ఒక్క Sample ను Validation చేస్తుంది |
| TimeSeriesSplit | కాలక్రమాన్ని కాపాడుతుంది |
| GroupKFold | Groups ను వేరుగా ఉంచుతుంది |
| Data Leakage | తెలియకూడని సమాచారం Training లోకి రావడం |
| Pipeline | Preprocessing Leakage ను నివారిస్తుంది |
| GridSearchCV | Hyperparameters ను CV తో పరిశీలిస్తుంది |

---

## 🧠 26. Memory Tricks

- 🔄 Cross Validation = అనేక Splits పరీక్షించడం.
- 5️⃣ K-Fold = ఐదు Rounds.
- ⚖️ Stratified = Class Ratio కాపాడటం.
- 🔁 Repeated K-Fold = Rounds మళ్లీ చేయడం.
- 👤 LOOCV = ఒక్క Sample ను బయట ఉంచడం.
- ⏳ TimeSeriesSplit = గతం ముందు, భవిష్యత్తు తర్వాత.
- 👥 GroupKFold = సంబంధిత Groups కలిపి ఉంచడం.
- 🛡️ Pipeline = Preprocessing Leakage నివారణ.
- 🎯 GridSearchCV = సరైన Parameters వెతకడం.

### ముఖ్యమైన Formula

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

- [ ] Cross Validation అర్థమైంది.
- [ ] Train-Test Split వివరించగలను.
- [ ] K-Fold అర్థమైంది.
- [ ] Mean CV Score లెక్కించగలను.
- [ ] Stratified K-Fold అర్థమైంది.
- [ ] Repeated K-Fold అర్థమైంది.
- [ ] LOOCV అర్థమైంది.
- [ ] TimeSeriesSplit అర్థమైంది.
- [ ] Data Leakage గుర్తించగలను.
- [ ] Pipeline ఉపయోగించగలను.
- [ ] cross_val_score Implement చేయగలను.
- [ ] GridSearchCV ఉపయోగించగలను.
- [ ] అనేక Models ను పోల్చగలను.

---

## 🎯 అధ్యాయం యొక్క చివరి సారాంశం

Cross Validation అనేది Machine Learning లో చాలా ముఖ్యమైన Evaluation Technique.

ఒకే Train-Test Split పై ఆధారపడకుండా అనేక Train-Validation Splits ఉపయోగించి Model పనితీరును పరిశీలిస్తుంది.

ముఖ్యమైన పద్ధతులు:

1. K-Fold Cross Validation.
2. Stratified K-Fold.
3. Repeated K-Fold.
4. Leave-One-Out Cross Validation.
5. Time Series Split.
6. Group K-Fold.

**ముఖ్యమైన నియమం:** Final Test Set ను వేరుగా ఉంచండి. Data Leakage జరగకుండా జాగ్రత్తపడండి.

**తదుపరి అధ్యాయం: Chapter 16 – Random Forest Implementation**

