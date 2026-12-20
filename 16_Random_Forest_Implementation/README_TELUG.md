

# 🌲 అధ్యాయం 16: Random Forest – Fundamentals and Implementation

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు:

- Ensemble Learning అంటే ఏమిటి?
- Random Forest అంటే ఏమిటి?
- Decision Tree మరియు Random Forest మధ్య తేడా.
- Bootstrap Sampling.
- Bagging.
- Random Forest ఎలా పనిచేస్తుంది?
- Feature Randomness.
- Classification లో Voting.
- Regression లో Averaging.
- ముఖ్యమైన Hyperparameters.
- Feature Importance.
- Random Forest Classification Implementation.
- Random Forest Regression Implementation.
- GridSearchCV తో Hyperparameter Tuning.

నేర్చుకుంటారు.

---

## 🧠 2. Ensemble Learning అంటే ఏమిటి?

**Ensemble Learning** అనేది అనేక Machine Learning Models ను కలిపి ఒక మెరుగైన Prediction పొందే పద్ధతి.

ఒకే Model పై ఆధారపడకుండా అనేక Models ను ఉపయోగిస్తుంది.

### 💡 సులభమైన ఉదాహరణ

ఒక కష్టమైన ప్రశ్నకు ఒక్క వ్యక్తిని సమాధానం అడిగారని అనుకుందాం.

ఇప్పుడు అదే ప్రశ్నను 10 మందిని అడిగి, ఎక్కువ మంది చెప్పిన సమాధానాన్ని ఎంచుకుంటే మరింత నమ్మదగిన సమాధానం రావచ్చు.

Ensemble Learning కూడా ఇలాంటి ఆలోచనతో పనిచేస్తుంది.

### Ensemble Learning రకాలు

| Method | అర్థం |
|---|---|
| Bagging | వేర్వేరు Samples పై అనేక Models Train చేయడం |
| Boosting | ముందు Model చేసిన తప్పులను తగ్గిస్తూ వరుసగా Models Train చేయడం |
| Stacking | మరో Model ఉపయోగించి Predictions ను కలపడం |

### ఉదాహరణలు

- Bagging: Random Forest.
- Boosting: AdaBoost, Gradient Boosting.
- Stacking: Stacking Classifier.

---

## 🌳 3. Random Forest అంటే ఏమిటి?

**Random Forest** అనేది అనేక Decision Trees ను కలిపి Prediction ఇచ్చే Supervised Machine Learning Algorithm.

ఇది ఉపయోగపడే సమస్యలు:

- Classification.
- Regression.

ప్రతి Tree అనేది Random గా ఎంపిక చేసిన Training Samples పై నేర్చుకుంటుంది. ప్రతి Split సమయంలో Random Feature Subset ను కూడా పరిశీలిస్తుంది.

చివరికి అన్ని Trees Predictions ను కలిపి Final Prediction ఇస్తుంది.

### సులభమైన నిర్వచనం

అనేక Randomized Decision Trees ను కలిపి స్థిరమైన మరియు మెరుగైన Prediction పొందే Ensemble Algorithm ను Random Forest అంటారు.

### ఉదాహరణ

ఒక Email Spam లేదా Not Spam అని Predict చేయాలి అనుకుందాం.

ఐదు Trees ఇచ్చిన Predictions:

| Tree | Prediction |
|---|---|
| Tree 1 | Spam |
| Tree 2 | Not Spam |
| Tree 3 | Spam |
| Tree 4 | Spam |
| Tree 5 | Not Spam |

Voting:

- Spam = 3 Votes.
- Not Spam = 2 Votes.

Final Prediction = **Spam**.

---

## 🆚 4. Decision Tree vs Random Forest

| Decision Tree | Random Forest |
|---|---|
| ఒక Tree ఉపయోగిస్తుంది | అనేక Trees ఉపయోగిస్తుంది |
| Visualize చేయడం సులభం | మొత్తం Forest ను అర్థం చేసుకోవడం కష్టం |
| Overfitting త్వరగా జరగవచ్చు | సాధారణంగా Overfitting తగ్గించడంలో సహాయపడుతుంది |
| సాధారణంగా వేగంగా Train అవుతుంది | ఎక్కువ Computation అవసరం |
| ఒక Tree Prediction ఇస్తుంది | అనేక Trees Predictions ను కలుపుతుంది |
| కొన్ని సందర్భాల్లో Variance ఎక్కువ | సాధారణంగా Variance తగ్గవచ్చు |

### గుర్తుంచుకోండి

- Decision Tree = ఒక నిర్ణయం తీసుకునే వ్యక్తి.
- Random Forest = అనేక మంది కలిసి నిర్ణయం తీసుకోవడం.

ప్రతి Dataset లో Random Forest తప్పనిసరిగా Decision Tree కంటే మెరుగ్గా పనిచేస్తుందని హామీ లేదు.

---

## ⚙️ 5. Random Forest ఎలా పనిచేస్తుంది?

Random Forest కొన్ని ముఖ్యమైన దశల్లో పనిచేస్తుంది.

### Step-by-Step Process

1. ముందుగా Original Training Dataset తీసుకుంటుంది.
2. అనేక Bootstrap Samples సృష్టిస్తుంది.
3. ప్రతి Sample పై ఒక Decision Tree Train చేస్తుంది.
4. ప్రతి Split సమయంలో Random Feature Subset ను పరిశీలిస్తుంది.
5. నిర్ణయించిన Stopping Rules ప్రకారం Trees ను నిర్మిస్తుంది.
6. అన్ని Trees Predictions ను సేకరిస్తుంది.
7. Voting లేదా Averaging ద్వారా Final Prediction ఇస్తుంది.

### Workflow

```text id="jvx8zs"
             Training Dataset
                    |
                    v
            Bootstrap Sampling
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Sample 1  Sample 2  Sample 3
          |         |         |
          v         v         v
        Tree 1    Tree 2    Tree 3
          |         |         |
          +---------+---------+
                    |
                    v
             Combine Predictions
                    |
                    v
               Final Output
```

---

## 🎲 6. Bootstrap Sampling అంటే ఏమిటి?

Bootstrap Sampling అనేది **With Replacement** పద్ధతిలో Random Samples ఎంపిక చేయడం.

### With Replacement అంటే ఏమిటి?

ఒకసారి ఎంపిక చేసిన Record మళ్లీ అదే Sample లో రావచ్చు.

కొన్ని Original Records ఎంపిక కాకపోవచ్చు.

### ఉదాహరణ

Original Dataset:

```text
A, B, C, D, E
```

Bootstrap Sample 1:

```text
A, B, B, D, E
```

Bootstrap Sample 2:

```text
A, C, C, C, E
```

ఇక్కడ గమనించండి:

- కొన్ని Records ఒకటి కంటే ఎక్కువసార్లు వచ్చాయి.
- కొన్ని Records ఎంపిక కాలేదు.
- ప్రతి Bootstrap Sample పరిమాణం Original Dataset అంతే ఉండవచ్చు.

### Bootstrap Sampling ఎందుకు ఉపయోగిస్తారు?

ప్రతి Tree కోసం వేర్వేరు Training Datasets సృష్టించడానికి ఉపయోగిస్తారు.

దీనివల్ల Trees మధ్య వైవిధ్యం ఏర్పడుతుంది.

---

## 📦 7. Bagging అంటే ఏమిటి?

Bagging పూర్తి పేరు **Bootstrap Aggregating**.

ఇది రెండు విషయాలను కలుపుతుంది.

1. Bootstrap: With Replacement పద్ధతిలో Random Samples సృష్టించడం.
2. Aggregating: అనేక Models Predictions ను కలపడం.

### Bagging Workflow

```text
Original Dataset
       |
       v
Bootstrap Samples
       |
   +---+---+
   |   |   |
  S1  S2  S3
   |   |   |
  M1  M2  M3
   |   |   |
   +---+---+
       |
       v
 Aggregate Predictions
       |
       v
   Final Prediction
```

### ముఖ్యమైన విషయం

Random Forest అనేది Bagging ఆధారంగా పనిచేసే Ensemble Algorithm. ఇందులో ప్రతి Split సమయంలో Random Feature Selection కూడా ఉంటుంది.

---

## 🎯 8. Feature Randomness అంటే ఏమిటి?

Random Forest ప్రతి Split సమయంలో అన్ని Features ను పరిశీలించదు.

దానికి బదులుగా Random గా ఎంపిక చేసిన కొన్ని Features ను మాత్రమే పరిశీలిస్తుంది.

### ఉదాహరణ

ఒక Dataset లో 4 Features ఉన్నాయని అనుకుందాం.

- Age.
- Salary.
- Experience.
- Education.

ఒక Tree ఒక Split కోసం వీటిలో Random గా ఎంపిక చేసిన రెండు Features ను మాత్రమే పరిశీలించవచ్చు.

మరొక Tree లేదా మరో Split వేరే Features ను పరిశీలించవచ్చు.

### Feature Randomness ఎందుకు ముఖ్యం?

- Trees మధ్య వైవిధ్యాన్ని పెంచుతుంది.
- ఒకే Feature పై ఎక్కువ ఆధారపడకుండా చేస్తుంది.
- Trees Predictions మధ్య Correlation తగ్గించవచ్చు.
- అనేక సందర్భాల్లో Generalization మెరుగుపరచడంలో సహాయపడుతుంది.

### ముఖ్యమైన Hyperparameter

`max_features`

ప్రతి Split కోసం ఎన్ని Features ను పరిశీలించాలో ఇది నియంత్రిస్తుంది.

---

## 🗳️ 9. Classification లో Voting

Classification కోసం Random Forest అన్ని Trees Predictions ను Voting ద్వారా కలుపుతుంది.

### ఉదాహరణ

ఐదు Trees ఉన్నాయని అనుకుందాం.

| Tree | Prediction |
|---|---|
| Tree 1 | Cat |
| Tree 2 | Dog |
| Tree 3 | Cat |
| Tree 4 | Cat |
| Tree 5 | Dog |

Votes:

- Cat = 3.
- Dog = 2.

Final Prediction = Cat.

### Majority Voting

$$
Final\ Prediction =
Mode(Tree_1, Tree_2, ..., Tree_n)
$$

ఎక్కువ Votes వచ్చిన Class ను Final Prediction గా ఎంచుకుంటారు.

### Class Probabilities

Random Forest ప్రతి Tree ఇచ్చిన Class Probabilities ను Average చేసి కూడా Probability అంచనా ఇవ్వగలదు.

---

## 📊 10. Regression లో Averaging

Regression కోసం Random Forest అన్ని Trees Numerical Predictions ను Average చేస్తుంది.

### ఉదాహరణ

ఐదు Trees ఇచ్చిన House Price Predictions:

| Tree | Predicted Price |
|---|---:|
| Tree 1 | ₹40 లక్షలు |
| Tree 2 | ₹42 లక్షలు |
| Tree 3 | ₹45 లక్షలు |
| Tree 4 | ₹43 లక్షలు |
| Tree 5 | ₹50 లక్షలు |

### Formula

$$
Final\ Prediction =
\frac{\sum_{i=1}^{n} Prediction_i}{n}
$$

### Calculation

$$
Final =
\frac{40+42+45+43+50}{5}
$$

$$
Final = 44
$$

Final Prediction = **₹44 లక్షలు**.

---

## 🎛️ 11. ముఖ్యమైన Random Forest Hyperparameters

| Hyperparameter | అర్థం |
|---|---|
| `n_estimators` | మొత్తం Trees సంఖ్య |
| `criterion` | Split Quality కొలమానం |
| `max_depth` | ప్రతి Tree గరిష్ఠ లోతు |
| `min_samples_split` | Split చేయడానికి కావలసిన కనీస Samples |
| `min_samples_leaf` | Leaf లో ఉండాల్సిన కనీస Samples |
| `max_features` | ప్రతి Split లో పరిశీలించే Features |
| `bootstrap` | Bootstrap Samples ఉపయోగించాలా లేదా |
| `max_samples` | ప్రతి Tree కోసం Samples సంఖ్య లేదా నిష్పత్తి |
| `max_leaf_nodes` | ప్రతి Tree లో గరిష్ఠ Leaf Nodes |
| `random_state` | Randomness ను నియంత్రిస్తుంది |
| `n_jobs` | Parallel Jobs సంఖ్య |
| `oob_score` | Out-of-Bag Score లెక్కించాలా లేదా |

### Example

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    max_depth=5,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
```

### ముఖ్యమైన Parameters వివరణ

**1. n_estimators**

ఎన్ని Trees నిర్మించాలో నిర్ణయిస్తుంది.

- 10 Trees = చిన్న Forest.
- 100 Trees = పెద్ద Forest.
- ఎక్కువ Trees వల్ల Stability మెరుగుపడవచ్చు, కానీ Computation కూడా పెరుగుతుంది.

**2. max_depth**

ప్రతి Tree గరిష్ఠ లోతును నియంత్రిస్తుంది.

**3. max_features**

ప్రతి Split సమయంలో ఎన్ని Features ను పరిశీలించాలో నిర్ణయిస్తుంది.

**4. bootstrap**

`True` అయితే ప్రతి Tree కోసం Bootstrap Sample ఉపయోగిస్తుంది.

**5. n_jobs**

Parallel Processing ను నియంత్రిస్తుంది.

`n_jobs=-1` అంటే Environment లో అందుబాటులో ఉన్న అన్ని Processors ను ఉపయోగించడానికి ప్రయత్నిస్తుంది.

---

## 🧪 12. Out-of-Bag (OOB) Evaluation అంటే ఏమిటి?

Bootstrap Sampling ఉపయోగించినప్పుడు కొన్ని Original Training Samples ఒక నిర్దిష్ట Tree కోసం ఎంపిక కావు.

ఆ Samples ను ఆ Tree కోసం Out-of-Bag Samples అంటారు.

ఆ Tree ఈ Samples పై Prediction చేయగలదు.

ఒక Sample ఏ Trees కు Out-of-Bag గా ఉందో, ఆ Trees Predictions ను కలిపి OOB Performance అంచనా వేయవచ్చు.

### ఉదాహరణ

Original Dataset:

```text
A, B, C, D, E, F
```

Bootstrap Sample:

```text
A, B, B, D, E, E
```

Out-of-Bag Samples:

```text
C, F
```

### OOB Score Enable చేయడం

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    bootstrap=True,
    oob_score=True,
    random_state=42
)
```

Model Train చేసిన తర్వాత:

```python
model.fit(X_train, y_train)

print("OOB Score:", model.oob_score_)
```

**గమనిక:** Bootstrap Sampling Enable చేసినప్పుడు OOB Evaluation అందుబాటులో ఉంటుంది. ఇది ఒక Performance Estimate మాత్రమే; Final Independent Test Set కు ప్రత్యామ్నాయం కాదు.

---

## 📊 13. Feature Importance

Random Forest లో Features ఎంతవరకు Impurity తగ్గించాయో ఒక అంచనాను ఇవ్వగలదు.

### Example

```python
importance = model.feature_importances_

for feature, score in zip(iris.feature_names, importance):

    print(feature, ":", score)
```

### Visualization

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.bar(
    iris.feature_names,
    model.feature_importances_
)

plt.xticks(rotation=45)

plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.show()
```

### ముఖ్యమైన హెచ్చరిక

Impurity-based Feature Importance:

- ఒక Feature కారణమని నిరూపించదు.
- ఎక్కువ Cardinality ఉన్న Features కు Bias ఉండవచ్చు.
- Correlated Features మధ్య Importance విభజించబడవచ్చు.

Feature Contribution ను పరిశీలించడానికి Permutation Importance కూడా ఉపయోగపడుతుంది.

---

## 💻 14. Practical Implementation – Random Forest Classification

ఈ ఉదాహరణలో Iris Dataset ఉపయోగిస్తాము.

### Step 1: Import Libraries

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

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

print("Classes:", iris.target_names)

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

### Step 4: Create Random Forest Model

```python
model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    max_depth=5,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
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

### Step 8: Predict a New Sample

```python
new_sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_sample)

print("Predicted Class:", iris.target_names[prediction[0]])
```

### Step 9: Predict Class Probabilities

```python
probabilities = model.predict_proba(new_sample)

print("Class Probabilities:", probabilities)
```

---

## 💻 15. Practical Implementation – Random Forest Regression

ఇక్కడ ఒక Synthetic Regression Dataset ఉపయోగిస్తాము.

```python
from sklearn.datasets import make_regression

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error, r2_score

# Create dataset
X, y = make_regression(
    n_samples=200,
    n_features=4,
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
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MSE:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))
```

### గుర్తుంచుకోండి

- `RandomForestClassifier` Categories ను Predict చేస్తుంది.
- `RandomForestRegressor` Numerical Values ను Predict చేస్తుంది.

---

## 🔬 16. n_estimators తో Experiment

Trees సంఖ్య Model Performance పై ఎలాంటి ప్రభావం చూపుతుందో పరిశీలించండి.

```python
from sklearn.ensemble import RandomForestClassifier

for n in [10, 50, 100, 200]:

    model = RandomForestClassifier(
        n_estimators=n,
        random_state=42
    )

    model.fit(X_train, y_train)

    print(
        "Trees:", n,
        "Train Score:", model.score(X_train, y_train),
        "Test Score:", model.score(X_test, y_test)
    )
```

ఈ Experiment కోసం Classification Dataset ఉపయోగించాలి. Iris Dataset ఉపయోగిస్తే Experiment ప్రారంభించే ముందు Iris Data తో `X_train`, `X_test`, `y_train`, `y_test` మళ్లీ సృష్టించండి.

### ఏమి గమనించాలి?

- ఎక్కువ Trees వల్ల Predictions స్థిరంగా మారవచ్చు.
- ఎక్కువ Trees కు ఎక్కువ Computation అవసరం.
- Trees సంఖ్య పెరిగిందని Test Accuracy తప్పనిసరిగా పెరగదు.
- Tree Depth మరియు Feature Selection కూడా ముఖ్యం.

---

## 🎛️ 17. GridSearchCV తో Hyperparameter Tuning

```python
from sklearn.datasets import load_iris

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

iris = load_iris()

X = iris.data
y = iris.target

model = RandomForestClassifier(
    random_state=42
)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7, None],
    "max_features": ["sqrt", "log2"],
    "min_samples_split": [2, 5]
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

Hyperparameters ఎంచుకున్న తర్వాత Final Evaluation కోసం వేరుగా ఉంచిన Test Set ను ఉపయోగించాలి.

---

## 🆚 18. Bagging vs Boosting vs Random Forest

| Concept | Bagging | Boosting | Random Forest |
|---|---|---|---|
| Training | స్వతంత్రంగా లేదా Parallel గా | వరుసగా | Trees స్వతంత్రంగా Train అవుతాయి |
| ముఖ్యమైన ఆలోచన | Variance తగ్గించడం | గత తప్పులను మెరుగుపరచడం | Bagging + Feature Randomness |
| Sampling | సాధారణంగా Bootstrap | Algorithm పై ఆధారపడి ఉంటుంది | సాధారణంగా Bootstrap |
| Model | అనేక Base Models | వరుసగా Weak Learners | అనేక Decision Trees |
| ఉదాహరణ | Bagging Classifier | AdaBoost | RandomForestClassifier |

**గుర్తుంచుకోండి:** Random Forest అనేది అదనపు Random Feature Selection కలిగిన ప్రత్యేకమైన Bagging Ensemble.

---

## ⭐ 19. Random Forest Advantages

1. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
2. అనేక Decision Trees ను కలుపుతుంది.
3. ఒకే Decision Tree తో పోలిస్తే Variance తగ్గించవచ్చు.
4. Non-linear Patterns ను నేర్చుకోగలదు.
5. సాధారణ Tree-based Workflow లో Feature Scaling అవసరం ఉండదు.
6. Feature Importance ను అంచనా వేయగలదు.
7. OOB Evaluation ఉపయోగించవచ్చు.
8. Tabular Datasets పై చాలా సందర్భాల్లో బాగా పనిచేస్తుంది.

## ⚠️ 20. Random Forest Disadvantages

1. ఒక Decision Tree కంటే ఎక్కువ Memory అవసరం.
2. Training కు ఎక్కువ సమయం పట్టవచ్చు.
3. ఒకే Tree తో పోలిస్తే అర్థం చేసుకోవడం కష్టం.
4. Feature Importance లో Bias ఉండవచ్చు.
5. పెద్ద Forest వల్ల Prediction Time పెరగవచ్చు.
6. ప్రతి Dataset కు ఇదే ఉత్తమ Model కాదు.

---

## ❌ 21. సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన పద్ధతి |
|---|---|
| Random Forest ఒకే Tree అనుకోవడం | ఇది అనేక Trees ను కలుపుతుంది |
| ఎక్కువ Trees ఎప్పుడూ Accuracy పెంచుతాయని అనుకోవడం | Validation Scores పోల్చాలి |
| Data Split చేయడం మర్చిపోవడం | Evaluation Data ను వేరుగా ఉంచాలి |
| Class Imbalance పట్టించుకోకపోవడం | సరైన Metrics మరియు Stratified Split ఉపయోగించాలి |
| Feature Importance ను Causation అనుకోవడం | Importance అనేది కారణం కాదు |
| Training Accuracy మాత్రమే చూడడం | Unseen Data పై Evaluate చేయాలి |
| Validation కు ముందు మొత్తం Data Scaling చేయడం | అవసరమైతే Pipeline ఉపయోగించాలి |

---

## 🎤 22. Interview Questions and Answers

**Q1. Random Forest అంటే ఏమిటి?**

అనేక Randomized Decision Trees ను కలిపి Prediction ఇచ్చే Ensemble Algorithm.

**Q2. Ensemble Learning అంటే ఏమిటి?**

అనేక Models ను కలిపి ఒక Final Prediction పొందడం.

**Q3. Bagging అంటే ఏమిటి?**

Bootstrap Samples పై Models Train చేసి వాటి Predictions ను కలపడం.

**Q4. Bootstrap Sampling అంటే ఏమిటి?**

With Replacement పద్ధతిలో Random Samples ఎంపిక చేయడం.

**Q5. Feature Randomness అంటే ఏమిటి?**

Split కోసం Random Feature Subset ను ఎంపిక చేయడం.

**Q6. Random Forest Classification ఎలా చేస్తుంది?**

Voting ద్వారా Trees Predictions ను కలుపుతుంది.

**Q7. Random Forest Regression ఎలా చేస్తుంది?**

సాధారణంగా Trees Predictions ను Average చేస్తుంది.

**Q8. `n_estimators` అంటే ఏమిటి?**

Forest లో ఉండే Trees సంఖ్య.

**Q9. OOB Score అంటే ఏమిటి?**

ఒక Tree కోసం Bootstrap Sample లో ఎంపిక కాని Samples ఆధారంగా లెక్కించే Evaluation Estimate.

**Q10. Random Forest కు Feature Scaling అవసరమా?**

సాధారణంగా అవసరం లేదు. ఎందుకంటే Tree Splits Feature Thresholds పై ఆధారపడతాయి.

**Q11. Decision Tree మరియు Random Forest మధ్య తేడా ఏమిటి?**

Decision Tree ఒక Tree ను ఉపయోగిస్తుంది. Random Forest అనేక Trees ను కలుపుతుంది.

**Q12. `max_features` అంటే ఏమిటి?**

ఒక Split కోసం పరిశీలించే Features సంఖ్య లేదా నిష్పత్తి.

---

## 🏋️ 23. Practice Exercises

### Beginner Level

1. Ensemble Learning నిర్వచించండి.
2. Random Forest అంటే ఏమిటి?
3. Bagging వివరించండి.
4. Bootstrap Sampling అంటే ఏమిటి?
5. Feature Randomness వివరించండి.

### Intermediate Level

6. Voting వివరించండి.
7. Averaging వివరించండి.
8. OOB Score అంటే ఏమిటి?
9. `n_estimators` అంటే ఏమిటి?
10. Decision Tree మరియు Random Forest పోల్చండి.

### Practical Level

11. RandomForestClassifier Implement చేయండి.
12. RandomForestRegressor Implement చేయండి.
13. `n_estimators` మార్చండి.
14. వివిధ `max_depth` విలువలను పోల్చండి.
15. Hyperparameter Tuning కోసం GridSearchCV ఉపయోగించండి.

---

## 🚀 24. Mini Project – Student Performance Prediction

### లక్ష్యం

Random Forest ఉపయోగించి విద్యార్థి ఫలితాలను Predict చేయాలి.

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

1. Pandas DataFrame Create చేయండి.
2. Features మరియు Target వేరు చేయండి.
3. Dataset ను Split చేయండి.
4. RandomForestClassifier Create చేయండి.
5. Model Train చేయండి.
6. Student Results Predict చేయండి.
7. Accuracy లెక్కించండి.
8. Confusion Matrix రూపొందించండి.
9. Feature Importance చూపించండి.
10. Decision Tree మరియు Random Forest ను పోల్చండి.

---

## ⚡ 25. Quick Revision Table

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Ensemble Learning | అనేక Models ను కలపడం |
| Random Forest | అనేక Decision Trees |
| Bagging | Bootstrap Aggregating |
| Bootstrap | With Replacement Sampling |
| Feature Randomness | Random Feature Subset |
| Voting | Classification |
| Averaging | Regression |
| n_estimators | Trees సంఖ్య |
| max_depth | Tree లోతు |
| max_features | ప్రతి Split లో పరిశీలించే Features |
| OOB | Out-of-Bag Evaluation |
| Feature Importance | Feature Contribution అంచనా |

---

## 🧠 26. Memory Tricks

- 🌳 Decision Tree = ఒక Tree.
- 🌲 Random Forest = అనేక Trees.
- 🎲 Bootstrap = With Replacement Random Sampling.
- 📦 Bagging = Bootstrap + Aggregation.
- 🎯 Feature Randomness = Random Feature Selection.
- 🗳️ Voting = Classification.
- ➗ Averaging = Regression.
- 🔢 n_estimators = Trees సంఖ్య.
- 🛡️ OOB = ఒక Tree కోసం ఎంపిక కాని Samples.

### One-Line Revision

**Random Forest = Bootstrap Sampling + Multiple Decision Trees + Random Feature Selection + Aggregated Predictions.**

---

## 🔗 27. Official Learning Resources

- [Scikit-learn Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html)
- [RandomForestClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [RandomForestRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)

---

## ✅ 28. Self-Assessment Checklist

- [ ] Ensemble Learning అర్థమైంది.
- [ ] Random Forest అర్థమైంది.
- [ ] Bagging వివరించగలను.
- [ ] Bootstrap Sampling అర్థమైంది.
- [ ] Feature Randomness అర్థమైంది.
- [ ] Voting మరియు Averaging అర్థమయ్యాయి.
- [ ] ముఖ్యమైన Hyperparameters తెలుసు.
- [ ] OOB Score అర్థమైంది.
- [ ] RandomForestClassifier Implement చేయగలను.
- [ ] RandomForestRegressor Implement చేయగలను.
- [ ] GridSearchCV ఉపయోగించగలను.
- [ ] Decision Tree మరియు Random Forest ను పోల్చగలను.

---

## 🎯 అధ్యాయం యొక్క చివరి సారాంశం

Random Forest అనేది అనేక Decision Trees ను కలిపి Prediction ఇచ్చే Ensemble Learning Algorithm.

ఇది Bootstrap Sampling ఉపయోగించి వేర్వేరు Training Samples ను సృష్టిస్తుంది. Random Feature Selection ద్వారా Trees మధ్య వైవిధ్యాన్ని పెంచుతుంది.

Classification లో Voting ఉపయోగిస్తుంది.

Regression లో సాధారణంగా Numerical Predictions ను Average చేస్తుంది.

**తదుపరి అధ్యాయం: Chapter 17 – Support Vector Machine (SVM)**

