# 🌳 అధ్యాయం 13: Decision Tree – Fundamentals

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యే సమయానికి మీరు ఈ విషయాలను అర్థం చేసుకోగలగాలి:

- Decision Tree అంటే ఏమిటి?
- Decision Tree ఎలా Prediction ఇస్తుంది?
- Root Node, Decision Node, Leaf Node మరియు Branch అంటే ఏమిటి?
- Classification Tree మరియు Regression Tree మధ్య తేడా.
- Entropy మరియు Information Gain.
- Gini Impurity.
- Decision Tree ఉత్తమమైన Feature ను ఎలా ఎంచుకుంటుంది?
- Overfitting మరియు Underfitting.
- Decision Tree Hyperparameters.
- Scikit-learn ఉపయోగించి Decision Tree తయారు చేయడం.

---

## 🧠 2. Decision Tree అంటే ఏమిటి?

**Decision Tree అనేది Data నుండి కొన్ని Decision Rules నేర్చుకొని, వాటి ఆధారంగా Prediction ఇచ్చే Supervised Machine Learning Algorithm.**

ఇది Flowchart లాగా కనిపిస్తుంది.

ఇది Input Features గురించి ప్రశ్నలు అడుగుతుంది. వాటి సమాధానాల ఆధారంగా Branch లలో ప్రయాణించి చివరకు Prediction ఇస్తుంది.

### 🌦️ నిజ జీవిత ఉదాహరణ

మీరు క్రికెట్ ఆడాలా వద్దా అని నిర్ణయించుకోవాలని అనుకుందాం.

మీరు కొన్ని ప్రశ్నలు అడుగుతారు:

1. వాతావరణం ఎండగా ఉందా?
2. ఉష్ణోగ్రత అనుకూలంగా ఉందా?
3. వర్షం పడుతోందా?

సమాధానాలను బట్టి క్రికెట్ ఆడాలా వద్దా అని నిర్ణయిస్తారు.

Decision Tree కూడా ఇదే విధంగా పనిచేస్తుంది.

### 📖 నిర్వచనం

Decision Tree అనేది Tree ఆకారంలో ఉండే Model.

ఇందులో:

- Internal Nodes అనేవి Feature Tests ను సూచిస్తాయి.
- Branches అనేవి ప్రశ్నలకు వచ్చే ఫలితాలను సూచిస్తాయి.
- Leaf Nodes అనేవి చివరి Prediction ను సూచిస్తాయి.

### ⭐ ముఖ్యమైన విషయాలు

- Decision Tree ఒక Supervised Learning Algorithm.
- Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
- Nonlinear Patterns ను నేర్చుకోగలదు.
- అర్థం చేసుకోవడం మరియు Visualize చేయడం సులభం.
- సాధారణ Numerical Features కోసం Feature Scaling తప్పనిసరి కాదు.

---

## 🌳 3. Decision Tree Structure

Decision Tree లో ఐదు ముఖ్యమైన భాగాలు ఉంటాయి.

### 3.1 Root Node

**Root Node అనేది Decision Tree లో మొదటి మరియు పైభాగంలో ఉండే Node.**

ఇది మొదటగా ఎంచుకున్న Feature లేదా Condition ను సూచిస్తుంది.

### 3.2 Decision Node

Decision Node అనేది Data ను విభజించడానికి ఒక ప్రశ్న లేదా Condition ను కలిగి ఉంటుంది.

ఉదాహరణ:

```text
Is Temperature > 30?
```

### 3.3 Branch

Branch అనేది ఒక Decision కు వచ్చే ఫలితాన్ని సూచిస్తుంది.

ఉదాహరణ:

- Yes
- No

### 3.4 Leaf Node

Leaf Node అనేది చివరి Node. ఇది Final Prediction ఇస్తుంది.

### 3.5 Parent మరియు Child Nodes

- Parent Node: మరో Node ను సృష్టించే ముందు ఉన్న Node.
- Child Node: Parent Node నుండి ఏర్పడిన తదుపరి Node.

### 📊 Decision Tree Structure

```text
                 Weather
                (Root Node)
                    |
             Is it Sunny?
               /       \
             Yes        No
             /           \
        Humidity       Windy?
       (Decision)       /   \
        /    \         Yes   No
      High   Low        |     |
       |      |       Play   Play
      No     Play
      Play
    (Leaf)  (Leaf)
```

### 🧠 గుర్తుంచుకోండి

| Component | అర్థం |
|---|---|
| Root Node | ప్రారంభ స్థానం |
| Decision Node | ప్రశ్న అడిగే Node |
| Branch | సమాధానం లేదా మార్గం |
| Leaf Node | చివరి Prediction |
| Parent Node | ముందు ఉన్న Node |
| Child Node | తరువాత ఏర్పడే Node |

---

## ⚙️ 4. Decision Tree ఎలా పనిచేస్తుంది?

Decision Tree ఈ క్రింది దశలను అనుసరిస్తుంది.

1. మొత్తం Training Dataset ను తీసుకుంటుంది.
2. అందుబాటులో ఉన్న Features ను పరిశీలిస్తుంది.
3. వివిధ Splits నాణ్యతను లెక్కిస్తుంది.
4. ఎంచుకున్న Criterion ఆధారంగా ఉత్తమ Split ను ఎంపిక చేస్తుంది.
5. Dataset ను Child Nodes గా విభజిస్తుంది.
6. ఇదే ప్రక్రియను మళ్లీ కొనసాగిస్తుంది.
7. Stopping Condition వచ్చినప్పుడు ఆపుతుంది.
8. ప్రతి Leaf Node కు Prediction కేటాయిస్తుంది.

### 🔄 Workflow

```text
        Training Dataset
                |
                v
       Select Best Feature
                |
                v
          Split Data
                |
                v
        Create Child Nodes
                |
                v
       Repeat Splitting
                |
                v
         Stopping Rule
                |
                v
          Leaf Nodes
                |
                v
           Prediction
```

### 🎯 ఉదాహరణ: క్రికెట్ ఆడాలా?

ఈ Dataset ను పరిశీలించండి.

| Weather | Temperature | Play Cricket |
|---|---|---|
| Sunny | Hot | No |
| Sunny | Cool | Yes |
| Rainy | Hot | No |
| Rainy | Cool | Yes |
| Cloudy | Cool | Yes |
| Cloudy | Hot | No |

Decision Tree లో Weather మరియు Temperature Features ఉపయోగించి Prediction ఇవ్వడానికి ఉపయోగకరమైన ప్రశ్నలను గుర్తిస్తారు.

ఉదాహరణ:

```text
        Temperature
          /     \
        Hot     Cool
         |        |
        No       Yes
```

ఈ సరళమైన ఉదాహరణలో Temperature ఆధారంగా ఇచ్చిన అన్ని Rows ను సరిగ్గా వేరు చేయవచ్చు.

---

## 🧠 5. Decision Tree రకాలు

Prediction Task ఆధారంగా రెండు ముఖ్యమైన రకాలు ఉన్నాయి.

### 5.1 Classification Tree

Classification Tree అనేది ఒక Category లేదా Class ను Prediction చేస్తుంది.

ఉదాహరణలు:

- Spam లేదా Not Spam.
- Yes లేదా No.
- Apple లేదా Orange.
- Customer Churn లేదా No Churn.

Python Class:

```python
DecisionTreeClassifier()
```

### 5.2 Regression Tree

Regression Tree అనేది ఒక Numerical Value ను Prediction చేస్తుంది.

ఉదాహరణలు:

- House Price.
- Salary.
- Sales Amount.
- Temperature.

Python Class:

```python
DecisionTreeRegressor()
```

### 📊 Classification మరియు Regression మధ్య తేడా

| Classification Tree | Regression Tree |
|---|---|
| Categories ను Prediction చేస్తుంది | Numerical Values ను Prediction చేస్తుంది |
| Class Impurity Criteria ఉపయోగిస్తుంది | Numerical Error Criteria ఉపయోగిస్తుంది |
| ఉదాహరణ: Spam Detection | ఉదాహరణ: House Price |
| `DecisionTreeClassifier` | `DecisionTreeRegressor` |

---

## 📐 6. Entropy అంటే ఏమిటి?

**Entropy అనేది ఒక Dataset లో ఉన్న అనిశ్చితి లేదా కలగలుపును కొలిచే ప్రమాణం.**

సులభంగా చెప్పాలంటే:

ఒక Node లో Classes ఎంతవరకు కలిసిపోయి ఉన్నాయో Entropy తెలియజేస్తుంది.

- Entropy = 0 → పూర్తిగా ఒకే Class ఉంటుంది.
- ఎక్కువ Entropy → ఎక్కువ అనిశ్చితి.
- రెండు Classes సమానంగా ఉన్నప్పుడు Binary Classification లో గరిష్ట Entropy = 1.

### 📐 Entropy Formula

\[
H(S)=-\sum_{i=1}^{c}p_i\log_2(p_i)
\]

ఇక్కడ:

- H(S) = Dataset Entropy.
- c = Classes సంఖ్య.
- \(p_i\) = i వ Class యొక్క నిష్పత్తి.

### 🔢 ఉదాహరణ 1: Pure Dataset

అనుకుందాం:

- Yes = 10
- No = 0

\[
p(Yes)=1
\]

\[
p(No)=0
\]

\[
H(S)=-(1\log_2 1+0\log_2 0)
\]

\[
\boxed{H(S)=0}
\]

ఒక Node పూర్తిగా ఒకే Class తో ఉంటే Entropy సున్నా అవుతుంది.

### 🔢 ఉదాహరణ 2: Mixed Dataset

అనుకుందాం:

- Yes = 5
- No = 5

\[
p(Yes)=0.5
\]

\[
p(No)=0.5
\]

\[
H(S)=-[0.5\log_2(0.5)+0.5\log_2(0.5)]
\]

మనకు తెలుసు:

\[
\log_2(0.5)=-1
\]

కాబట్టి:

\[
H(S)=-[0.5(-1)+0.5(-1)]
\]

\[
\boxed{H(S)=1}
\]

### 💡 గుర్తుంచుకునే చిట్కా

- Pure Data → Entropy = 0.
- రెండు Classes సమానంగా ఉంటే → Entropy = 1.
- Data ఎక్కువగా కలిసిపోయి ఉంటే → Uncertainty ఎక్కువ.

**గమనిక:** Formula లో \(0\log_2(0)\) విలువను 0 గా పరిగణిస్తారు.

---

## 📊 7. Gini Impurity అంటే ఏమిటి?

**Gini Impurity అనేది ఒక Node లోని Class Distribution ఆధారంగా యాదృచ్ఛికంగా ఎంచుకున్న Sample ను తప్పుగా Classify చేసే సంభావ్యతను కొలిచే ప్రమాణం.**

### 📐 Gini Formula

\[
Gini(S)=1-\sum_{i=1}^{c}p_i^2
\]

ఇక్కడ:

- c = Classes సంఖ్య.
- \(p_i\) = ప్రతి Class యొక్క నిష్పత్తి.

### 🔢 ఉదాహరణ 1: Pure Dataset

అనుకుందాం:

- Yes = 10
- No = 0

\[
p(Yes)=1,\quad p(No)=0
\]

\[
Gini=1-(1^2+0^2)
\]

\[
\boxed{Gini=0}
\]

### 🔢 ఉదాహరణ 2: Mixed Dataset

అనుకుందాం:

- Yes = 5
- No = 5

\[
p(Yes)=0.5,\quad p(No)=0.5
\]

\[
Gini=1-(0.5^2+0.5^2)
\]

\[
=1-(0.25+0.25)
\]

\[
\boxed{Gini=0.5}
\]

### 📊 Entropy మరియు Gini Impurity మధ్య తేడా

| Entropy | Gini Impurity |
|---|---|
| Logarithms ఉపయోగిస్తుంది | Squared Probabilities ఉపయోగిస్తుంది |
| Formula: \(-\sum p_i\log_2 p_i\) | Formula: \(1-\sum p_i^2\) |
| Pure Node = 0 | Pure Node = 0 |
| Binary Maximum = 1 | Binary Maximum = 0.5 |
| కొంత ఎక్కువ Computation ఉండవచ్చు | సాధారణంగా గణించడం సులభం |

### ⭐ ముఖ్యమైన విషయం

రెండూ Classification Splits ను అంచనా వేయడానికి ఉపయోగించే Impurity Measures.

Impurity తక్కువగా ఉంటే Node మరింత Pure గా ఉన్నట్లు అర్థం.

---

## 🎯 8. Information Gain అంటే ఏమిటి?

**ఒక Feature ఉపయోగించి Dataset ను విభజించిన తర్వాత అనిశ్చితి ఎంత తగ్గిందో కొలిచేదే Information Gain.**

మంచి Split అనేది Parent Node కంటే ఎక్కువ Pure గా ఉండే Child Nodes ను సృష్టిస్తుంది.

### 📐 Information Gain Formula

\[
IG=H(Parent)-H(Children)
\]

మరింత ఖచ్చితమైన Formula:

\[
IG=H(S)-\sum_{j=1}^{m}\frac{|S_j|}{|S|}H(S_j)
\]

ఇక్కడ:

- H(S) = Parent Entropy.
- \(S_j\) = j వ Child Subset.
- \(|S_j|/|S|\) = Child లో ఉన్న Samples నిష్పత్తి.
- m = Child Nodes సంఖ్య.

### 🔢 Manual Calculation

Parent Node లో:

- Yes = 5
- No = 5

Parent Entropy:

\[
H(Parent)=1
\]

Split చేసిన తర్వాత:

**Child 1:**

- Yes = 4
- No = 1

\[
H(Child1)=
-[0.8\log_2(0.8)+0.2\log_2(0.2)]
\]

\[
H(Child1)\approx0.722
\]

**Child 2:**

- Yes = 1
- No = 4

\[
H(Child2)\approx0.722
\]

ప్రతి Child లో 5 Samples ఉన్నాయి.

Weighted Child Entropy:

\[
H(Children)=
\frac{5}{10}(0.722)+\frac{5}{10}(0.722)
\]

\[
H(Children)=0.722
\]

Information Gain:

\[
IG=1-0.722
\]

\[
\boxed{IG=0.278}
\]

### 💡 అర్థం ఏమిటి?

ఈ Split వల్ల Entropy సుమారుగా 0.278 తగ్గింది.

**సాధారణంగా ఎక్కువ Information Gain ఉన్న Split మెరుగైనదిగా పరిగణించబడుతుంది.**

---

## 🧠 9. Decision Tree ఉత్తమమైన Feature ను ఎలా ఎంచుకుంటుంది?

మన దగ్గర అనేక Features ఉన్నాయని అనుకుందాం:

- Weather.
- Temperature.
- Humidity.
- Wind.

Algorithm ఈ Features పై వచ్చే Splits ను పరిశీలిస్తుంది.

అందుకోసం ఈ Criteria ఉపయోగించవచ్చు:

- Entropy మరియు Information Gain.
- Gini Impurity.

తర్వాత ఎంచుకున్న Criterion ప్రకారం ఎక్కువ ప్రయోజనం ఇచ్చే Split ను ఎంపిక చేస్తుంది.

### 📊 ఉదాహరణ

| Feature | Information Gain |
|---|---:|
| Weather | 0.30 |
| Temperature | 0.12 |
| Humidity | 0.25 |
| Wind | 0.08 |

అత్యధిక Information Gain:

\[
\boxed{Weather=0.30}
\]

అందువల్ల ఈ Split కోసం Weather Feature ను ఎంచుకుంటుంది.

**ముఖ్యమైన విషయం:** ఇది సరళమైన ఉదాహరణ మాత్రమే. నిజమైన Tree నిర్మాణం Candidate Thresholds, Feature Values, Stopping Rules మరియు ఎంచుకున్న Criterion పై ఆధారపడి ఉంటుంది.

---

## ⚙️ 10. Decision Tree ముఖ్యమైన Hyperparameters

Hyperparameters అనేవి Tree ఎలా పెరగాలో నియంత్రిస్తాయి.

| Hyperparameter | అర్థం |
|---|---|
| `criterion` | Split నాణ్యతను కొలుస్తుంది. |
| `max_depth` | Tree యొక్క గరిష్ట లోతు. |
| `min_samples_split` | ఒక Node ను Split చేయడానికి అవసరమైన కనీస Samples. |
| `min_samples_leaf` | ప్రతి Leaf లో ఉండాల్సిన కనీస Samples. |
| `max_features` | Best Split కోసం పరిశీలించే Features సంఖ్య. |
| `max_leaf_nodes` | గరిష్ట Leaf Nodes సంఖ్య. |
| `random_state` | వర్తించే సందర్భాల్లో Randomness ను నియంత్రిస్తుంది. |

### ఉదాహరణ

```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)
```

### 📖 ముఖ్యమైన Parameters

**max_depth**

Tree ఎన్ని Levels వరకు పెరగవచ్చో నియంత్రిస్తుంది.

- తక్కువ Depth → సరళమైన Tree.
- ఎక్కువ Depth → క్లిష్టమైన Tree.

**min_samples_split**

ఒక Internal Node ను Split చేయడానికి అవసరమైన కనీస Samples సంఖ్యను నియంత్రిస్తుంది.

**min_samples_leaf**

ఒక Leaf లో ఉండాల్సిన కనీస Samples సంఖ్యను నియంత్రిస్తుంది.

**criterion**

Scikit-learn Classification Trees లో సాధారణంగా ఉపయోగించే Criteria:

- `"gini"`
- `"entropy"`
- `"log_loss"`

Regression Trees లో సాధారణంగా ఉపయోగించే Criteria:

- `"squared_error"`
- `"friedman_mse"`
- `"absolute_error"`
- `"poisson"`

---

## ⚠️ 11. Decision Tree లో Overfitting మరియు Underfitting

### 11.1 Overfitting

Decision Tree Training Data లోని Patterns తో పాటు Noise ను కూడా ఎక్కువగా నేర్చుకున్నప్పుడు Overfitting వస్తుంది.

లక్షణాలు:

- Training Accuracy చాలా ఎక్కువగా ఉంటుంది.
- Test Accuracy తక్కువగా ఉంటుంది.
- Tree అవసరానికి మించి క్లిష్టంగా మారుతుంది.

ఉదాహరణ:

```python
DecisionTreeClassifier(
    max_depth=None,
    random_state=42
)
```

Depth పరిమితి లేకుండా Tree చాలా లోతుగా పెరిగే అవకాశం ఉంటుంది.

### 11.2 Underfitting

Tree చాలా సరళంగా ఉండి ముఖ్యమైన Patterns ను నేర్చుకోలేకపోతే Underfitting వస్తుంది.

లక్షణాలు:

- Training Accuracy తక్కువగా ఉంటుంది.
- Test Accuracy తక్కువగా ఉంటుంది.
- ముఖ్యమైన Patterns ను గుర్తించలేకపోతుంది.

ఉదాహరణ:

```python
DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)
```

### 📊 పోలిక

| Overfitting | Underfitting |
|---|---|
| Tree చాలా క్లిష్టంగా ఉంటుంది | Tree చాలా సరళంగా ఉంటుంది |
| Training Patterns ను గుర్తుపెట్టుకుంటుంది | ముఖ్యమైన Patterns ను నేర్చుకోలేకపోతుంది |
| High Variance | High Bias |
| కొత్త Data పై పనితీరు తగ్గుతుంది | నేర్చుకునే సామర్థ్యం తక్కువగా ఉంటుంది |

### 🛠️ Overfitting ను ఎలా నియంత్రించాలి?

- `max_depth` పరిమితం చేయాలి.
- `min_samples_split` పెంచాలి.
- `min_samples_leaf` పెంచాలి.
- `max_leaf_nodes` ఉపయోగించాలి.
- Pruning చేయాలి.
- Cross Validation ద్వారా Evaluate చేయాలి.

---

## ✂️ 12. Pruning అంటే ఏమిటి?

**Decision Tree లో అవసరం లేని Branches ను తొలగించి Model Complexity ను తగ్గించే ప్రక్రియను Pruning అంటారు.**

రెండు ముఖ్యమైన పద్ధతులు ఉన్నాయి.

### 12.1 Pre-Pruning

Tree ఎక్కువగా పెరగకుండా ముందుగానే నియంత్రించడం.

ఉపయోగించే Parameters:

- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_leaf_nodes`

### 12.2 Post-Pruning

ముందుగా పెద్ద Tree ను నిర్మించి, తరువాత ఎక్కువ ప్రయోజనం ఇవ్వని Branches ను తొలగించడం.

Scikit-learn లో Cost-Complexity Pruning కోసం `ccp_alpha` ఉపయోగిస్తారు.

### 📐 Cost-Complexity ఆలోచన

\[
R_\alpha(T)=R(T)+\alpha|T|
\]

ఇక్కడ:

- \(R(T)\) = Tree Error లేదా Impurity ఆధారిత Cost.
- \(|T|\) = Leaf Nodes సంఖ్య.
- \(\alpha\) = Complexity Penalty.

Alpha పెరిగే కొద్దీ పెద్ద Trees కు ఎక్కువ Penalty విధించబడుతుంది.

---

## 💻 13. Scikit-learn ఉపయోగించి Decision Tree Implementation

ఇప్పుడు Iris Dataset ఉపయోగించి Decision Tree Classifier తయారు చేద్దాం.

### Step 1: Libraries Import చేయాలి

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.tree import plot_tree
```

### Step 2: Dataset Load చేయాలి

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)
print("Classes:", iris.target_names)
```

Expected Output:

```text
Dataset Shape: (150, 4)
Classes: ['setosa' 'versicolor' 'virginica']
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

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
```

Expected Output:

```text
Training Shape: (120, 4)
Testing Shape: (30, 4)
```

### Step 4: Model తయారు చేయాలి

```python
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)
```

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

### Step 8: Tree ను Visualize చేయాలి

```python
plt.figure(figsize=(16, 9))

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

### 🔍 Visualization లో ఏమి కనిపిస్తుంది?

- Feature Conditions.
- Gini Impurity.
- Samples సంఖ్య.
- Class Distribution.
- ప్రతి Node లో Prediction Class.

**ముఖ్యమైన విషయం:** Tree Structure మరియు Metrics అనేవి Settings మరియు Dataset Split ఆధారంగా మారవచ్చు.

---

## 🧪 14. Decision Tree Regression – Basic Example

Decision Tree Regression అనేది Numerical Values ను Prediction చేస్తుంది.

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Sample data
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6]
])

y = np.array([10, 20, 30, 40, 50, 60])

# Create model
reg_model = DecisionTreeRegressor(
    max_depth=2,
    random_state=42
)

# Train
reg_model.fit(X, y)

# Predict
predictions = reg_model.predict([[3.5]])

print("Prediction:", predictions)
```

### 📖 వివరణ

Decision Tree Regression అనేది Feature Space ను వివిధ ప్రాంతాలుగా విభజించి Numerical Relationships ను నేర్చుకుంటుంది.

ప్రతి Leaf ఒక Numerical Value ను Prediction చేస్తుంది. Default Squared-Error Criterion ఉపయోగించినప్పుడు సాధారణంగా ఆ Leaf లోని Training Samples Target Values Average ను ఇస్తుంది.

**గమనిక:** Decision Tree Regression Prediction అనేది Piecewise Constant గా ఉంటుంది. Training Values మధ్య Smooth Interpolation స్వయంచాలకంగా జరగదు.

---

## 📊 15. Decision Tree మరియు KNN మధ్య తేడా

| Decision Tree | KNN |
|---|---|
| Decision Rules నేర్చుకుంటుంది | దగ్గరగా ఉన్న Training Examples ఉపయోగిస్తుంది |
| Tree నిర్మిస్తుంది | Training Data ను నిల్వ చేస్తుంది |
| సాధారణంగా Prediction వేగంగా ఉంటుంది | Prediction నెమ్మదిగా ఉండవచ్చు |
| సాధారణంగా Scaling అవసరం లేదు | Scaling చాలా ముఖ్యం |
| Feature Splits ఉపయోగిస్తుంది | Distance Calculations ఉపయోగిస్తుంది |
| Rules ద్వారా వివరించవచ్చు | Neighbors ద్వారా వివరించవచ్చు |

---

## ⚡ 16. Decision Tree ప్రయోజనాలు

1. అర్థం చేసుకోవడం సులభం.
2. Visualize చేయడం సులభం.
3. Classification మరియు Regression రెండింటికీ ఉపయోగపడుతుంది.
4. Nonlinear Relationships ను నేర్చుకోగలదు.
5. Feature Scaling అవసరం లేదు.
6. Numerical మరియు Encode చేసిన Categorical Features ను ఉపయోగించగలదు.
7. Feature Importance అంచనాలను అందిస్తుంది.

## ⚠️ 17. Decision Tree నష్టాలు

1. సులభంగా Overfitting రావచ్చు.
2. చిన్న Data మార్పులతో Tree మారిపోవచ్చు.
3. చాలా లోతైన Trees ను అర్థం చేసుకోవడం కష్టమవుతుంది.
4. ఒక Tree పనితీరు Ensemble Models కంటే తక్కువగా ఉండవచ్చు.
5. Greedy Split Selection వల్ల Global Optimal Tree హామీ ఉండదు.

---

## ⚠️ 18. సాధారణంగా జరిగే తప్పులు

| తప్పు | సరైన విధానం |
|---|---|
| పరిమితి లేకుండా Tree పెంచడం | Depth మరియు Leaf Sizes నియంత్రించాలి. |
| Overfitting ను పట్టించుకోకపోవడం | Training మరియు Test Performance పోల్చాలి. |
| Scaling తప్పనిసరి అని భావించడం | సాధారణ Decision Trees కు Feature Scaling అవసరం లేదు. |
| Criterion అర్థం చేసుకోకుండా ఉపయోగించడం | Gini, Entropy, Information Gain నేర్చుకోవాలి. |
| Tuning కోసం Test Data ను పదేపదే ఉపయోగించడం | Validation లేదా Cross Validation ఉపయోగించాలి. |
| Classification మరియు Regression ను కలపడం | సరైన Estimator ఎంచుకోవాలి. |
| Feature Importance ను Causation గా భావించడం | Feature Importance ను జాగ్రత్తగా అర్థం చేసుకోవాలి. |

---

## 🎤 19. Interview Questions and Answers

**Q1. Decision Tree అంటే ఏమిటి?**

Features ఆధారంగా Decision Rules నేర్చుకొని Prediction ఇచ్చే Supervised Machine Learning Algorithm.

**Q2. Root Node అంటే ఏమిటి?**

Decision Tree లో మొదటి Node.

**Q3. Leaf Node అంటే ఏమిటి?**

చివరి Prediction ఇచ్చే Node.

**Q4. Entropy అంటే ఏమిటి?**

Classification Node లోని అనిశ్చితి లేదా కలగలుపును కొలిచే ప్రమాణం.

**Q5. Gini Impurity అంటే ఏమిటి?**

Node లోని Class Distribution ఆధారంగా తప్పుగా Classification జరిగే సంభావ్యతను కొలిచే ప్రమాణం.

**Q6. Information Gain అంటే ఏమిటి?**

Dataset ను Split చేసిన తర్వాత తగ్గిన Entropy పరిమాణం.

**Q7. Entropy మరియు Gini మధ్య తేడా ఏమిటి?**

Entropy Logarithms ఉపయోగిస్తుంది. Gini Squared Class Probabilities ఉపయోగిస్తుంది.

**Q8. Pruning అంటే ఏమిటి?**

Model Complexity తగ్గించడానికి అవసరం లేని Branches ను తొలగించడం.

**Q9. Decision Tree లో Overfitting అంటే ఏమిటి?**

Training Data ను ఎక్కువగా నేర్చుకొని కొత్త Data పై సరిగ్గా పనిచేయకపోవడం.

**Q10. Decision Tree కు Feature Scaling అవసరమా?**

సాధారణ Decision Tree Implementations కు Feature Scaling సాధారణంగా అవసరం లేదు.

**Q11. Decision Tree Regression చేయగలదా?**

అవును. DecisionTreeRegressor Numerical Values ను Prediction చేస్తుంది.

**Q12. Information Gain ఎందుకు ఉపయోగిస్తారు?**

ఒక Feature Split వల్ల Uncertainty ఎంత తగ్గుతుందో తెలుసుకోవడానికి ఉపయోగిస్తారు.

---

## ✍️ 20. Practice Questions

### Beginner Level

1. Decision Tree ను నిర్వచించండి.
2. Root Node అంటే ఏమిటి?
3. Leaf Node అంటే ఏమిటి?
4. Branch మరియు Decision Node వివరించండి.
5. Classification Tree అంటే ఏమిటి?

### Intermediate Level

6. Yes = 5 మరియు No = 5 ఉన్నప్పుడు Entropy లెక్కించండి.
7. Yes = 4 మరియు No = 6 ఉన్నప్పుడు Gini Impurity లెక్కించండి.
8. Information Gain అంటే ఏమిటి?
9. Overfitting మరియు Underfitting వివరించండి.
10. Pre-Pruning మరియు Post-Pruning వివరించండి.

### Advanced Level

11. Decision Tree కు సాధారణంగా Feature Scaling ఎందుకు అవసరం లేదు?
12. Entropy మరియు Gini మధ్య తేడా ఏమిటి?
13. Decision Tree ఉత్తమమైన Split ను ఎలా ఎంచుకుంటుంది?
14. Cost-Complexity Pruning వివరించండి.
15. చిన్న Data మార్పులతో Tree ఎందుకు మారవచ్చు?

---

## 🚀 21. Mini Project: Iris Classification Using Decision Tree

### 🎯 Project Goal

Decision Tree ఉపయోగించి Iris Flower Species ను Prediction చేసే Model తయారు చేయాలి.

### Project Requirements

- Iris Dataset ను Load చేయాలి.
- Pandas ఉపయోగించి Data ను పరిశీలించాలి.
- Features మరియు Target ను వేరు చేయాలి.
- Train-Test Split చేయాలి.
- DecisionTreeClassifier Train చేయాలి.
- Gini మరియు Entropy ను పోల్చాలి.
- Accuracy, Precision, Recall మరియు F1-score ఉపయోగించి Evaluate చేయాలి.
- Decision Tree ను Visualize చేయాలి.
- వివిధ `max_depth` Values ను పరీక్షించాలి.

### ఈ Project ద్వారా నేర్చుకునేవి

Decision Tree ఎలా Rules నేర్చుకుంటుంది, Splits ను ఎలా ఎంచుకుంటుంది మరియు Class ను ఎలా Prediction చేస్తుందో వివరించగలుగుతారు.

---

## 🔁 22. Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Decision Tree | Rules ఆధారంగా పనిచేసే Tree Model |
| Root Node | మొదటి Node |
| Decision Node | ప్రశ్న లేదా Condition |
| Branch | సమాధానం |
| Leaf Node | చివరి Prediction |
| Classification | Categories Prediction |
| Regression | Numerical Values Prediction |
| Entropy | Uncertainty |
| Gini | Impurity |
| Information Gain | Entropy తగ్గింపు |
| Pruning | అవసరం లేని Branches తొలగింపు |
| Overfitting | Tree చాలా క్లిష్టంగా ఉండటం |
| Underfitting | Tree చాలా సరళంగా ఉండటం |
| `max_depth` | Tree Depth పరిమితి |
| `criterion` | Split నాణ్యతను కొలుస్తుంది |

### 💡 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **Root = ప్రారంభం.**
- **Decision = ప్రశ్న.**
- **Branch = సమాధానం.**
- **Leaf = Prediction.**
- **Entropy = అనిశ్చితి.**
- **Gini = కలగలుపు.**
- **Information Gain = అనిశ్చితి తగ్గింపు.**
- **Pruning = అవసరం లేని Branches తొలగింపు.**

### 🧠 ఒక్క వాక్యంలో Decision Tree

**Decision Tree అనేది Data నుండి Decision Rules నేర్చుకొని, వాటి ఆధారంగా Categories లేదా Numerical Values ను Prediction చేసే Supervised Machine Learning Algorithm.**

---

## 📚 23. Official Learning Resources

1. [Scikit-learn – Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
2. [DecisionTreeClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
3. [DecisionTreeRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)

---

## ✅ 24. Self-Assessment

తదుపరి అధ్యాయానికి వెళ్లే ముందు ఈ అంశాలు మీకు వచ్చాయో లేదో పరీక్షించుకోండి.

- [ ] Decision Tree అంటే ఏమిటో వివరించగలనా?
- [ ] Root, Decision, Branch మరియు Leaf Nodes గుర్తించగలనా?
- [ ] Classification మరియు Regression Trees మధ్య తేడా చెప్పగలనా?
- [ ] Entropy ను చేతితో లెక్కించగలనా?
- [ ] Gini Impurity ను చేతితో లెక్కించగలనా?
- [ ] Information Gain లెక్కించగలనా?
- [ ] Overfitting మరియు Underfitting వివరించగలనా?
- [ ] Pre-Pruning మరియు Post-Pruning వివరించగలనా?
- [ ] Scikit-learn ఉపయోగించి Decision Tree తయారు చేసి Visualize చేయగలనా?

### 🎯 అధ్యాయం 13 పూర్తయింది!

**తదుపరి అధ్యాయం: Chapter 14 – Decision Tree: Mathematical Calculations and Implementation**

ఈ అధ్యాయంలోని Concepts మరియు Calculations అర్థమైన తర్వాత మాత్రమే తదుపరి అధ్యాయానికి వెళ్లండి.