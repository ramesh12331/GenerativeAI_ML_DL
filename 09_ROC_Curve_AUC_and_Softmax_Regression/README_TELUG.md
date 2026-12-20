

# 📘 అధ్యాయం 09: ROC Curve, AUC మరియు Softmax Regression

## 🎯 ఈ అధ్యాయంలో నేర్చుకునేవి

ఈ అధ్యాయం పూర్తయ్యేసరికి మీరు:

- ROC Curve అంటే ఏమిటో తెలుసుకుంటారు.
- TPR మరియు FPR మధ్య తేడా అర్థం చేసుకుంటారు.
- Classification Threshold వల్ల వచ్చే మార్పులను తెలుసుకుంటారు.
- AUC అంటే ఏమిటో అర్థం చేసుకుంటారు.
- చిన్న Dataset తో AUC ను చేతితో లెక్కించగలుగుతారు.
- ROC-AUC మరియు Accuracy మధ్య తేడా తెలుసుకుంటారు.
- Softmax Regression గురించి నేర్చుకుంటారు.
- Softmax Formula ఉపయోగించి Probability లెక్కించగలుగుతారు.
- Python మరియు Scikit-learn తో అమలు చేయగలుగుతారు.

---

# PART A: ROC CURVE

## 1. ROC Curve అంటే ఏమిటి?

**ROC పూర్తి రూపం: Receiver Operating Characteristic.**

**నిర్వచనం:** ROC Curve అనేది Binary Classification Model వివిధ Threshold విలువల వద్ద Positive మరియు Negative Classes ను ఎంత బాగా వేరు చేస్తుందో చూపించే Graphical Evaluation Method.

ఈ Graph లో:

- **X-axis:** False Positive Rate (FPR)
- **Y-axis:** True Positive Rate (TPR)

### నిజ జీవిత ఉదాహరణ: Fraud Detection

ఒక Bank Fraud Detection Model ఉందని అనుకుందాం.

- Positive (1) = Fraud Transaction
- Negative (0) = Normal Transaction

ప్రతి Transaction కు Model ఒక Probability ఇస్తుంది.

ఉదాహరణ:

| Transaction | Actual | Fraud Probability |
|---|---:|---:|
| A | 1 | 0.95 |
| B | 1 | 0.85 |
| C | 0 | 0.70 |
| D | 1 | 0.45 |
| E | 0 | 0.30 |
| F | 0 | 0.10 |

Threshold = 0.50 అయితే Probability 0.50 లేదా అంతకంటే ఎక్కువగా ఉన్న వాటిని Fraud గా గుర్తిస్తాము.

Threshold మార్చితే Predictions మారుతాయి.

**ఈ మార్పుల వల్ల TPR మరియు FPR ఎలా మారుతున్నాయో ROC Curve చూపిస్తుంది.**

---

## 2. ముఖ్యమైన పదాలు

| పదం | పూర్తి రూపం | అర్థం |
|---|---|---|
| ROC | Receiver Operating Characteristic | TPR మరియు FPR మధ్య సంబంధాన్ని చూపించే Curve |
| AUC | Area Under the Curve | Curve కింద ఉన్న విస్తీర్ణం |
| TPR | True Positive Rate | నిజమైన Positive లో సరిగ్గా గుర్తించినవి |
| FPR | False Positive Rate | నిజమైన Negative లో తప్పుగా Positive అని గుర్తించినవి |
| TNR | True Negative Rate | నిజమైన Negative లో సరిగ్గా గుర్తించినవి |
| FNR | False Negative Rate | నిజమైన Positive లో తప్పుగా Negative అని గుర్తించినవి |
| Threshold | Decision Cutoff | Class నిర్ణయించే Probability పరిమితి |
| Classifier | Classification Model | Class ను అంచనా వేసే Model |

---

## 3. Mathematical Formulas

### 3.1 True Positive Rate (TPR)

TPR ను Recall లేదా Sensitivity అని కూడా అంటారు.

నిజమైన Positive Cases లో Model సరిగ్గా గుర్తించిన వాటి నిష్పత్తి.

$$
TPR = \frac{TP}{TP+FN}
$$

### 3.2 False Positive Rate (FPR)

నిజమైన Negative Cases లో Model తప్పుగా Positive అని గుర్తించిన వాటి నిష్పత్తి.

$$
FPR = \frac{FP}{FP+TN}
$$

### 3.3 True Negative Rate (TNR)

TNR ను Specificity అని కూడా అంటారు.

$$
TNR = \frac{TN}{TN+FP}
$$

### 3.4 TPR మరియు FPR సంబంధం

$$
FPR = 1 - Specificity
$$

$$
TPR = Recall
$$

**గుర్తుంచుకోండి:** ROC Curve ఒకవైపు Positive Cases ను గుర్తించే సామర్థ్యాన్ని, మరోవైపు తప్పుడు Positive గుర్తింపులను పోల్చుతుంది.

---

## 4. ROC Curve ను ఎలా అర్థం చేసుకోవాలి?

ఒక సాధారణ ROC Graph లో:

- X-axis లో False Positive Rate ఉంటుంది.
- Y-axis లో True Positive Rate ఉంటుంది.
- Diagonal Line అనేది Random Classifier కు సూచిక.
- Top-left Corner దగ్గర ఉన్న Curve సాధారణంగా మెరుగైన వేర్పాటు సామర్థ్యాన్ని సూచిస్తుంది.

| ROC Curve స్థానం | అర్థం |
|---|---|
| Top-left దగ్గర | Positive, Negative Classes ను బాగా వేరు చేస్తుంది |
| Diagonal Line దగ్గర | Random Ranking లాంటి పనితీరు |
| Diagonal Line కింద | ఆ దిశలో Random Ranking కంటే తక్కువ పనితీరు |

**ముఖ్యమైన విషయం:** ROC Curve ఒక్కటే ఉత్తమ Threshold ను నిర్ణయించదు. సమస్యలో తప్పుల వల్ల కలిగే నష్టం మరియు Validation Results ఆధారంగా Threshold ఎంచుకోవాలి.

---

## 5. Threshold మరియు ROC Curve

ఒక Model ఇచ్చే Probabilities:

```python
probabilities = [0.95, 0.85, 0.70, 0.45, 0.30, 0.10]
```

ఈ Threshold లను పరిశీలించండి:

| Threshold | Positive Prediction Rule |
|---:|---|
| 0.90 | Probability >= 0.90 |
| 0.70 | Probability >= 0.70 |
| 0.50 | Probability >= 0.50 |
| 0.30 | Probability >= 0.30 |
| 0.10 | Probability >= 0.10 |

**Threshold తగ్గించినప్పుడు ఎక్కువ Records ను Positive గా గుర్తించే అవకాశం ఉంటుంది.** దీనివల్ల TPR పెరగవచ్చు. అదే సమయంలో FPR కూడా పెరగవచ్చు.

ఈ విభిన్న Threshold ల వద్ద వచ్చే ఫలితాలను ROC Curve లో చూపిస్తాము.

---

# PART B: AUC – AREA UNDER THE CURVE

## 6. AUC అంటే ఏమిటి?

**నిర్వచనం:** AUC అంటే ROC Curve కింద ఉన్న విస్తీర్ణం. ఇది Positive Examples కు Negative Examples కంటే ఎక్కువ Model Score ఇచ్చే సామర్థ్యాన్ని అంచనా వేస్తుంది.

AUC విలువ 0 నుండి 1 మధ్య ఉంటుంది.

| AUC విలువ | సాధారణ అర్థం |
|---:|---|
| 1.00 | పరిపూర్ణమైన Ranking |
| 0.90–0.99 | చాలా మంచి వేర్పాటు సామర్థ్యం |
| 0.80–0.89 | మంచి వేర్పాటు సామర్థ్యం |
| 0.70–0.79 | మధ్యస్థ వేర్పాటు సామర్థ్యం |
| 0.50–0.69 | బలహీనమైన వేర్పాటు సామర్థ్యం |
| 0.50 | Random Ranking కు సూచిక |

ఇవి సాధారణ మార్గదర్శకాలు మాత్రమే. ప్రతి సమస్యకు ఇవే ఖచ్చితమైన ప్రమాణాలు కావు.

### సులభంగా అర్థం చేసుకోండి

**AUC అనేది యాదృచ్ఛికంగా ఒక Positive Record మరియు ఒక Negative Record ఎంచుకున్నప్పుడు, Positive Record కు Model ఎక్కువ Score ఇచ్చే అవకాశం ఎంత ఉందో సూచిస్తుంది.**

ఉదాహరణకు AUC = 0.90 అంటే ఆ Ranking అవకాశం 90% అని అర్థం. సమానమైన Scores ఉంటే వాటిని కూడా లెక్కలో పరిగణిస్తారు.

---

## 7. Manual AUC Calculation

ఈ Dataset ను పరిశీలించండి:

| Record | Actual Class | Model Score |
|---|---:|---:|
| A | 1 | 0.90 |
| B | 1 | 0.80 |
| C | 0 | 0.70 |
| D | 1 | 0.40 |
| E | 0 | 0.30 |
| F | 0 | 0.20 |

ఇక్కడ:

- Positive Records = 3
- Negative Records = 3
- మొత్తం Positive-Negative Pairs = 3 × 3 = 9

### Step 1: Positive Scores ను Negative Scores తో పోల్చండి

| Positive Score | Negative Scores | Wins |
|---:|---|---:|
| 0.90 | 0.70, 0.30, 0.20 | 3 |
| 0.80 | 0.70, 0.30, 0.20 | 3 |
| 0.40 | 0.70, 0.30, 0.20 | 2 |

Positive Score, Negative Score కంటే ఎక్కువగా ఉంటే దాన్ని ఒక Win గా పరిగణిస్తాము.

మొత్తం Wins:

$$
3+3+2=8
$$

### Step 2: AUC లెక్కించండి

$$
AUC = \frac{\text{సరిగ్గా Ranking చేసిన Pairs}}{\text{మొత్తం Pairs}}
$$

$$
AUC=\frac{8}{9}
$$

$$
AUC\approx0.8889
$$

<badge color="success">Final AUC = 88.89%</badge>

**గమనిక:** ఈ లెక్కలో Positive మరియు Negative Scores సమానంగా లేవని అనుకున్నాము. Scores సమానంగా ఉంటే సాధారణ Ranking విధానంలో ఆ Pair కు సగం మార్కు ఇస్తారు.

---

## 8. ROC-AUC vs Accuracy vs F1 Score

| Metric | ఏమి కొలుస్తుంది? | ఉపయోగం |
|---|---|---|
| Accuracy | మొత్తం Predictions లో సరైనవి ఎన్ని? | సాధారణ Classification పనితీరు |
| Precision | Positive Predictions లో సరైనవి ఎన్ని? | False Positives తగ్గించడానికి |
| Recall / TPR | నిజమైన Positive Cases లో గుర్తించినవి ఎన్ని? | False Negatives తగ్గించడానికి |
| F1 Score | Precision మరియు Recall సమతుల్యత | రెండింటినీ సమతుల్యం చేయడానికి |
| ROC-AUC | Threshold లన్నింటిలో Ranking సామర్థ్యం | Models మధ్య వేర్పాటు సామర్థ్యాన్ని పోల్చడానికి |

### ముఖ్యమైన తేడా

- Accuracy అనేది Final Class Predictions ఆధారంగా లెక్కించబడుతుంది.
- F1 Score అనేది ఒక నిర్దిష్ట Threshold వద్ద TP, FP, FN ఆధారంగా లెక్కించబడుతుంది.
- ROC-AUC అనేది వివిధ Threshold ల వద్ద Model Scores ను ఉపయోగిస్తుంది.

**ROC-AUC ఎక్కువగా ఉన్నంత మాత్రాన ప్రతి Threshold వద్ద Accuracy లేదా F1 Score కూడా ఎక్కువగా ఉంటుందని అర్థం కాదు.**

---

## 9. ROC-AUC యొక్క ప్రయోజనాలు మరియు పరిమితులు

### ప్రయోజనాలు

1. అనేక Threshold ల వద్ద Model పనితీరును పరిశీలించవచ్చు.
2. ముందుగానే ఒకే Threshold ఎంచుకోవాల్సిన అవసరం లేదు.
3. Binary Classification Models ను పోల్చడానికి ఉపయోగపడుతుంది.
4. Positive మరియు Negative Examples ను వేరు చేసే సామర్థ్యాన్ని కొలుస్తుంది.
5. Probabilities లేదా తగిన Decision Scores తో లెక్కించవచ్చు.

### పరిమితులు

1. సరైన Business Threshold ను ఇది స్వయంగా ఎంచుకోదు.
2. Positive Cases చాలా తక్కువగా ఉన్న Dataset లో ROC-AUC బాగున్నా Precision తక్కువగా ఉండవచ్చు.
3. Probability Calibration ను నేరుగా కొలవదు.
4. ఒక AUC విలువతో అన్ని Threshold వివరాలు తెలియవు.
5. Confusion Matrix, Precision, Recall మరియు సమస్యలోని నిజమైన ఖర్చుల విశ్లేషణకు ఇది ప్రత్యామ్నాయం కాదు.

**Class Imbalance ఎక్కువగా ఉన్నప్పుడు Precision-Recall Curve మరియు Average Precision ను కూడా పరిశీలించాలి.**

---

# PART C: PYTHON IMPLEMENTATION OF ROC AND AUC

## 10. Python మరియు Scikit-learn తో ROC-AUC

### Step 1: Libraries Import చేయండి

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    RocCurveDisplay
)
```

### Step 2: Actual Labels మరియు Prediction Scores

```python
y_true = [1, 1, 0, 1, 0, 0]

y_scores = [0.90, 0.80, 0.70, 0.40, 0.30, 0.20]
```

**ముఖ్యమైన విషయం:** `roc_curve()` మరియు `roc_auc_score()` కు Final Predicted Class Labels మాత్రమే కాకుండా Model ఇచ్చిన Probability Scores లేదా తగిన Decision Scores ఇవ్వాలి.

### Step 3: ROC Values లెక్కించండి

```python
fpr, tpr, thresholds = roc_curve(
    y_true,
    y_scores
)

print("FPR:", fpr)
print("TPR:", tpr)
print("Thresholds:", thresholds)
```

### Step 4: AUC లెక్కించండి

```python
auc_score = roc_auc_score(
    y_true,
    y_scores
)

print("AUC Score:", auc_score)
```

### Expected Output

```text
AUC Score: 0.8888888888888888
```

### Step 5: ROC Curve Graph గీయండి

```python
plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {auc_score:.2f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()
plt.grid()

plt.show()
```

### ఈ Graph ఏమి చూపిస్తుంది?

- X-axis లో FPR ఉంటుంది.
- Y-axis లో TPR ఉంటుంది.
- Dashed Diagonal Line Random Ranking ను సూచిస్తుంది.
- ROC Curve వివిధ Threshold ల వద్ద Model పనితీరును చూపిస్తుంది.

---

## 11. Machine Learning Model తో ROC-AUC

Binary Classification కోసం Logistic Regression ఉపయోగిద్దాం.

### Step 1: Libraries Import చేయండి

```python
from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    RocCurveDisplay,
    classification_report
)

import matplotlib.pyplot as plt
```

### Step 2: Dataset Load చేయండి

```python
data = load_breast_cancer()

X = data.data
y = data.target
```

### Step 3: Dataset Split చేయండి

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Model తయారు చేయండి

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)
```

### Step 5: Model Train చేయండి

```python
model.fit(X_train, y_train)
```

### Step 6: Probabilities Predict చేయండి

```python
y_prob = model.predict_proba(X_test)[:, 1]
```

### Step 7: AUC లెక్కించండి

```python
auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC:", auc)
```

### Step 8: ROC Curve Graph గీయండి

```python
RocCurveDisplay.from_estimator(
    model,
    X_test,
    y_test
)

plt.title("Logistic Regression ROC Curve")
plt.show()
```

### Step 9: Classification Report

```python
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
```

**ముఖ్యమైన విషయం:** ఈ ఉదాహరణలో Pipeline ఉపయోగించడం వల్ల StandardScaler ను Training Data పైనే Fit చేస్తాము. Test Data ను Training సమయంలో ఉపయోగించము.

---

# PART D: SOFTMAX REGRESSION

## 12. Softmax Regression అంటే ఏమిటి?

**నిర్వచనం:** Softmax Regression అనేది మూడు లేదా అంతకంటే ఎక్కువ Classes ఉన్నప్పుడు ఉపయోగించే Multiclass Classification పద్ధతి. ఇది Softmax Function ద్వారా Class Scores ను Probabilities గా మారుస్తుంది.

దీనిని **Multinomial Logistic Regression** అని కూడా అంటారు.

### Logistic Regression vs Softmax Regression

| Logistic Regression | Softmax Regression |
|---|---|
| సాధారణంగా Binary Classification లో ఉపయోగిస్తారు | Multiclass Classification లో ఉపయోగిస్తారు |
| Binary Probability కోసం Sigmoid ఉపయోగిస్తుంది | Class Probabilities కోసం Softmax ఉపయోగిస్తుంది |
| సాధారణంగా రెండు Classes మధ్య అంచనా వేస్తుంది | మూడు లేదా అంతకంటే ఎక్కువ Classes మధ్య అంచనా వేయగలదు |
| ఒక Positive Class Probability ఇస్తుంది | ప్రతి Class కు ఒక Probability ఇస్తుంది |

### నిజ జీవిత ఉదాహరణ: Flower Classification

ఒక Model పువ్వుల రకాలను గుర్తిస్తుందని అనుకుందాం.

Classes:

- Setosa
- Versicolor
- Virginica

Model మూడు Scores ఇస్తుంది. Softmax వాటిని Probabilities గా మారుస్తుంది.

| Class | Probability |
|---|---:|
| Setosa | 0.70 |
| Versicolor | 0.20 |
| Virginica | 0.10 |
| **Total** | **1.00** |

Setosa కు ఎక్కువ Probability ఉన్నందున Model దానినే Predict చేస్తుంది.

**Softmax లో ప్రతి Probability 0 మరియు 1 మధ్య ఉంటుంది. అన్ని Probabilities కలిపితే 1 వస్తుంది.**

---

## 13. Softmax Mathematical Formula

Class \(i\) కోసం:

$$
P(y=i|x)=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

### Formula లోని Symbols

| Symbol | అర్థం |
|---|---|
| \(P(y=i|x)\) | Class i కు చెందిన Probability |
| \(z_i\) | Class i యొక్క Score లేదా Logit |
| \(e\) | Euler's Number, సుమారు 2.71828 |
| \(K\) | మొత్తం Classes సంఖ్య |
| \(j\) | అన్ని Class Scores ను కలపడానికి ఉపయోగించే Index |

### ముఖ్యమైన లక్షణాలు

1. ప్రతి Probability 0 మరియు 1 మధ్య ఉంటుంది.
2. అన్ని Probabilities కలిపితే 1 వస్తుంది.
3. ఎక్కువ Score సాధారణంగా ఎక్కువ Probability ఇస్తుంది.
4. ఎక్కువ Probability ఉన్న Class ను Model ఎంచుకుంటుంది.

---

## 14. Manual Softmax Calculation

ఒక Model ఈ Scores ఇచ్చిందని అనుకుందాం:

```python
scores = [2, 1, 0]
```

మూడు Classes:

- Class A = 2
- Class B = 1
- Class C = 0

### Step 1: Exponential లెక్కించండి

$$
e^2=7.389
$$

$$
e^1=2.718
$$

$$
e^0=1
$$

### Step 2: Denominator లెక్కించండి

$$
Sum=7.389+2.718+1
$$

$$
Sum=11.107
$$

### Step 3: ప్రతి Class Probability లెక్కించండి

Class A:

$$
P(A)=\frac{7.389}{11.107}\approx0.665
$$

Class B:

$$
P(B)=\frac{2.718}{11.107}\approx0.245
$$

Class C:

$$
P(C)=\frac{1}{11.107}\approx0.090
$$

### Final Result

| Class | Score | Probability |
|---|---:|---:|
| A | 2 | 0.665 |
| B | 1 | 0.245 |
| C | 0 | 0.090 |

Check:

$$
0.665+0.245+0.090=1.000
$$

**Predicted Class = Class A**, ఎందుకంటే దానికి అత్యధిక Probability ఉంది.

---

## 15. Python తో Softmax From Scratch

```python
import numpy as np

def softmax(scores):

    # Convert scores into a NumPy array
    scores = np.array(scores, dtype=float)

    # Subtract maximum score for numerical stability
    exp_values = np.exp(scores - np.max(scores))

    # Calculate probabilities
    probabilities = exp_values / np.sum(exp_values)

    return probabilities


scores = [2, 1, 0]

result = softmax(scores)

print("Softmax Probabilities:", result)
print("Total Probability:", np.sum(result))
print("Predicted Class:", np.argmax(result))
```

### Expected Output

```text
Softmax Probabilities: [0.66524096 0.24472847 0.09003057]
Total Probability: 1.0
Predicted Class: 0
```

### Maximum Score ను ఎందుకు తీసివేస్తాము?

చాలా పెద్ద Scores కు Exponential లెక్కించినప్పుడు చాలా పెద్ద Values రావచ్చు.

అన్ని Scores నుంచి Maximum Score ను తీసివేస్తే Softmax Probabilities మారవు. కానీ Numerical Stability మెరుగుపడుతుంది.

---

## 16. Scikit-learn తో Softmax Regression

Multiclass Classification కోసం Logistic Regression ఉపయోగించవచ్చు.

### Step 1: Libraries Import చేయండి

```python
from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
```

### Step 2: Dataset Load చేయండి

```python
iris = load_iris()

X = iris.data
y = iris.target
```

### Step 3: Dataset Split చేయండి

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Step 4: Model తయారు చేయండి

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)
```

### Step 5: Model Train చేయండి

```python
model.fit(X_train, y_train)
```

### Step 6: Classes Predict చేయండి

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
```

### Step 7: Probabilities Predict చేయండి

```python
y_prob = model.predict_proba(X_test)

print("Probabilities:")
print(y_prob)
```

ప్రతి Row లో మూడు Iris Classes కు సంబంధించిన Probabilities ఉంటాయి. Class Order ను Fitted Logistic Regression Model లోని `classes_` ద్వారా తెలుసుకోవచ్చు.

### Step 8: Model Evaluate చేయండి

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

**ముఖ్యమైన విషయం:** మూడు లేదా అంతకంటే ఎక్కువ Classes ఉన్నప్పుడు Scikit-learn లో Multinomial Logistic Regression కు మద్దతు ఉన్న Solvers ను ఉపయోగించాలి. `liblinear` Solver నేరుగా Multinomial Objective ను Optimize చేయదు. Solver వివరాలను Official Documentation లో చూడండి.

---

## 17. Multiclass Classification లో ROC-AUC

Multiclass ROC-AUC లెక్కించడానికి అదనపు Configuration అవసరం.

రెండు ముఖ్యమైన పద్ధతులు:

| Method | పూర్తి రూపం | అర్థం |
|---|---|---|
| OvR | One-vs-Rest | ఒక Class ను మిగిలిన అన్ని Classes తో పోల్చడం |
| OvO | One-vs-One | ప్రతి రెండు Classes మధ్య పోల్చడం |

### Example

```python
from sklearn.metrics import roc_auc_score

y_prob = model.predict_proba(X_test)

auc_ovr = roc_auc_score(
    y_test,
    y_prob,
    multi_class="ovr",
    average="macro"
)

auc_ovo = roc_auc_score(
    y_test,
    y_prob,
    multi_class="ovo",
    average="macro"
)

print("Macro OVR AUC:", auc_ovr)
print("Macro OVO AUC:", auc_ovo)
```

**గుర్తుంచుకోండి:** Multiclass ROC-AUC కోసం ప్రతి Class Probability లేదా తగిన Class Scores సరైన Class Order లో ఉండాలి. Averaging మరియు Multiclass Strategy ను స్పష్టంగా ఎంచుకోవాలి.

---

## 18. Formula to Code Mapping

| Concept | Python / Scikit-learn |
|---|---|
| TPR | `recall_score()` |
| FPR | `roc_curve()` Output |
| ROC Curve | `roc_curve()` |
| AUC | `roc_auc_score()` |
| ROC Graph | `RocCurveDisplay.from_estimator()` |
| Softmax | `np.exp()` మరియు Normalization |
| Multiclass Probabilities | `predict_proba()` |
| Predicted Class | `predict()` |
| Highest Probability Index | `np.argmax()` |

---

## 19. Common Mistakes

| తప్పు | సరైన అవగాహన |
|---|---|
| ROC-AUC కోసం Class Labels మాత్రమే ఉపయోగించడం | Probabilities లేదా తగిన Decision Scores ఉపయోగించాలి |
| AUC మరియు Accuracy ఒకటే అనుకోవడం | AUC Ranking Performance ను కొలుస్తుంది |
| ROC ఒకే Threshold ను చూపిస్తుందని అనుకోవడం | ROC అనేక Threshold లను పరిశీలిస్తుంది |
| AUC = 1 అంటే సాధారణ Accuracy 100% అని అనుకోవడం | అది Perfect Ranking ను సూచిస్తుంది |
| Softmax మరియు Sigmoid ఒకటే అనుకోవడం | వాటి Outputs మరియు ఉపయోగాలు వేర్వేరు |
| Softmax Probabilities మొత్తం 1 కావాలని మర్చిపోవడం | అన్ని Exponentials ను కలిపి Normalize చేయాలి |
| Test Data తో Threshold ఎంచుకోవడం | Validation Data ఉపయోగించాలి |
| Multiclass ROC-AUC కు Configuration అవసరం లేదనుకోవడం | OvR లేదా OvO వంటి పద్ధతిని ఎంచుకోవాలి |

---

## 20. Advantages మరియు Disadvantages

### ROC-AUC

**Advantages**

1. వివిధ Threshold లలో Model Ranking Performance ను పోల్చవచ్చు.
2. Binary Classification Models ను పోల్చడానికి ఉపయోగపడుతుంది.
3. ఒకే Threshold ముందుగా నిర్ణయించాల్సిన అవసరం లేదు.

**Disadvantages**

1. సరైన Business Threshold ను స్వయంగా ఎంచుకోదు.
2. Positive Cases చాలా తక్కువగా ఉన్నప్పుడు తప్పుదారి పట్టించే అవకాశం ఉంది.
3. Probability Calibration ను కొలవదు.

### Softmax Regression

**Advantages**

1. Multiclass Classification కు ఉపయోగపడుతుంది.
2. ప్రతి Class కు Probability ఇస్తుంది.
3. అన్ని Class Probabilities మొత్తం 1 అవుతాయి.
4. అర్థం చేసుకోవడానికి సులభమైన Mathematical Formulation ఉంటుంది.
5. Multiclass Classification కు ఒక మంచి Baseline Model.

**Disadvantages**

1. Features మరియు Class Scores మధ్య Linear Relationship ను పరిగణిస్తుంది.
2. క్లిష్టమైన Nonlinear Boundaries ను గుర్తించడంలో ఇబ్బంది ఉండవచ్చు.
3. Correlated Features మరియు Outliers ప్రభావం చూపవచ్చు.
4. సరైన Regularization మరియు Feature Preparation అవసరం.

---

## 21. Interview Questions

### Beginner

1. ROC Curve అంటే ఏమిటి?
2. AUC అంటే ఏమిటి?
3. TPR అంటే ఏమిటి?
4. FPR అంటే ఏమిటి?
5. AUC = 1 అంటే ఏమిటి?
6. Softmax Regression అంటే ఏమిటి?

### Intermediate

7. ROC-AUC మరియు Accuracy మధ్య తేడా ఏమిటి?
8. Threshold మార్చినప్పుడు TPR, FPR ఎలా మారుతాయి?
9. Models ను పోల్చడానికి ROC-AUC ఎందుకు ఉపయోగిస్తారు?
10. Sigmoid మరియు Softmax మధ్య తేడా ఏమిటి?
11. Softmax Probabilities మొత్తం 1 ఎందుకు అవుతాయి?
12. OvR మరియు OvO మధ్య తేడా ఏమిటి?

### Scenario-based

13. రెండు Models కు AUC విలువలు 0.91 మరియు 0.78 ఉంటే ఏమి అర్థం చేసుకుంటారు?
14. ఒక Fraud Detection Model కు ROC-AUC ఎక్కువగా ఉన్నా Precision తక్కువగా ఉంది. దానికి కారణం ఏమై ఉండవచ్చు?
15. ఐదు Categories లో Images ను Classify చేయాలి. Softmax Regression ఎందుకు ఉపయోగపడవచ్చు?

---

## 22. Practice Questions

### Conceptual

1. ROC Curve ను మీ మాటల్లో వివరించండి.
2. TPR మరియు FPR మధ్య తేడా ఏమిటి?
3. AUC ఎందుకు ఉపయోగపడుతుంది?
4. Softmax Regression అంటే ఏమిటి?

### Manual Calculations

5. TP = 80, FN = 20. TPR లెక్కించండి.
6. FP = 10, TN = 90. FPR లెక్కించండి.
7. మూడు Classes కు Scores [3, 2, 1] ఉంటే Softmax Probabilities లెక్కించండి.

### Python Coding

8. Scikit-learn ఉపయోగించి ROC-AUC లెక్కించండి.
9. ROC Curve Graph గీయండి.
10. NumPy ఉపయోగించి Softmax From Scratch అమలు చేయండి.
11. Iris Dataset తో Multiclass Logistic Regression Model Train చేయండి.

### Mini Project

**Project: Multiclass Flower Classification**

చేయాల్సిన పనులు:

1. Iris Dataset Load చేయండి.
2. Training మరియు Testing Data గా Split చేయండి.
3. Pipeline ఉపయోగించి Features Scale చేయండి.
4. Logistic Regression Train చేయండి.
5. Class Labels Predict చేయండి.
6. Class Probabilities Predict చేయండి.
7. Accuracy మరియు Confusion Matrix లెక్కించండి.
8. OvR ఉపయోగించి Multiclass ROC-AUC లెక్కించండి.
9. ఒక Sample కు ఏ Flower Class అత్యధిక Probability పొందిందో వివరించండి.

---

## 23. Quick Revision Cheat Sheet

| Concept | Formula / Meaning |
|---|---|
| ROC | TPR vs FPR |
| TPR | TP / (TP + FN) |
| FPR | FP / (FP + TN) |
| Specificity | TN / (TN + FP) |
| FPR Relationship | 1 − Specificity |
| AUC | ROC Curve కింద ఉన్న విస్తీర్ణం |
| AUC = 1 | Perfect Ranking |
| AUC = 0.5 | Random Ranking కు సూచిక |
| Softmax | Exponential Score / Exponential Scores మొత్తం |
| OvR | ఒక Class vs మిగిలిన Classes |
| OvO | రెండు Classes మధ్య పోలిక |

### 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **ROC = TPR vs FPR.**
- **TPR = Recall.**
- **FPR = నిజమైన Negative లో తప్పుడు Positive గుర్తింపులు.**
- **AUC = ROC కింద ఉన్న విస్తీర్ణం.**
- **AUC = Ranking సామర్థ్యం.**
- **Softmax = Multiclass Probabilities.**
- **OvR = ఒకటి vs మిగిలినవి.**
- **OvO = ఒకటి vs మరొకటి.**

### ఐదు ముఖ్యమైన విషయాలు

1. **ROC Curve వివిధ Threshold ల వద్ద Classification Model పనితీరును చూపిస్తుంది.**
2. **TPR అనేది Positive గుర్తింపు; FPR అనేది తప్పుడు Positive గుర్తింపు.**
3. **AUC అనేది Model యొక్క Ranking సామర్థ్యాన్ని తెలియజేస్తుంది.**
4. **Softmax అనేది Multiclass Scores ను Probabilities గా మారుస్తుంది.**
5. **Scikit-learn Logistic Regression లో సరైన Solver ఉపయోగించి Multiclass Classification చేయవచ్చు.**

---

## 24. Learning Resources

### Official Documentation

- [Scikit-learn – ROC Curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
- [Scikit-learn – ROC-AUC Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [Scikit-learn – Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Scikit-learn – Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

## 25. Self-Assessment

Chapter 10 కి వెళ్లే ముందు ఈ అంశాలు వచ్చాయో లేదో పరీక్షించుకోండి:

- [ ] ROC Curve వివరించగలను.
- [ ] TPR మరియు FPR లెక్కించగలను.
- [ ] AUC అంటే ఏమిటో వివరించగలను.
- [ ] చిన్న Dataset తో AUC లెక్కించగలను.
- [ ] ROC-AUC, Accuracy, F1 Score మధ్య తేడా చెప్పగలను.
- [ ] Threshold ప్రభావాన్ని వివరించగలను.
- [ ] Softmax Regression వివరించగలను.
- [ ] Softmax Probabilities చేతితో లెక్కించగలను.
- [ ] Scikit-learn ఉపయోగించి ROC-AUC అమలు చేయగలను.
- [ ] NumPy ఉపయోగించి Softmax అమలు చేయగలను.
- [ ] Multiclass Logistic Regression Model Train చేయగలను.

### 🎯 మీ అవగాహనను పరీక్షించుకోండి

1. TP = 90, FN = 10 అయితే TPR ఎంత?
2. AUC = 0.50 సాధారణంగా దేనిని సూచిస్తుంది?
3. Softmax అనేక Class Scores ను Probabilities గా ఎందుకు మారుస్తుంది?

**తదుపరి అధ్యాయం: Chapter 10 – Polynomial Regression and Naive Bayes Theorem.**

