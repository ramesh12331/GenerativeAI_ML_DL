

# 📘 అధ్యాయం 08: Classification Models లో F1 Score

## 🎯 ఈ అధ్యాయంలో నేర్చుకునేవి

ఈ అధ్యాయం పూర్తయ్యేసరికి మీరు:

- F1 Score అంటే ఏమిటో అర్థం చేసుకుంటారు.
- Precision, Recall మధ్య సంబంధాన్ని తెలుసుకుంటారు.
- F1 Score ను చేతితో లెక్కించగలుగుతారు.
- Harmonic Mean ఎందుకు ఉపయోగిస్తారో తెలుసుకుంటారు.
- F-beta Score గురించి నేర్చుకుంటారు.
- Binary మరియు Multiclass F1 Score అర్థం చేసుకుంటారు.
- Macro, Micro, Weighted F1 మధ్య తేడా తెలుసుకుంటారు.
- Python మరియు Scikit-learn ఉపయోగించి F1 Score లెక్కించగలుగుతారు.

---

## 1. F1 Score అంటే ఏమిటి?

**నిర్వచనం:** F1 Score అనేది Classification Model పనితీరును అంచనా వేయడానికి ఉపయోగించే ఒక Evaluation Metric. ఇది Precision మరియు Recall రెండింటినీ Harmonic Mean ద్వారా ఒకే విలువగా చూపిస్తుంది.

సులభంగా చెప్పాలంటే:

- **Precision:** Model Positive అని చెప్పిన వాటిలో నిజంగా Positive అయినవి ఎన్ని?
- **Recall:** నిజంగా Positive ఉన్న వాటిలో Model సరిగ్గా గుర్తించినవి ఎన్ని?
- **F1 Score:** Precision మరియు Recall మధ్య సమతుల్యత ఎంత బాగుంది?

**F1 Score విలువ 0 నుండి 1 మధ్య ఉంటుంది.**

| F1 Score | అర్థం |
|---:|---|
| 1.0 | Precision మరియు Recall రెండూ పరిపూర్ణంగా ఉన్నాయి |
| 0.9 | చాలా మంచి సమతుల్యత |
| 0.8 | మంచి పనితీరు |
| 0.5 | మధ్యస్థ పనితీరు |
| 0.0 | అత్యంత తక్కువ F1 Score |

**గుర్తుంచుకోండి:** F1 Score ఎక్కువగా ఉంటే Precision మరియు Recall మధ్య మంచి సమతుల్యత ఉందని అర్థం. కానీ ప్రతి సమస్యకు F1 Score ఒక్కటే సరైన Metric అని కాదు.

### నిజ జీవిత ఉదాహరణ: Disease Detection

ఒక Machine Learning Model రోగులకు వ్యాధి ఉందో లేదో గుర్తిస్తుందని అనుకుందాం.

- Precision: వ్యాధి ఉందని Model గుర్తించిన వారిలో నిజంగా వ్యాధి ఉన్నవారు ఎంతమంది?
- Recall: నిజంగా వ్యాధి ఉన్న వారిలో Model గుర్తించినవారు ఎంతమంది?
- F1 Score: ఈ రెండు అంశాల మధ్య సమతుల్యత ఎంత బాగుంది?

వైద్య పరీక్షల్లో వ్యాధి ఉన్న వ్యక్తిని గుర్తించకుండా వదిలేయడం ప్రమాదకరం కావచ్చు. అందువల్ల కొన్ని సందర్భాల్లో Recall కు ఎక్కువ ప్రాధాన్యత ఇస్తారు.

---

## 2. ముఖ్యమైన పదాలు

| పదం | నిర్వచనం |
|---|---|
| TP | నిజంగా Positive ఉండి సరిగ్గా Positive అని గుర్తించడం |
| TN | నిజంగా Negative ఉండి సరిగ్గా Negative అని గుర్తించడం |
| FP | నిజంగా Negative అయినా Positive అని తప్పుగా గుర్తించడం |
| FN | నిజంగా Positive అయినా Negative అని తప్పుగా గుర్తించడం |
| Precision | సరైన Positive Predictions / మొత్తం Positive Predictions |
| Recall | సరైన Positive Predictions / మొత్తం Actual Positives |
| F1 Score | Precision మరియు Recall యొక్క Harmonic Mean |
| Support | ఒక Class కు చెందిన నిజమైన Samples సంఖ్య |
| Threshold | Probability ఆధారంగా Class నిర్ణయించే పరిమితి |
| Class Imbalance | ఒక Class లో Samples ఎక్కువగా, మరో Class లో తక్కువగా ఉండటం |

### Confusion Matrix

| Actual / Predicted | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | TN | FP |
| Actual 1 | FN | TP |

సులభంగా గుర్తుంచుకోండి:

- **TP:** సరైన Positive గుర్తింపు.
- **TN:** సరైన Negative గుర్తింపు.
- **FP:** తప్పుడు Positive గుర్తింపు.
- **FN:** నిజమైన Positive ను గుర్తించలేకపోవడం.

---

## 3. ముఖ్యమైన Mathematical Formulas

### 3.1 Precision Formula

Model Positive అని చెప్పిన వాటిలో నిజంగా Positive అయిన వాటి నిష్పత్తి.

$$
Precision = \frac{TP}{TP+FP}
$$

### 3.2 Recall Formula

నిజంగా Positive ఉన్న వాటిలో Model గుర్తించిన వాటి నిష్పత్తి.

$$
Recall = \frac{TP}{TP+FN}
$$

### 3.3 F1 Score Formula

**F1 Score అనేది Precision మరియు Recall యొక్క Harmonic Mean.**

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
$$

TP, FP, FN విలువలను నేరుగా ఉపయోగించే Formula:

$$
F1 = \frac{2TP}{2TP+FP+FN}
$$

---

## 4. Harmonic Mean ఎందుకు ఉపయోగిస్తారు?

Precision మరియు Recall రెండింటినీ సమానంగా పరిగణించాలి. వాటిలో ఒకటి చాలా తక్కువగా ఉంటే F1 Score కూడా తగ్గాలి.

ఉదాహరణకు:

- Precision = 0.90
- Recall = 0.10

Arithmetic Mean:

$$
\frac{0.90+0.10}{2}=0.50
$$

F1 Score:

$$
F1 = \frac{2(0.90)(0.10)}{0.90+0.10}
$$

$$
F1=0.18
$$

**Harmonic Mean ఒక Metric చాలా ఎక్కువగా, మరొకటి చాలా తక్కువగా ఉన్నప్పుడు తక్కువ విలువను ఇస్తుంది.**

అందుకే Precision మరియు Recall మధ్య సమతుల్యతను తెలుసుకోవడానికి F1 Score ఉపయోగపడుతుంది.

---

## 5. F1 Score – Manual Calculation

ఒక Email Spam Detection Model ఉందని అనుకుందాం.

### ఇచ్చిన Dataset

```python
y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
```

ఇక్కడ:

- `1` = Spam Email
- `0` = Not Spam Email

### Step 1: TP, TN, FP, FN గుర్తించండి

| Actual | Predicted | Result |
|---:|---:|---|
| 1 | 1 | TP |
| 1 | 1 | TP |
| 1 | 1 | TP |
| 1 | 1 | TP |
| 1 | 0 | FN |
| 0 | 1 | FP |
| 0 | 1 | FP |
| 0 | 0 | TN |
| 0 | 0 | TN |
| 0 | 0 | TN |

అందువల్ల:

- TP = 4
- TN = 3
- FP = 2
- FN = 1

### Step 2: Precision లెక్కించండి

$$
Precision = \frac{TP}{TP+FP}
$$

$$
=\frac{4}{4+2}=\frac{4}{6}=0.6667
$$

**Precision = 66.67%**

### Step 3: Recall లెక్కించండి

$$
Recall = \frac{TP}{TP+FN}
$$

$$
=\frac{4}{4+1}=\frac{4}{5}=0.80
$$

**Recall = 80%**

### Step 4: F1 Score లెక్కించండి

$$
F1 = 2 \times \frac{0.6667 \times 0.80}{0.6667+0.80}
$$

$$
F1 \approx 0.7273
$$

<badge color="success">Final F1 Score = 72.73%</badge>

### Final Summary

| Metric | Result |
|---|---:|
| Precision | 66.67% |
| Recall | 80.00% |
| F1 Score | 72.73% |
| Accuracy | 70.00% |

**వివరణ:** Model నిజమైన Spam Emails లో 80% గుర్తించింది. అయితే కొన్ని Spam కాని Emails ను కూడా Spam గా గుర్తించింది. ఈ రెండు అంశాల మధ్య సమతుల్యతను F1 Score చూపిస్తుంది.

---

## 6. Precision vs Recall vs F1 Score

| Metric | ప్రధాన ప్రశ్న | ఎప్పుడు ఉపయోగించాలి? |
|---|---|---|
| Precision | Positive Predictions లో ఎన్ని సరైనవి? | False Positives ఖరీదైనప్పుడు |
| Recall | నిజమైన Positive Cases లో ఎన్ని గుర్తించాం? | False Negatives ఖరీదైనప్పుడు |
| F1 Score | Precision, Recall మధ్య సమతుల్యత ఉందా? | రెండూ ముఖ్యమైనప్పుడు |

### నిజ జీవిత ఉదాహరణలు

| Application | ముఖ్యమైన Metric | కారణం |
|---|---|---|
| Spam Detection | Precision మరియు F1 | నిజమైన Emails ను Spam గా గుర్తించకుండా ఉండటం |
| Disease Detection | Recall | వ్యాధి ఉన్నవారిని మిస్ కాకుండా గుర్తించడం |
| Fraud Detection | Recall మరియు F1 | మోసపూరిత లావాదేవీలను గుర్తించడం |
| Search Results | Precision మరియు Recall | అవసరమైన ఫలితాలను సరిగ్గా చూపించడం |

**ప్రతి సమస్యలో F1 Score నే ఉపయోగించాల్సిన అవసరం లేదు. సమస్యలో ఏ తప్పు ఎక్కువ నష్టం కలిగిస్తుందో దాని ఆధారంగా Metric ఎంచుకోవాలి.**

---

## 7. F-beta Score

F-beta Score అనేది F1 Score యొక్క విస్తరించిన రూపం. Precision లేదా Recall లో దేనికి ఎక్కువ ప్రాధాన్యత ఇవ్వాలో నిర్ణయించవచ్చు.

$$
F_\beta=(1+\beta^2)\frac{Precision \times Recall}{\beta^2 Precision+Recall}
$$

| Score | అర్థం |
|---|---|
| F1 | Precision మరియు Recall రెండింటికీ సమాన ప్రాధాన్యత |
| F2 | Recall కు ఎక్కువ ప్రాధాన్యత |
| F0.5 | Precision కు ఎక్కువ ప్రాధాన్యత |

### గుర్తుంచుకునే చిట్కా

- **Beta > 1:** Recall కు ఎక్కువ ప్రాధాన్యత.
- **Beta < 1:** Precision కు ఎక్కువ ప్రాధాన్యత.
- **Beta = 1:** రెండింటికీ సమాన ప్రాధాన్యత.

ఉదాహరణకు:

వ్యాధి గుర్తింపులో వ్యాధి ఉన్న వ్యక్తిని మిస్ కాకుండా చూడటం ముఖ్యమైతే F2 ఉపయోగపడవచ్చు.

Spam Detection లో నిజమైన Emails ను తప్పుగా Spam గా గుర్తించకుండా ఉండటం ముఖ్యమైతే F0.5 ఉపయోగపడవచ్చు.

---

## 8. Multiclass Classification లో F1 Score

Binary Classification లో సాధారణంగా Positive Class కోసం F1 Score లెక్కిస్తాము.

Multiclass Classification లో ప్రతి Class కు F1 Score లెక్కించి, వాటిని ఒక నిర్దిష్ట పద్ధతిలో కలుపుతాము.

### Averaging Methods

| Method | వివరణ | గుర్తుంచుకునే చిట్కా |
|---|---|---|
| Binary | ఎంచుకున్న Positive Class కు F1 | ఒక Positive Class |
| Micro | అన్ని Classes లోని TP, FP, FN కలిపి లెక్కించడం | మొత్తం లెక్క |
| Macro | ప్రతి Class F1 లెక్కించి సాధారణ సగటు తీసుకోవడం | అన్ని Classes కు సమాన ప్రాధాన్యత |
| Weighted | ప్రతి Class F1 ను Support ఆధారంగా సగటు చేయడం | ఎక్కువ Samples ఉన్న Class కు ఎక్కువ బరువు |
| Samples | ప్రతి Sample కు Score లెక్కించి సగటు చేయడం | Multilabel సమస్యలకు ఉపయోగకరం |

### Macro F1 Example

మూడు Classes ఉన్నాయని అనుకుందాం:

| Class | F1 Score |
|---|---:|
| Cat | 0.90 |
| Dog | 0.80 |
| Bird | 0.40 |

$$
Macro\ F1=\frac{0.90+0.80+0.40}{3}
$$

$$
Macro\ F1=0.70
$$

**Macro F1 లో ప్రతి Class కు సమాన ప్రాధాన్యత ఉంటుంది.** Samples సంఖ్య ఎక్కువగా ఉన్నా, తక్కువగా ఉన్నా సమానంగా పరిగణిస్తాము.

### Weighted F1 Example

| Class | F1 | Support |
|---|---:|---:|
| Cat | 0.90 | 50 |
| Dog | 0.80 | 30 |
| Bird | 0.40 | 20 |

$$
Weighted\ F1 =
\frac{(0.90 \times 50)+(0.80 \times 30)+(0.40 \times 20)}{100}
$$

$$
Weighted\ F1=0.77
$$

**Weighted F1 లో ప్రతి Class కు చెందిన నిజమైన Samples సంఖ్య ఆధారంగా ప్రాధాన్యత ఇస్తాము.**

---

## 9. Class Imbalance మరియు F1 Score

Class Imbalance అంటే Dataset లో ఒక Class Samples ఎక్కువగా ఉండి, మరొక Class Samples చాలా తక్కువగా ఉండటం.

ఉదాహరణ:

- 950 Normal Transactions
- 50 Fraud Transactions

Model ఎక్కువగా Normal Transactions నే సరిగ్గా గుర్తిస్తూ, Fraud Transactions ను సరిగ్గా గుర్తించకపోవచ్చు.

Accuracy ఎక్కువగా ఉన్నా Fraud Detection పనితీరు బాగుండకపోవచ్చు.

**F1 Score ఒక Positive లేదా Minority Class పనితీరును అంచనా వేయడంలో సహాయపడుతుంది. కానీ Class Imbalance సమస్యకు ఇది ఒక్కటే పూర్తి పరిష్కారం కాదు.**

ఇలాంటి Dataset లలో వీటిని కూడా పరిశీలించాలి:

- Confusion Matrix
- Precision
- Recall
- ప్రతి Class కు F1 Score
- Macro F1
- Precision-Recall Curve

**ముఖ్యమైన పరిమితి:** F1 Score లో True Negatives నేరుగా ఉపయోగించబడవు. అలాగే Model ఇచ్చే Probability ఎంత నమ్మదగినదో ఇది తెలియజేయదు.

---

## 10. Threshold మరియు F1 Score

Classification Model కొన్నిసార్లు నేరుగా Class ఇవ్వకుండా Probability ఇస్తుంది.

ఉదాహరణ:

```python
probabilities = [0.90, 0.75, 0.60, 0.40, 0.20]
```

Threshold = `0.50` అయితే:

- Probability >= 0.50 → Class 1
- Probability < 0.50 → Class 0

Threshold మార్చినప్పుడు Precision, Recall, F1 Score కూడా మారవచ్చు.

**Threshold తగ్గిస్తే సాధారణంగా Recall పెరగవచ్చు, కానీ Precision తగ్గవచ్చు.** అయితే అసలు ఫలితం Model మరియు Dataset పై ఆధారపడి ఉంటుంది.

Threshold ను Validation Dataset ఆధారంగా ఎంచుకోవాలి. చివరి పనితీరును వేరుగా ఉంచిన Test Dataset పై అంచనా వేయాలి.

---

## 11. Python From Scratch Implementation

```python
# Actual and predicted labels
y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]

# Confusion matrix values
TP = 0
TN = 0
FP = 0
FN = 0

for actual, predicted in zip(y_true, y_pred):

    if actual == 1 and predicted == 1:
        TP += 1

    elif actual == 0 and predicted == 0:
        TN += 1

    elif actual == 0 and predicted == 1:
        FP += 1

    elif actual == 1 and predicted == 0:
        FN += 1

# Precision
precision = TP / (TP + FP) if TP + FP else 0

# Recall
recall = TP / (TP + FN) if TP + FN else 0

# F1 Score
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
```

### Expected Output

```text
TP: 4
TN: 3
FP: 2
FN: 1
Precision: 0.6667
Recall: 0.8
F1 Score: 0.7273
```

---

## 12. Scikit-learn Implementation

### Step 1: Libraries Import చేయండి

```python
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
```

### Step 2: Actual మరియు Predicted Values

```python
y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
```

### Step 3: Metrics Calculate చేయండి

```python
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))
```

### Expected Output

```text
Confusion Matrix:
[[3 2]
 [1 4]]

Precision: 0.6666666666666666
Recall: 0.8
F1 Score: 0.7272727272727272
```

### Step 4: Classification Report

```python
print(classification_report(y_true, y_pred))
```

ఈ Report లో:

- Precision
- Recall
- F1 Score
- Support

వంటి వివరాలు వస్తాయి.

### Step 5: Multiclass F1 Score

```python
y_true = [0, 1, 2, 0, 1, 2]
y_pred = [0, 2, 1, 0, 0, 1]

print("Macro F1:",
      f1_score(y_true, y_pred, average="macro"))

print("Micro F1:",
      f1_score(y_true, y_pred, average="micro"))

print("Weighted F1:",
      f1_score(y_true, y_pred, average="weighted"))
```

### Expected Output

```text
Macro F1: 0.2667
Micro F1: 0.3333
Weighted F1: 0.2667
```

Binary Classification కోసం సాధారణంగా `average="binary"` ఉపయోగిస్తాము. Multiclass సమస్యల్లో సరైన averaging method ఎంచుకోవాలి.

**గమనిక:** ఏదైనా Metric ను లెక్కించేటప్పుడు Division by Zero సమస్య వస్తే `zero_division=0` ఉపయోగించవచ్చు. ఇది Undefined Metric కు బదులుగా 0 ఇస్తుంది.

---

## 13. Formula to Code Mapping

| Formula / Concept | Python Function |
|---|---|
| Precision | `precision_score()` |
| Recall | `recall_score()` |
| F1 Score | `f1_score()` |
| Confusion Matrix | `confusion_matrix()` |
| Classification Report | `classification_report()` |
| F-beta Score | `fbeta_score()` |
| Precision-Recall Curve | `precision_recall_curve()` |

---

## 14. Advantages మరియు Disadvantages

### Advantages

1. Precision మరియు Recall రెండింటినీ ఒకే Score లో చూపిస్తుంది.
2. False Positive మరియు False Negative రెండూ ముఖ్యమైనప్పుడు ఉపయోగపడుతుంది.
3. Minority Class పనితీరును అంచనా వేయడానికి ఉపయోగపడుతుంది.
4. Binary, Multiclass, Multilabel Classification లో ఉపయోగించవచ్చు.
5. ఒకే Evaluation Method ఉపయోగించినప్పుడు Models ను పోల్చవచ్చు.

### Disadvantages

1. True Negatives ను నేరుగా పరిగణించదు.
2. Precision, Recall వేర్వేరు విలువలను చూపించదు.
3. Probability Calibration ను కొలవదు.
4. ఒక Average Score కొన్ని Classes లోని తక్కువ పనితీరును దాచవచ్చు.
5. ప్రతి సమస్యలో తప్పుల వల్ల కలిగే నిజమైన నష్టాన్ని చూపించదు.

---

## 15. Common Mistakes

| తప్పు | సరైన అవగాహన |
|---|---|
| F1 Score మరియు Accuracy ఒకటే | రెండూ వేర్వేరు Metrics |
| F1 ఎక్కువైతే Model ఎప్పుడూ మంచిదే | సమస్యను బట్టి Metric ఎంచుకోవాలి |
| F1 లో TN ఉంటుంది | F1 Formula లో TP, FP, FN ఉపయోగిస్తారు |
| Macro మరియు Weighted ఒకటే | రెండింటి Averaging పద్ధతులు వేరు |
| F1 Binary Classification కే పరిమితం | Multiclass, Multilabel లో కూడా ఉపయోగించవచ్చు |
| Threshold ముఖ్యం కాదు | Threshold మార్చితే Metrics మారవచ్చు |
| F1 Probability Quality ను కొలుస్తుంది | ఇది Predicted Class Labels ఆధారంగా లెక్కించబడుతుంది |

---

## 16. Interview Questions

### Beginner

1. F1 Score అంటే ఏమిటి?
2. Precision మరియు Recall మధ్య సంబంధం ఏమిటి?
3. Harmonic Mean ఎందుకు ఉపయోగిస్తారు?
4. F1 Score విలువ ఎంత పరిధిలో ఉంటుంది?
5. Accuracy మరియు F1 Score మధ్య తేడా ఏమిటి?

### Intermediate

6. Precision ఎక్కువగా ఉండి Recall తక్కువగా ఉంటే ఏమవుతుంది?
7. Macro F1 మరియు Weighted F1 మధ్య తేడా ఏమిటి?
8. F-beta Score అంటే ఏమిటి?
9. Imbalanced Dataset లో F1 Score ఎందుకు ఉపయోగపడుతుంది?
10. F1 Score లో True Negatives ఉంటాయా?

### Scenario-based

11. Disease Detection లో F1 కంటే Recall కు ఎందుకు ఎక్కువ ప్రాధాన్యత ఇవ్వవచ్చు?
12. రెండు Models లో Precision మరియు Recall వేర్వేరుగా ఉంటే ఏ Model ఎంచుకోవాలో ఎలా నిర్ణయిస్తారు?

### ముఖ్యమైన పోలికలు

| Comparison | తేడా |
|---|---|
| Accuracy vs F1 | మొత్తం సరైన Predictions vs Precision మరియు Recall సమతుల్యత |
| Precision vs Recall | Positive Predictions సరైనవా vs Actual Positives గుర్తించామా |
| F1 vs F2 | సమాన ప్రాధాన్యత vs Recall కు ఎక్కువ ప్రాధాన్యత |
| Macro vs Weighted | ప్రతి Class కు సమాన బరువు vs Support ఆధారంగా బరువు |

---

## 17. Practice Questions

### Conceptual Questions

1. F1 Score ను మీ మాటల్లో నిర్వచించండి.
2. Arithmetic Mean బదులుగా Harmonic Mean ఎందుకు ఉపయోగిస్తారు?

### Manual Calculation

3. TP = 20, FP = 5, FN = 5. Precision, Recall, F1 Score లెక్కించండి.
4. Precision = 0.80 మరియు Recall = 0.40 అయితే F1 Score లెక్కించండి.

### Python Coding

5. Scikit-learn ఉపయోగించకుండా F1 Score లెక్కించే Python Program రాయండి.
6. Scikit-learn ఉపయోగించి Binary, Macro, Micro, Weighted F1 Score లెక్కించండి.

### Mini Project

**Project: Spam Email Classification Evaluation**

చేయాల్సిన పనులు:

1. Actual మరియు Predicted Spam Labels తయారు చేయండి.
2. Confusion Matrix లెక్కించండి.
3. Precision లెక్కించండి.
4. Recall లెక్కించండి.
5. F1 Score లెక్కించండి.
6. Classification Report రూపొందించండి.
7. ఈ Model కు Precision అవసరమా లేదా Recall అవసరమా వివరించండి.

---

## 18. Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సింది |
|---|---|
| F1 Score | Precision మరియు Recall యొక్క Harmonic Mean |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 × (Precision × Recall) / (Precision + Recall) |
| F2 | Recall కు ఎక్కువ ప్రాధాన్యత |
| F0.5 | Precision కు ఎక్కువ ప్రాధాన్యత |
| Macro | అన్ని Classes కు సమాన ప్రాధాన్యత |
| Micro | అన్ని Classes ను కలిపి లెక్కించడం |
| Weighted | Class Support ఆధారంగా సగటు |

### 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **Precision = Positive Predictions లో ఎన్ని సరైనవి?**
- **Recall = నిజమైన Positive Cases లో ఎన్ని గుర్తించాం?**
- **F1 = Precision మరియు Recall సమతుల్యత.**
- **Macro = ప్రతి Class కు సమాన ప్రాధాన్యత.**
- **Weighted = Samples సంఖ్య ఆధారంగా ప్రాధాన్యత.**
- **Micro = అన్ని Classes కలిపి లెక్కించడం.**
- **F2 = Recall పై ఎక్కువ దృష్టి.**
- **F0.5 = Precision పై ఎక్కువ దృష్టి.**

### ఐదు ముఖ్యమైన విషయాలు

1. **F1 Score అనేది Precision మరియు Recall ను కలిపే Metric.**
2. **F1 Score లో Harmonic Mean ఉపయోగిస్తారు.**
3. **Precision లేదా Recall తక్కువగా ఉంటే F1 Score కూడా తగ్గుతుంది.**
4. **Multiclass సమస్యల్లో Macro, Micro, Weighted F1 ఉపయోగపడతాయి.**
5. **ఏ Metric ఎంచుకోవాలో సమస్యలో తప్పుల వల్ల కలిగే నష్టాన్ని బట్టి నిర్ణయించాలి.**

---

## 19. Learning Resources

- [Scikit-learn – F1 Score Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [Scikit-learn – Classification Metrics Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn – F-beta and Classification Metrics](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)

---

## 20. Self-Assessment

తదుపరి అధ్యాయానికి వెళ్లే ముందు ఈ అంశాలు వచ్చాయో లేదో పరీక్షించుకోండి:

- [ ] F1 Score అంటే ఏమిటో వివరించగలను.
- [ ] Precision మరియు Recall లెక్కించగలను.
- [ ] F1 Score ను చేతితో లెక్కించగలను.
- [ ] Harmonic Mean ఎందుకు ఉపయోగిస్తారో వివరించగలను.
- [ ] F1, F2, F0.5 మధ్య తేడా చెప్పగలను.
- [ ] Macro, Micro, Weighted F1 వివరించగలను.
- [ ] Python From Scratch తో F1 లెక్కించగలను.
- [ ] Scikit-learn తో F1 లెక్కించగలను.

### 🎯 మీ అవగాహనను పరీక్షించుకోండి

1. Precision = 0.80, Recall = 0.50 అయితే F1 Score ఎంత?
2. ప్రతి Class కు సమాన ప్రాధాన్యత ఇచ్చే Averaging Method ఏది?
3. Disease Screening లో Precision కంటే Recall ఎందుకు ముఖ్యమైనది కావచ్చు?

**తదుపరి అధ్యాయం: Chapter 09 – ROC Curve, AUC and Softmax Regression.**

