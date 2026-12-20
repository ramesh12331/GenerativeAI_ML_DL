
# 📘 అధ్యాయం 19: Gradient Descent

## 🎯 ఈ అధ్యాయంలో మీరు నేర్చుకునేవి

ఈ అధ్యాయం పూర్తయ్యేసరికి మీరు:

- Gradient Descent అంటే ఏమిటో తెలుసుకుంటారు.
- Machine Learning లో Optimization ఎందుకు అవసరమో అర్థం చేసుకుంటారు.
- Cost Function మరియు Loss Function గురించి తెలుసుకుంటారు.
- Derivatives మరియు Slopes ఎలా పనిచేస్తాయో నేర్చుకుంటారు.
- Gradient Descent Model Parameters ను ఎలా Update చేస్తుందో తెలుసుకుంటారు.
- Learning Rate ఉపయోగం అర్థం చేసుకుంటారు.
- Batch Gradient Descent నేర్చుకుంటారు.
- Stochastic Gradient Descent (SGD) నేర్చుకుంటారు.
- Mini-Batch Gradient Descent నేర్చుకుంటారు.
- Gradient Descent ను చేతితో లెక్కించడం నేర్చుకుంటారు.
- Python మరియు NumPy ఉపయోగించి అమలు చేస్తారు.
- Linear Regression లో Gradient Descent ఎలా ఉపయోగిస్తారో తెలుసుకుంటారు.

---

## 1. 🤖 Gradient Descent అంటే ఏమిటి?

**Gradient Descent** అనేది ఒక Optimization Algorithm.

ఇది Machine Learning Model యొక్క Cost Function లేదా Loss Function ను తగ్గించడానికి ఉపయోగిస్తారు.

Machine Learning Model Predictions చేస్తుంది. ఆ Predictions లో Errors ఉండవచ్చు.

Gradient Descent ఆ Errors ను తగ్గించడానికి Model Parameters ను Update చేస్తుంది.

### సులభమైన ఉదాహరణ

మీరు ఒక కొండపై నిలబడి ఉన్నారని అనుకుందాం.

మీ లక్ష్యం ఆ కొండలోని అత్యంత దిగువ ప్రదేశానికి చేరుకోవడం.

మొత్తం కొండ ఎలా ఉందో మీకు కనిపించడం లేదు. మీ కాళ్ల కింద ఉన్న వాలు మాత్రమే కనిపిస్తోంది.

- కుడివైపు వాలు పైకి ఉంటే ఎడమవైపు కదలాలి.
- ఎడమవైపు వాలు పైకి ఉంటే కుడివైపు కదలాలి.
- ఇలా చిన్న చిన్న అడుగులు వేస్తూ దిగువకు వెళ్లాలి.

ఇదే Gradient Descent యొక్క ప్రాథమిక ఆలోచన.

### ప్రధాన లక్ష్యం

$$\text{Minimize the Cost Function}$$

అంటే Cost Function విలువను తగ్గించడం.

Gradient Descent మళ్లీ మళ్లీ Model Parameters ను Update చేస్తూ తక్కువ Cost ఉన్న పరిష్కారాన్ని కనుగొంటుంది.

---

## 2. 🎯 Gradient Descent ఎందుకు అవసరం?

ఒక Linear Regression Model తీసుకుందాం:

$$\hat{y}=wx+b$$

ఇక్కడ:

- `x` = Input Feature.
- `w` = Weight.
- `b` = Bias.
- `ŷ` = Predicted Output.

మొదట Model లోని `w`, `b` విలువలు సరైనవి కాకపోవచ్చు.

ఉదాహరణ:

| Actual Value | Predicted Value | Error |
|---:|---:|---:|
| 10 | 8 | 2 |
| 20 | 15 | 5 |
| 30 | 25 | 5 |

Gradient Descent ద్వారా `w`, `b` విలువలను Update చేసి Prediction Errors తగ్గిస్తాము.

**గుర్తుంచుకోండి:**

- Model = Predictions చేస్తుంది.
- Cost Function = Errors ను కొలుస్తుంది.
- Gradient Descent = Cost తగ్గించడానికి Parameters ను Update చేస్తుంది.

---

## 3. 📐 Loss Function అంటే ఏమిటి?

Loss Function అనేది ఒక Prediction లో ఎంత Error ఉందో కొలుస్తుంది.

ఇది Actual Value మరియు Predicted Value మధ్య తేడాను పరిశీలిస్తుంది.

ఒక Data Point కోసం:

$$Error=y-\hat{y}$$

ఇక్కడ:

- `y` = Actual Value.
- `ŷ` = Predicted Value.

### ఉదాహరణ

Actual Value:

$$y=100$$

Predicted Value:

$$\hat{y}=80$$

Error:

$$Error=100-80=20$$

అంటే Prediction Error 20.

### సాధారణ Loss Functions

| Loss Function | ప్రధాన ఉపయోగం |
|---|---|
| Mean Squared Error (MSE) | Regression |
| Mean Absolute Error (MAE) | Regression |
| Binary Cross-Entropy | Binary Classification |
| Categorical Cross-Entropy | Multi-class Classification |
| Hinge Loss | Margin-based Classification |

---

## 4. 📊 Cost Function అంటే ఏమిటి?

Cost Function అనేది మొత్తం Dataset లోని Loss ను కలిపి లేదా Average రూపంలో కొలుస్తుంది.

Mean Squared Error కోసం:

$$
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

Linear Regression కోసం:

$$
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-(wx_i+b))^2
$$

ఇక్కడ:

- `J(w,b)` = Cost Function.
- `n` = Samples సంఖ్య.
- `yᵢ` = Actual Value.
- `xᵢ` = Input Value.
- `w` = Weight.
- `b` = Bias.

**Difference:**

- Loss Function = ఒక Sample లేదా Prediction Error.
- Cost Function = అనేక Samples లోని Errors యొక్క Aggregate.

కొన్ని సందర్భాల్లో ఈ రెండు పదాలను ఒకే అర్థంలో కూడా ఉపయోగిస్తారు.

---

## 5. 📉 Derivatives మరియు Slopes అంటే ఏమిటి?

Gradient Descent ఏ దిశలో Parameters ను మార్చాలో నిర్ణయించడానికి Derivatives ఉపయోగిస్తుంది.

### Derivative అంటే ఏమిటి?

ఒక Function లో Input మారినప్పుడు Output ఎంత వేగంగా మారుతుందో Derivative తెలియజేస్తుంది.

సులభంగా చెప్పాలంటే:

**Derivative = Rate of Change.**

### ఉదాహరణ

ఈ Function తీసుకుందాం:

$$f(x)=x^2$$

దీని Derivative:

$$f'(x)=2x$$

ఇప్పుడు:

$$x=3$$

అయితే:

$$f'(3)=2(3)=6$$

కాబట్టి x = 3 వద్ద Slope విలువ 6.

### Slope అర్థం చేసుకోవడం

| Derivative | అర్థం |
|---|---|
| Positive | x పెరిగినప్పుడు Function పెరుగుతుంది |
| Negative | x పెరిగినప్పుడు Function తగ్గుతుంది |
| Zero | Stationary Point; అది Minimum, Maximum లేదా Flat Point కావచ్చు |

### Derivative ఎందుకు అవసరం?

ఒక Parameter మారినప్పుడు Cost ఎంత మారుతుందో Derivative తెలియజేస్తుంది.

- Positive Gradient: Parameter ను తగ్గించే దిశగా కదలాలి.
- Negative Gradient: Parameter ను పెంచే దిశగా కదలాలి.
- Zero Gradient: ఆ దిశలో First-order మార్పు ఉండదు.

---

## 6. 📉 Cost Function Curve అర్థం చేసుకోవడం

ఒక గిన్నె ఆకారంలో ఉన్న Cost Function ను ఊహించుకోండి.

```text
Cost
 ^
 |  *
 |    *
 |      *
 |        *
 |          *
 |            *
 |              *
 |                *
 |________________________> Parameter
                  Minimum
```

ఈ Curve లో అత్యంత దిగువన ఉన్న స్థానం Minimum ను సూచిస్తుంది.

Gradient Descent ఈ Minimum వైపు కదలడానికి ప్రయత్నిస్తుంది.

Convex Function లో Local Minimum అనేది Global Minimum కూడా అవుతుంది.

Non-convex Function లో అనేక Local Minima మరియు Saddle Points ఉండవచ్చు.

---

## 7. 📐 Gradient Descent Formula

Gradient Descent యొక్క ముఖ్యమైన Update Formula:

$$
\theta_{new}=\theta_{old}-\alpha\frac{\partial J}{\partial\theta}
$$

ఇక్కడ:

- `θ` = Model Parameter.
- `α` = Learning Rate.
- `J` = Cost Function.
- `∂J/∂θ` = Parameter కు సంబంధించి Cost Function Gradient.

Linear Regression లో Weight `w`, Bias `b` కోసం:

$$
w_{new}=w_{old}-\alpha\frac{\partial J}{\partial w}
$$

$$
b_{new}=b_{old}-\alpha\frac{\partial J}{\partial b}
$$

`1/n` ఉపయోగించిన MSE Cost Function కోసం:

$$
\frac{\partial J}{\partial w}
=
-\frac{2}{n}\sum_{i=1}^{n}x_i(y_i-\hat{y}_i)
$$

$$
\frac{\partial J}{\partial b}
=
-\frac{2}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)
$$

ఈ Gradients ఆధారంగా Weight మరియు Bias ను Update చేస్తాము.

---

## 8. 🎛️ Learning Rate అంటే ఏమిటి?

Gradient Descent లో ప్రతి Update ఎంత పెద్దదిగా ఉండాలో Learning Rate నిర్ణయిస్తుంది.

దీనిని ఇలా సూచిస్తారు:

$$\alpha$$

### Small Learning Rate

- చిన్న చిన్న అడుగులు వేస్తుంది.
- Training నెమ్మదిగా ఉండవచ్చు.
- Update లు నియంత్రితంగా ఉండవచ్చు.

### Large Learning Rate

- పెద్ద అడుగులు వేస్తుంది.
- Minimum ను దాటి వెళ్లవచ్చు.
- Oscillation రావచ్చు.
- Training సరిగ్గా Converge కాకపోవచ్చు.

### Learning Rate పోలిక

| Learning Rate | ప్రభావం |
|---|---|
| 0.0001 | చాలా చిన్న Updates |
| 0.001 | చిన్న Updates |
| 0.01 | మధ్యస్థ Updates |
| 0.1 | పెద్ద Updates |
| 1.0 | చాలా ఎక్కువగా ఉండవచ్చు |

ఇవి ఉదాహరణ విలువలు మాత్రమే. సరైన Learning Rate అనేది Problem మరియు Feature Scaling పై ఆధారపడి ఉంటుంది.

**గుర్తుంచుకునే చిట్కా:**

- Too Small = నెమ్మదిగా నేర్చుకుంటుంది.
- Too Large = Unstable Learning.
- Suitable = స్థిరంగా Converge అవుతుంది.

---

## 9. 🧮 Gradient Descent Manual Calculation

ఒక సరళమైన Function ఉపయోగించి Gradient Descent అర్థం చేసుకుందాం.

ఇచ్చిన Function:

$$J(w)=(w-4)^2$$

ఈ Function లో Cost తక్కువగా ఉండే `w` విలువను కనుగొనాలి.

### Step 1: Derivative కనుగొనడం

$$J(w)=(w-4)^2$$

Power Rule ప్రకారం:

$$\frac{dJ}{dw}=2(w-4)$$

### Step 2: Weight Initialize చేయడం

అనుకుందాం:

$$w=0$$

Learning Rate:

$$\alpha=0.1$$

### Step 3: Gradient లెక్కించడం

$$
\frac{dJ}{dw}=2(0-4)
$$

$$Gradient=-8$$

### Step 4: Weight Update చేయడం

$$w_{new}=w_{old}-\alpha(Gradient)$$

$$w_{new}=0-0.1(-8)$$

$$w_{new}=0.8$$

### Step 5: కొత్త Cost లెక్కించడం

$$J(0.8)=(0.8-4)^2$$

$$J(0.8)=10.24$$

ప్రారంభ Cost:

$$J(0)=16$$

కొత్త Cost:

$$J(0.8)=10.24$$

Cost తగ్గింది.

### Multiple Iterations

అదే Learning Rate ఉపయోగిస్తే:

| Iteration | Weight | Gradient | Cost |
|---:|---:|---:|---:|
| 0 | 0.0000 | -8.0000 | 16.0000 |
| 1 | 0.8000 | -6.4000 | 10.2400 |
| 2 | 1.4400 | -5.1200 | 6.5536 |
| 3 | 1.9520 | -4.0960 | 4.1943 |
| 4 | 2.3616 | -3.2768 | 2.6844 |

Weight విలువ 4 వైపు కదులుతోంది. అక్కడ Minimum Cost సున్నా అవుతుంది.

---

## 10. 🔄 Gradient Descent రకాలు

సాధారణంగా మూడు ముఖ్యమైన రకాలు ఉన్నాయి:

1. Batch Gradient Descent.
2. Stochastic Gradient Descent.
3. Mini-Batch Gradient Descent.

### 10.1 Batch Gradient Descent

Batch Gradient Descent ప్రతి Parameter Update కోసం మొత్తం Training Dataset ఉపయోగించి Gradient లెక్కిస్తుంది.

**Formula:**

$$
\theta_{new}=\theta_{old}-\alpha\frac{1}{n}\sum_{i=1}^{n}\nabla_\theta L_i
$$

**లక్షణాలు:**

- ప్రతి Update కోసం మొత్తం Dataset ఉపయోగిస్తుంది.
- Updates సాధారణంగా స్థిరంగా ఉంటాయి.
- పెద్ద Dataset లపై నెమ్మదిగా ఉండవచ్చు.
- ప్రతి Step కోసం పూర్తి Dataset ను Process చేయాలి.

### 10.2 Stochastic Gradient Descent (SGD)

SGD ప్రతి Update కోసం ఒక Training Sample మాత్రమే ఉపయోగిస్తుంది.

**Formula:**

$$
\theta_{new}=\theta_{old}-\alpha\nabla_\theta L_i
$$

**లక్షణాలు:**

- ఒక్క Sample ఉపయోగిస్తుంది.
- తరచుగా Updates జరుగుతాయి.
- Updates లో Noise ఉండవచ్చు.
- Minimum దగ్గర కదులుతూ ఉండవచ్చు.
- పెద్ద Dataset లు మరియు Online Learning కు ఉపయోగపడుతుంది.

### 10.3 Mini-Batch Gradient Descent

Mini-Batch Gradient Descent ప్రతి Update కోసం కొన్ని Samples ఉన్న చిన్న Batch ను ఉపయోగిస్తుంది.

**Formula:**

$$
\theta_{new}=
\theta_{old}
-\alpha\frac{1}{m}
\sum_{i=1}^{m}\nabla_\theta L_i
$$

ఇక్కడ `m` అనేది Mini-Batch Size.

**లక్షణాలు:**

- చిన్న Batch ఉపయోగిస్తుంది.
- ప్రతి Update కోసం మొత్తం Dataset Process చేయాల్సిన అవసరం లేదు.
- SGD కంటే సాధారణంగా తక్కువ Noise ఉంటుంది.
- Deep Learning లో విస్తృతంగా ఉపయోగిస్తారు.

### పోలిక

| అంశం | Batch GD | SGD | Mini-Batch GD |
|---|---|---|---|
| ప్రతి Update Samples | మొత్తం Dataset | ఒక Sample | చిన్న Batch |
| Update Frequency | తక్కువ | ఎక్కువ | మధ్యస్థ |
| Stability | సాధారణంగా స్థిరం | Noise ఎక్కువ | మధ్యస్థంగా స్థిరం |
| Memory Usage | ఎక్కువ | తక్కువ | మధ్యస్థ |
| పెద్ద Dataset | ఖర్చుతో కూడుకున్నది | ఉపయోగకరం | చాలా ఉపయోగకరం |
| సాధారణ ఉపయోగం | Traditional Optimization | Online Learning | Deep Learning |

---

## 11. 💻 Python Implementation: NumPy తో Gradient Descent

ఇప్పుడు Gradient Descent ను మనమే NumPy ఉపయోగించి అమలు చేద్దాం.

### Step 1: NumPy Import చేయడం

```python
import numpy as np
```

### Step 2: Dataset తయారు చేయడం

```python
X = np.array([1, 2, 3, 4, 5], dtype=float)

y = np.array([2, 4, 6, 8, 10], dtype=float)
```

ఇక్కడ Relationship:

$$y=2x$$

### Step 3: Parameters Initialize చేయడం

```python
w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000

n = len(X)
```

### Step 4: Gradient Descent Loop

```python
for epoch in range(epochs):

    # Predictions
    y_pred = w * X + b

    # Calculate gradients
    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Calculate cost
    cost = np.mean((y - y_pred) ** 2)

    if epoch % 100 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Weight: {w:.4f}, "
            f"Bias: {b:.4f}, "
            f"Cost: {cost:.4f}"
        )
```

### Step 5: Final Parameters

```python
print("Final Weight:", w)
print("Final Bias:", b)
```

చివరి Weight విలువ 2 వైపు, Bias విలువ 0 వైపు కదులుతుంది.

ఖచ్చితమైన విలువలు Learning Rate మరియు Epochs సంఖ్యపై ఆధారపడి ఉంటాయి.

### Step 6: కొత్త Values Predict చేయడం

```python
new_X = np.array([6, 7, 8], dtype=float)

predictions = w * new_X + b

print("Predictions:", predictions)
```

Predictions సుమారుగా ఇలా ఉండాలి:

```text
[12, 14, 16]
```

---

## 12. 📊 Cost Function ను Visualize చేయడం

Training సమయంలో Cost ఎలా మారుతుందో Graph ద్వారా చూడవచ్చు.

```python
import numpy as np
import matplotlib.pyplot as plt

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)

w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000
n = len(X)

cost_history = []

for epoch in range(epochs):

    y_pred = w * X + b

    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    w = w - learning_rate * dw
    b = b - learning_rate * db

    cost = np.mean((y - (w * X + b)) ** 2)
    cost_history.append(cost)

plt.plot(cost_history)

plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.title("Gradient Descent Cost Reduction")

plt.show()
```

**మీరు ఏమి గమనించాలి?**

- Training సమయంలో Cost సాధారణంగా తగ్గుతుంది.
- Minimum దగ్గరకు వెళ్లేకొద్దీ Curve Flat అవుతుంది.
- సరైన Learning Rate ఉంటే Model Converge అవుతుంది.

---

## 13. 🔬 Epoch, Iteration మరియు Batch Size

Machine Learning మరియు Deep Learning లో ఈ మూడు పదాలు చాలా ముఖ్యమైనవి.

### Epoch అంటే ఏమిటి?

మొత్తం Training Dataset ను ఒకసారి పూర్తిగా ఉపయోగించడాన్ని Epoch అంటారు.

### Iteration అంటే ఏమిటి?

ఒకసారి Parameters Update చేయడాన్ని Iteration అంటారు.

ఒక Epoch లో ఎన్ని Iterations ఉంటాయో Batch Size పై ఆధారపడి ఉంటుంది.

### Batch Size అంటే ఏమిటి?

ఒక Update కోసం ఉపయోగించే Samples సంఖ్యను Batch Size అంటారు.

### ఉదాహరణ

అనుకుందాం:

- మొత్తం Samples = 1000.
- Batch Size = 100.

ఒక Epoch లో Iterations సంఖ్య:

$$Iterations=\frac{1000}{100}=10$$

అందువల్ల:

- 1 Epoch = 10 Iterations.
- 10 Epochs = 100 Iterations.

చివరి Batch లో మిగిలిన Samples ను కూడా ఉపయోగిస్తారని అనుకుందాం.

---

## 14. ⚠️ Gradient Descent లో సాధారణ సమస్యలు

### 14.1 Learning Rate చాలా ఎక్కువగా ఉండటం

సమస్యలు:

- Cost పెరగవచ్చు.
- Minimum ను దాటి వెళ్లవచ్చు.
- Training Unstable కావచ్చు.

పరిష్కారం:

- Learning Rate తగ్గించాలి.
- Cost Curve ను గమనించాలి.

### 14.2 Learning Rate చాలా తక్కువగా ఉండటం

సమస్యలు:

- Training చాలా నెమ్మదిగా ఉంటుంది.
- ఎక్కువ Iterations అవసరం కావచ్చు.

పరిష్కారం:

- కొంచెం ఎక్కువ Learning Rate ప్రయత్నించాలి.
- అవసరమైతే Learning Rate Schedule ఉపయోగించాలి.

### 14.3 Feature Scaling సమస్య

Features మధ్య Scale చాలా భిన్నంగా ఉంటే Optimization కష్టమవుతుంది.

పరిష్కారం:

StandardScaler లేదా సరైన Scaling Technique ఉపయోగించాలి.

### 14.4 Local Minima మరియు Saddle Points

Non-convex Cost Functions లో Local Minima మరియు Saddle Points ఉండవచ్చు.

వేర్వేరు Initializations మరియు Optimization Methods వల్ల Final Result మారవచ్చు.

---

## 15. 🎛️ Gradient Descent Variants మరియు Scikit-learn

Scikit-learn లో Gradient-based Optimization ఉపయోగించే కొన్ని Estimators ఉన్నాయి.

### SGDRegressor

Regression కోసం Stochastic Gradient-based Optimization ఉపయోగిస్తుంది.

```python
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDRegressor(
        max_iter=1000,
        learning_rate="invscaling",
        eta0=0.01,
        random_state=42
    ))
])
```

### SGDClassifier

Classification కోసం Stochastic Gradient-based Optimization ఉపయోగిస్తుంది.

```python
from sklearn.linear_model import SGDClassifier

model = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDClassifier(
        max_iter=1000,
        random_state=42
    ))
])
```

**ముఖ్యమైన విషయం:** Scikit-learn లో ప్రతి Estimator కు ప్రత్యేక Optimization Settings ఉంటాయి. ఇవి మనం NumPy లో రాసిన ప్రతి Gradient Descent విధానాన్ని అచ్చంగా అమలు చేస్తాయని అనుకోకూడదు.

---

## 16. ⚖️ Gradient Descent మరియు ఇతర Optimization Methods

| Method | ప్రధాన ఆలోచన |
|---|---|
| Gradient Descent | Gradients ఉపయోగించి Parameters Update |
| Stochastic Gradient Descent | ప్రతి Update కు ఒక Sample |
| Mini-Batch Gradient Descent | ప్రతి Update కు చిన్న Batch |
| Momentum | గత Update దిశను ఉపయోగించి Learning వేగవంతం |
| Adam | Gradient Statistics ఆధారంగా Learning Rates ను మార్చడం |

Momentum మరియు Adam ను Neural Networks మరియు Deep Learning లో విస్తృతంగా ఉపయోగిస్తారు.

---

## 17. 🧠 Gradient Descent ప్రయోజనాలు

1. అనేక Differentiable Loss Functions పై పనిచేస్తుంది.
2. ఎక్కువ Parameters ఉన్న Models ను Optimize చేయగలదు.
3. పెద్ద Machine Learning సమస్యలకు ఉపయోగపడుతుంది.
4. Neural Network Training కు పునాది.
5. వివిధ Dataset లకు వేర్వేరు Variants ఉన్నాయి.
6. Momentum మరియు Adaptive Learning Rates తో కలిపి ఉపయోగించవచ్చు.

## 18. ❌ Gradient Descent లోపాలు

1. సరైన Learning Rate ఎంచుకోవడం కష్టం కావచ్చు.
2. Convergence నెమ్మదిగా ఉండవచ్చు.
3. Feature Scaling సరిగ్గా లేకపోతే Optimization ప్రభావితం అవుతుంది.
4. Non-convex Functions లో Optimization కష్టంగా ఉండవచ్చు.
5. SGD Updates లో Noise ఉంటుంది.
6. సరైన Initialization లేకపోతే Training పై ప్రభావం పడవచ్చు.

---

## 19. 🎤 Interview Questions and Answers

**Q1. Gradient Descent అంటే ఏమిటి?**

Model Cost Function ను తగ్గించడానికి ఉపయోగించే Optimization Algorithm.

**Q2. Gradient Descent ఎందుకు ఉపయోగిస్తారు?**

Prediction Errors తగ్గించడానికి Model Parameters ను Update చేస్తుంది.

**Q3. Cost Function అంటే ఏమిటి?**

Model యొక్క Aggregate Prediction Error ను కొలుస్తుంది.

**Q4. Derivative అంటే ఏమిటి?**

ఒక Function ఎంత వేగంగా మారుతుందో కొలుస్తుంది.

**Q5. Gradient అంటే ఏమిటి?**

Model Parameters కు సంబంధించి Partial Derivatives యొక్క Vector.

**Q6. Learning Rate అంటే ఏమిటి?**

ప్రతి Parameter Update ఎంత పెద్దదిగా ఉండాలో నిర్ణయిస్తుంది.

**Q7. Learning Rate చాలా ఎక్కువగా ఉంటే ఏమవుతుంది?**

Minimum ను దాటి వెళ్లవచ్చు లేదా Optimization Unstable కావచ్చు.

**Q8. Learning Rate చాలా తక్కువగా ఉంటే ఏమవుతుంది?**

Training చాలా నెమ్మదిగా ఉంటుంది.

**Q9. Batch Gradient Descent అంటే ఏమిటి?**

ప్రతి Update కోసం మొత్తం Training Dataset ఉపయోగించి Gradient లెక్కించడం.

**Q10. SGD అంటే ఏమిటి?**

ఒక Training Sample ఉపయోగించి Parameters ను Update చేయడం.

**Q11. Mini-Batch Gradient Descent అంటే ఏమిటి?**

ప్రతి Update కోసం చిన్న Sample Group ను ఉపయోగించడం.

**Q12. Epoch అంటే ఏమిటి?**

మొత్తం Training Dataset ను ఒకసారి పూర్తిగా ఉపయోగించడం.

**Q13. Iteration అంటే ఏమిటి?**

ఒకసారి Parameter Update చేయడం.

**Q14. Feature Scaling ఎందుకు ఉపయోగపడుతుంది?**

వేర్వేరు Numerical Ranges ఉన్న Features Optimization లో సమతుల్యంగా ప్రభావం చూపడానికి సహాయపడుతుంది.

---

## 20. 📝 Practice Questions

### Beginner Level

1. Gradient Descent ను నిర్వచించండి.
2. Loss Function అంటే ఏమిటి?
3. Cost Function అంటే ఏమిటి?
4. Derivative అంటే ఏమిటి?
5. Learning Rate అంటే ఏమిటి?
6. Epoch అంటే ఏమిటి?

### Intermediate Level

1. Gradient Descent Update Formula వివరించండి.
2. Batch GD మరియు SGD పోల్చండి.
3. Mini-Batch Gradient Descent వివరించండి.
4. Learning Rate చాలా ఎక్కువగా ఉంటే ఏమవుతుంది?
5. Feature Scaling ఎందుకు అవసరం?

### Advanced Level

1. Linear Regression MSE కోసం Gradients ను Derive చేయండి.
2. Quadratic Function కోసం Gradient Descent ను చేతితో లెక్కించండి.
3. SGD Updates లో Noise ఎందుకు ఉంటుంది?
4. Momentum పాత్రను వివరించండి.
5. Gradient Descent, Momentum మరియు Adam ను పోల్చండి.

---

## 21. 🚀 Mini Project: Linear Regression Using Gradient Descent

### Project లక్ష్యం

NumPy మరియు Gradient Descent ఉపయోగించి మొదటి నుంచి Linear Regression Model తయారు చేయాలి.

### Dataset

ఈ చిన్న Dataset ఉపయోగించండి:

| Study Hours | Marks |
|---:|---:|
| 1 | 2 |
| 2 | 4 |
| 3 | 6 |
| 4 | 8 |
| 5 | 10 |

### Project Workflow

```text
Create Dataset
     |
     v
Initialize Weight and Bias
     |
     v
Make Predictions
     |
     v
Calculate Cost
     |
     v
Calculate Gradients
     |
     v
Update Weight and Bias
     |
     v
Repeat for Multiple Epochs
     |
     v
Plot Cost Curve
     |
     v
Predict New Values
```

### Project Requirements

- Python మరియు NumPy ఉపయోగించాలి.
- Scikit-learn లేకుండా Linear Regression అమలు చేయాలి.
- MSE లెక్కించాలి.
- Weight మరియు Bias Gradients లెక్కించాలి.
- Gradient Descent అమలు చేయాలి.
- Epochs సమయంలో Cost Values నిల్వ చేయాలి.
- Cost Curve Plot చేయాలి.
- కొత్త Inputs కోసం Predictions చేయాలి.
- Training సమయంలో Parameters ఎలా మారుతున్నాయో వివరించాలి.

---

## 22. ⚡ Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Gradient Descent | Cost Function తగ్గిస్తుంది |
| Loss Function | ఒక Prediction Error |
| Cost Function | మొత్తం Prediction Error |
| Derivative | మార్పు రేటు |
| Gradient | Partial Derivatives |
| Learning Rate | Update పరిమాణం |
| Weight | Model Parameter |
| Bias | Intercept Parameter |
| Batch GD | ప్రతి Update కు మొత్తం Dataset |
| SGD | ప్రతి Update కు ఒక Sample |
| Mini-Batch GD | ప్రతి Update కు చిన్న Batch |
| Epoch | ఒకసారి పూర్తి Dataset |
| Iteration | ఒక Parameter Update |
| MSE | Mean Squared Error |
| Convergence | స్థిరమైన Minimum వైపు చేరడం |

### ముఖ్యమైన సూత్రాలు

**Gradient Descent Update:**

$$\theta_{new}=\theta_{old}-\alpha\nabla J(\theta)$$

**Linear Regression:**

$$\hat{y}=wx+b$$

**MSE Cost Function:**

$$J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2$$

**Weight Gradient:**

$$
\frac{\partial J}{\partial w}
=
-\frac{2}{n}\sum_{i=1}^{n}x_i(y_i-\hat{y}_i)
$$

**Bias Gradient:**

$$
\frac{\partial J}{\partial b}
=
-\frac{2}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)
$$

**Iterations per Epoch:**

$$Iterations=\frac{Number\ of\ Samples}{Batch\ Size}$$

---

## 23. 🧠 సులభంగా గుర్తుంచుకునే చిట్కాలు

- **Gradient Descent** = Cost తగ్గించడానికి దిగువకు కదలడం.
- **Cost Function** = Model Error ను కొలుస్తుంది.
- **Derivative** = మార్పు రేటు.
- **Gradient** = Parameters మారాల్సిన దిశ మరియు రేటు.
- **Learning Rate** = అడుగు పరిమాణం.
- **Batch GD** = అన్ని Samples.
- **SGD** = ఒక Sample.
- **Mini-Batch GD** = చిన్న Sample Group.
- **Epoch** = మొత్తం Dataset ఒకసారి.
- **Iteration** = ఒక Update.

### ఒక్క వాక్యంలో Gradient Descent

**Gradient Descent అనేది Cost Function యొక్క Gradient కు వ్యతిరేక దిశలో Model Parameters ను పదేపదే Update చేస్తూ Cost ను తగ్గించే Optimization Algorithm.**

---

## 24. 📚 Official Learning Resources

1. [Scikit-learn: Stochastic Gradient Descent](https://scikit-learn.org/stable/modules/sgd.html)
2. [Scikit-learn: SGDRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDRegressor.html)
3. [Scikit-learn: SGDClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html)
4. [Scikit-learn: StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
5. [NumPy Documentation](https://numpy.org/doc/stable/)

---

## 25. 🎯 Self-Assessment Checklist

- [ ] Gradient Descent అర్థమైంది.
- [ ] Loss మరియు Cost Functions అర్థమయ్యాయి.
- [ ] Derivatives మరియు Gradients అర్థమయ్యాయి.
- [ ] Update Formula వివరించగలను.
- [ ] Learning Rate అర్థమైంది.
- [ ] Gradient Descent ను చేతితో లెక్కించగలను.
- [ ] Batch Gradient Descent అర్థమైంది.
- [ ] Stochastic Gradient Descent అర్థమైంది.
- [ ] Mini-Batch Gradient Descent అర్థమైంది.
- [ ] Epoch మరియు Iteration అర్థమయ్యాయి.
- [ ] NumPy తో Gradient Descent అమలు చేయగలను.
- [ ] Cost Function Graph తయారు చేయగలను.
- [ ] Interview లో Gradient Descent వివరించగలను.

---

## ➡️ తదుపరి అధ్యాయం

**అధ్యాయం 20: KNN Algorithm – Detailed Implementation**

ఈ అధ్యాయంలో నేర్చుకునేవి:

- KNN Algorithm Revision.
- Distance Metrics.
- Euclidean Distance.
- Manhattan Distance.
- Minkowski Distance.
- సరైన K ను ఎంచుకోవడం.
- Feature Scaling.
- Weighted KNN.
- Practical Implementation.
- Hyperparameter Tuning.

అధ్యాయం 20 ప్రారంభించడానికి `NEXT README` అని టైప్ చేయండి.
