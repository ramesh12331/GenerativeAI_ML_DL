# 🤖 Chapter 01 — Introduction to Machine Learning

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Chapter%2001-blue)
![Level](https://img.shields.io/badge/Level-Beginner-green)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![NumPy](https://img.shields.io/badge/NumPy-Enabled-blue)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Enabled-orange)

> **Learning Objective:** Understand the fundamentals of Machine Learning, AI vs ML vs DL, types of ML, features, targets, training, testing, prediction and the complete ML workflow.

---

# 📑 Interactive Chapter Navigation

Click any icon to navigate directly to that topic.

| Icon | Topic | Navigation |
|---|---|---|
| 🤖 | Machine Learning Introduction | [Section 01](#-01-what-is-machine-learning) |
| 🧠 | AI vs ML vs DL | [Section 02](#-02-ai-vs-ml-vs-dl) |
| 📚 | Types of ML | [Section 03](#-03-types-of-machine-learning) |
| 📥 | Features and Target | [Section 04](#-04-features-x-and-target-y) |
| 📊 | Training and Testing | [Section 05](#-05-training-data-vs-testing-data) |
| 🎯 | Prediction and Evaluation | [Section 06](#-06-training-testing-prediction-and-evaluation) |
| 🔄 | ML Workflow | [Section 07](#-07-complete-machine-learning-workflow) |
| 🧮 | Mathematical Concepts | [Section 08](#-08-mathematical-foundations) |
| 🐍 | Python From Scratch | [Section 09](#-09-python-implementation-from-scratch) |
| ⚙️ | Scikit-learn | [Section 10](#-10-scikit-learn-implementation) |
| 🔗 | Formula to Code | [Section 11](#-11-formula-to-code-mapping) |
| ⚖️ | Advantages and Disadvantages | [Section 12](#-12-advantages-and-disadvantages) |
| 🌍 | Real-world Applications | [Section 13](#-13-real-world-applications) |
| 💼 | Interview Questions | [Section 14](#-14-interview-questions) |
| ✍️ | Practice Exercises | [Section 15](#-15-practice-exercises) |
| 📌 | Quick Revision | [Section 16](#-16-quick-revision) |

---

# 🤖 01. What is Machine Learning?

## Definition

Machine Learning (ML) is a subset of Artificial Intelligence that enables computers to learn patterns from data and make predictions or decisions without explicitly programming every rule.

### Simple Explanation

Instead of writing every rule manually, we provide data to a computer. The computer learns patterns from that data and uses those patterns to make predictions.

**తెలుగు వివరణ:**

మెషిన్ లెర్నింగ్ అనేది డేటా నుండి నమూనాలను గుర్తించి, వాటి ఆధారంగా అంచనాలు వేయడానికి కంప్యూటర్లకు సహాయపడే సాంకేతికత.

ప్రతి పనికి మనమే నియమాలను రాయాల్సిన అవసరం లేదు. కంప్యూటర్‌కు గత డేటాను అందిస్తే, అందులోని సంబంధాలను నేర్చుకొని కొత్త డేటాపై అంచనాలు వేస్తుంది.

## Why Do We Need Machine Learning?

- To predict future outcomes.
- To identify hidden patterns.
- To automate repetitive tasks.
- To classify information.
- To recommend products.
- To detect unusual activities.

**తెలుగు వివరణ:**

మెషిన్ లెర్నింగ్ ద్వారా భవిష్యత్తు ఫలితాలను అంచనా వేయవచ్చు, డేటాలో దాగి ఉన్న సంబంధాలను గుర్తించవచ్చు మరియు పునరావృతమయ్యే పనులను ఆటోమేట్ చేయవచ్చు.

## Real-World Example: House Price Prediction

Suppose we have historical house data.

| House Size (sq.ft) | Bedrooms | Price (₹ Lakhs) |
|---:|---:|---:|
| 800 | 2 | 30 |
| 1000 | 2 | 40 |
| 1200 | 3 | 50 |
| 1500 | 3 | 65 |
| 1800 | 4 | 80 |

The Machine Learning algorithm learns the relationship between house size, bedrooms and price.

Now we provide a new house:

- House size = 1300 sq.ft
- Bedrooms = 3

The model predicts its price.

**Illustrative prediction:** ₹55 Lakhs.

This is an example of a regression problem.

## How Machine Learning Works

```text
Historical Dataset
       |
       v
Machine Learning Algorithm
       |
       v
Learning Patterns
       |
       v
Trained Model
       |
       v
New Input Data
       |
       v
Predicted Output
```

**తెలుగు వివరణ:**

1. మొదట గత డేటాను సేకరిస్తాము.
2. ఆ డేటాను అల్గారిథమ్‌కు అందిస్తాము.
3. అల్గారిథమ్ డేటాలోని నమూనాలను నేర్చుకుంటుంది.
4. నేర్చుకున్న నమూనాలతో ఒక మోడల్ తయారవుతుంది.
5. కొత్త ఇన్‌పుట్‌ను ఇచ్చినప్పుడు మోడల్ ఫలితాన్ని అంచనా వేస్తుంది.

---

# 🧠 02. AI vs ML vs DL

## 1. Artificial Intelligence (AI)

Artificial Intelligence is the broader field of creating machines that can perform tasks that normally require human intelligence.

Examples:
- Chatbots
- Voice assistants
- Autonomous systems
- Intelligent decision-making

**తెలుగు వివరణ:**

ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ అనేది మనుషుల మాదిరిగా ఆలోచించడం, నిర్ణయాలు తీసుకోవడం మరియు సమస్యలను పరిష్కరించడం వంటి పనులను కంప్యూటర్లతో చేయించే సాంకేతిక రంగం.

## 2. Machine Learning (ML)

Machine Learning is a subset of AI.

It enables computers to learn patterns from data.

Examples:
- House price prediction
- Spam detection
- Customer churn prediction

**తెలుగు వివరణ:**

మెషిన్ లెర్నింగ్ అనేది ఆర్టిఫిషియల్ ఇంటెలిజెన్స్‌లో ఒక భాగం. ఇది డేటా నుండి కంప్యూటర్లు నేర్చుకొని అంచనాలు వేయడానికి సహాయపడుతుంది.

## 3. Deep Learning (DL)

Deep Learning is a subset of Machine Learning that uses multi-layered artificial neural networks to learn complex patterns.

Examples:
- Face recognition
- Speech recognition
- Image classification
- Large Language Models

**తెలుగు వివరణ:**

డీప్ లెర్నింగ్ అనేది మెషిన్ లెర్నింగ్‌లో ఒక భాగం. ఇది మానవ మెదడులోని నాడీ కణాల పనితీరును ఆధారంగా చేసుకున్న కృత్రిమ న్యూరల్ నెట్‌వర్క్‌లను ఉపయోగించి క్లిష్టమైన నమూనాలను నేర్చుకుంటుంది.

## Relationship Between AI, ML and DL

```text
+---------------------------------------+
|       ARTIFICIAL INTELLIGENCE         |
|                                       |
|   +-------------------------------+   |
|   |       MACHINE LEARNING        |   |
|   |                               |   |
|   |   +-----------------------+   |   |
|   |   |     DEEP LEARNING     |   |   |
|   |   +-----------------------+   |   |
|   |                               |   |
|   +-------------------------------+   |
|                                       |
+---------------------------------------+
```

**Remember:**

- AI = Intelligent machines.
- ML = Learning from data.
- DL = Learning using neural networks.

Mathematical relationship:

$$
DL \subset ML \subset AI
$$

## Comparison Table

| Feature | AI | ML | DL |
|---|---|---|---|
| Full Form | Artificial Intelligence | Machine Learning | Deep Learning |
| Meaning | Intelligent machines | Learning from data | Neural network learning |
| Scope | Broadest | Subset of AI | Subset of ML |
| Techniques | Rules, search, ML | Regression, trees, SVM | Neural networks |
| Example | Intelligent robot | Spam detection | Face recognition |

---

# 📚 03. Types of Machine Learning

There are four commonly discussed learning approaches.

## 1. Supervised Learning

The model learns using labeled data.

Labeled data means both input and correct output are available.

Examples:
- House price prediction.
- Spam detection.
- Salary prediction.

**తెలుగు వివరణ:**

సూపర్వైజ్డ్ లెర్నింగ్‌లో ఇన్‌పుట్ డేటాతో పాటు దానికి సంబంధించిన సరైన అవుట్‌పుట్ కూడా అందుబాటులో ఉంటుంది.

మోడల్ ఈ రెండింటి మధ్య సంబంధాన్ని నేర్చుకొని కొత్త డేటాకు అవుట్‌పుట్‌ను అంచనా వేస్తుంది.

### Types of Supervised Learning

**A. Regression**

Used when the output is a continuous numerical value.

Examples:

| Input | Output |
|---|---|
| House size | ₹50 Lakhs |
| Delivery distance | 45 minutes |
| Experience | ₹6 LPA |

**B. Classification**

Used when the output belongs to a category.

Examples:

| Input | Output |
|---|---|
| Email features | Spam / Not Spam |
| Transaction details | Fraud / Genuine |
| Customer activity | Churn / Not Churn |

### Regression vs Classification

| Regression | Classification |
|---|---|
| Predicts numerical values | Predicts categories |
| House price | Spam detection |
| Delivery time | Disease category |
| Linear Regression | Logistic Regression |

**తెలుగు వివరణ:**

- Regression అనేది సంఖ్యా విలువలను అంచనా వేస్తుంది. ఉదాహరణకు ఇంటి ధర, జీతం, డెలివరీ సమయం.
- Classification అనేది ఒక డేటా ఏ వర్గానికి చెందుతుందో గుర్తిస్తుంది. ఉదాహరణకు స్పామ్ లేదా నాన్-స్పామ్.

## 2. Unsupervised Learning

The model identifies hidden patterns in data without predefined target labels.

Examples:
- Customer segmentation.
- Clustering.
- Grouping similar customers.

**తెలుగు వివరణ:**

అన్‌సూపర్వైజ్డ్ లెర్నింగ్‌లో ముందుగా సరైన అవుట్‌పుట్ లేబుల్స్ ఇవ్వబడవు. మోడల్ స్వయంగా డేటాలోని సంబంధాలను గుర్తించి సమూహాలుగా విభజిస్తుంది.

## 3. Reinforcement Learning

An agent learns through actions, rewards and penalties while interacting with an environment.

Examples:
- Game-playing agents.
- Robot navigation.

**తెలుగు వివరణ:**

రీన్‌ఫోర్స్‌మెంట్ లెర్నింగ్‌లో ఒక ఏజెంట్ వివిధ చర్యలు చేస్తూ, వాటికి లభించే బహుమతులు లేదా శిక్షల ఆధారంగా సరైన నిర్ణయాలు తీసుకోవడం నేర్చుకుంటుంది.

## 4. Semi-Supervised Learning

The model learns using a small amount of labeled data and a larger amount of unlabeled data.

Example:
- Image classification with limited labeled images.

**తెలుగు వివరణ:**

సెమీ-సూపర్వైజ్డ్ లెర్నింగ్‌లో కొంత లేబుల్ ఉన్న డేటాను, ఎక్కువ లేబుల్ లేని డేటాతో కలిపి మోడల్‌కు శిక్షణ ఇస్తారు.

## Comparison

| Type | Data | Learning Method | Example |
|---|---|---|---|
| Supervised | Labeled | Input and correct output | Spam detection |
| Unsupervised | Unlabeled | Finds hidden patterns | Customer clustering |
| Reinforcement | Rewards and interactions | Trial and error | Game AI |
| Semi-Supervised | Both | Uses labeled and unlabeled data | Image classification |

---

# 📥 04. Features (X) and Target (Y)

This is one of the most important concepts in Machine Learning.

## Features (Independent Variables — X)

Features are the input variables used by the model to make predictions.

Example:
- House size.
- Number of bedrooms.
- Location score.

**తెలుగు వివరణ:**

మోడల్‌కు మనం అందించే ఇన్‌పుట్ విలువలను ఫీచర్స్ అంటారు. వీటి ఆధారంగా మోడల్ అవుట్‌పుట్‌ను అంచనా వేస్తుంది.

## Target (Dependent Variable — Y)

The target is the output that we want the model to predict.

Example:
- House price.

**తెలుగు వివరణ:**

మోడల్ అంచనా వేయాల్సిన అసలు అవుట్‌పుట్ విలువను టార్గెట్ అంటారు.

## Example Dataset

| Size (X1) | Bedrooms (X2) | Price (Y) |
|---:|---:|---:|
| 800 | 2 | 30 |
| 1000 | 2 | 40 |
| 1200 | 3 | 50 |
| 1500 | 3 | 65 |
| 1800 | 4 | 80 |

Price is represented in lakhs.

### Identify X and Y

```text
INPUT FEATURES (X)
       |
       |-- X1 = House Size
       |
       |-- X2 = Bedrooms
       |
       v
 MACHINE LEARNING MODEL
       |
       v
 TARGET (Y)
       |
       |-- House Price
```

## Important Terminology

| Term | Meaning | Purpose |
|---|---|---|
| Independent Variable | Input feature (X) | Provides information |
| Dependent Variable | Target (Y) | Output to predict |
| Feature | One input column | Model input |
| Feature Matrix | Collection of input columns | Represents X |
| Target Vector | Output values | Represents Y |
| Observation | One dataset row | One example |
| Label | Correct output | Supervised learning |

### Important Python Representation

```python
# Multiple input features
X = df[["Size", "Bedrooms"]]

# Target variable
Y = df["Price"]
```

**తెలుగు వివరణ:**

- X అనేది మోడల్‌కు ఇచ్చే ఇన్‌పుట్ డేటా.
- Y అనేది మోడల్ అంచనా వేయాల్సిన అవుట్‌పుట్.
- ప్రతి వరుస ఒక పరిశీలనను సూచిస్తుంది.
- ప్రతి కాలమ్ ఒక ఫీచర్‌ను సూచించవచ్చు.

**Remember:**

X = Input

Y = Output

---

# 📊 05. Training Data vs Testing Data

## Training Data

Training data is the portion of the dataset used to teach the model.

The algorithm learns patterns from these examples.

**తెలుగు వివరణ:**

మోడల్‌కు నమూనాలను నేర్పించడానికి ఉపయోగించే డేటాను ట్రైనింగ్ డేటా అంటారు.

## Testing Data

Testing data is separate data used to evaluate how well the trained model performs on unseen examples.

**తెలుగు వివరణ:**

మోడల్ ఇంతకుముందు చూడని డేటాపై ఎంత బాగా పనిచేస్తుందో పరీక్షించడానికి ఉపయోగించే డేటాను టెస్టింగ్ డేటా అంటారు.

## Example: 80/20 Split

Suppose we have 100 records.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 80% | 80 |
| Testing | 20% | 20 |
| Total | 100% | 100 |

### Visual Representation

```text
Total Dataset = 100 Records

+----------------------------------------+
|             TRAINING DATA              |
|                  80%                   |
+----------------------------------------+
|             TESTING DATA               |
|                  20%                   |
+----------------------------------------+
```

### Why Do We Split Data?

We want to check whether the model has learned general patterns or simply memorized the training examples.

## Overfitting vs Underfitting

| Overfitting | Underfitting |
|---|---|
| Memorizes training data | Fails to learn important patterns |
| Excellent training performance | Poor training performance |
| Poor unseen-data performance | Poor training and testing performance |
| Too complex or insufficiently regularized | Too simple or insufficiently trained |

**తెలుగు వివరణ:**

**Overfitting:** మోడల్ ట్రైనింగ్ డేటాను చాలా ఎక్కువగా గుర్తుంచుకొని, కొత్త డేటాపై సరిగ్గా అంచనా వేయలేని పరిస్థితి.

**Underfitting:** మోడల్ డేటాలో ఉన్న ముఖ్యమైన సంబంధాలను కూడా సరిగ్గా నేర్చుకోలేని పరిస్థితి.

---

# 🎯 06. Training, Testing, Prediction and Evaluation

Understand these four important terms.

| Process | Meaning |
|---|---|
| Training | Model learns from training data |
| Testing | Checks model using unseen data |
| Prediction | Generates output for new input |
| Evaluation | Measures model performance |

**తెలుగు వివరణ:**

- Training: మోడల్‌కు డేటా ద్వారా నేర్పించడం.
- Testing: కొత్త డేటాపై మోడల్ పనితీరును పరీక్షించడం.
- Prediction: కొత్త ఇన్‌పుట్‌కు ఫలితాన్ని అంచనా వేయడం.
- Evaluation: మోడల్ ఎంత ఖచ్చితంగా పనిచేస్తుందో కొలవడం.

## Prediction Error

The difference between the actual value and predicted value is called prediction error.

$$
Error = Y - \hat{Y}
$$

Where:

- Y = Actual value.
- Ŷ = Predicted value.

### Manual Example

Actual house price = ₹50 Lakhs.

Predicted house price = ₹45 Lakhs.

$$
Error = 50 - 45
$$

$$
Error = 5 \text{ Lakhs}
$$

The model predicted 5 lakhs below the actual value.

**తెలుగు వివరణ:**

వాస్తవ విలువకు, మోడల్ అంచనా వేసిన విలువకు మధ్య ఉన్న తేడాను ప్రిడిక్షన్ ఎర్రర్ అంటారు.

## Important Notation

| Symbol | Meaning |
|---|---|
| X | Input features |
| Y | Actual target |
| Ŷ | Predicted target |
| n | Number of observations |
| Model | Learned mathematical relationship |

---

# 🔄 07. Complete Machine Learning Workflow

This is the complete process followed in practical Machine Learning projects.

## Step-by-Step Workflow

| Step | Process | Explanation |
|---|---|---|
| 1 | Data Collection | Collect information |
| 2 | Data Understanding | Explore rows, columns and data types |
| 3 | Data Preprocessing | Handle missing values and duplicates |
| 4 | Feature Selection | Identify useful X and target Y |
| 5 | Train-Test Split | Divide the dataset |
| 6 | Model Selection | Choose an algorithm |
| 7 | Model Training | Train the algorithm |
| 8 | Prediction | Predict output values |
| 9 | Model Evaluation | Evaluate model performance |
| 10 | Deployment | Make the model available in an application |

## Workflow Diagram

```mermaid
flowchart TD
    A[Data Collection] --> B[Data Understanding]
    B --> C[Data Preprocessing]
    C --> D[Feature Selection X and Y]
    D --> E[Train-Test Split]
    E --> F[Model Selection]
    F --> G[Model Training]
    G --> H[Prediction]
    H --> I[Model Evaluation]
    I --> J[Deployment]
```

## Telugu Explanation

1. **Data Collection:** అవసరమైన డేటాను సేకరించడం.
2. **Data Understanding:** డేటాలోని వరుసలు, కాలమ్‌లు మరియు డేటా రకాలను అర్థం చేసుకోవడం.
3. **Data Preprocessing:** మిస్సింగ్ వాల్యూస్ మరియు డూప్లికేట్స్‌ను నిర్వహించడం.
4. **Feature Selection:** ఉపయోగకరమైన ఇన్‌పుట్ ఫీచర్స్‌ను ఎంచుకోవడం.
5. **Train-Test Split:** డేటాను ట్రైనింగ్ మరియు టెస్టింగ్ భాగాలుగా విభజించడం.
6. **Model Selection:** సరైన అల్గారిథమ్‌ను ఎంచుకోవడం.
7. **Model Training:** ఎంచుకున్న అల్గారిథమ్‌కు శిక్షణ ఇవ్వడం.
8. **Prediction:** కొత్త ఫలితాలను అంచనా వేయడం.
9. **Model Evaluation:** మోడల్ పనితీరును పరిశీలించడం.
10. **Deployment:** మోడల్‌ను అప్లికేషన్‌లో ఉపయోగించేలా చేయడం.

## AI Full-Stack Application Workflow

Example: House Price Prediction Application.

```mermaid
flowchart TD
    A[React Frontend] --> B[User Enters House Details]
    B --> C[FastAPI Backend]
    C --> D[Trained ML Model]
    D --> E[Price Prediction]
    E --> F[JSON API Response]
    F --> G[React Displays Result]
```

**తెలుగు వివరణ:**

React ద్వారా వినియోగదారు ఇంటి వివరాలను నమోదు చేస్తారు. ఆ వివరాలు FastAPI ద్వారా ట్రైన్డ్ మెషిన్ లెర్నింగ్ మోడల్‌కు చేరతాయి. మోడల్ ధరను అంచనా వేసి JSON రూపంలో ఫలితాన్ని పంపిస్తుంది. React ఆ ఫలితాన్ని వినియోగదారునికి చూపిస్తుంది.

---

# 🧮 08. Mathematical Foundations

Before learning advanced formulas, understand these mathematical concepts.

| Concept | Definition | ML Usage |
|---|---|---|
| Mean | Average of values | Data analysis |
| Variance | Measure of data spread | Understanding variation |
| Standard Deviation | Typical spread around mean | Data analysis and scaling |
| Probability | Chance of an event | Classification |
| Function | Relationship between inputs and outputs | Prediction |
| Error | Difference between actual and predicted | Evaluation |

## 1. Mean

Mean is the average of all numerical values.

### Formula

$$
\bar{x} = \frac{\sum x_i}{n}
$$

Where:

- x̄ = Mean.
- Σxi = Sum of all values.
- n = Number of observations.

### Manual Calculation

Dataset:

```python
X = [30, 40, 50, 60, 70]
```

Step 1: Add all values.

$$
30+40+50+60+70=250
$$

Step 2: Count values.

$$
n=5
$$

Step 3: Apply formula.

$$
\bar{x}=\frac{250}{5}=50
$$

**Answer = 50 Lakhs**

**తెలుగు వివరణ:**

అన్ని విలువలను కలిపి, మొత్తం విలువల సంఖ్యతో భాగిస్తే సగటు విలువ వస్తుంది. దానినే Mean అంటారు.

## 2. Prediction Error

$$
Error=Y-\hat{Y}
$$

Example:

$$
50-45=5
$$

**Answer = 5 Lakhs**

## Important Mathematical Concepts for Future Chapters

- Mean and variance.
- Standard deviation.
- Probability.
- Slope and intercept.
- Ordinary Least Squares.
- Cost and loss functions.
- Mean Squared Error.
- Gradient Descent.
- L1 and L2 regularization.
- Sigmoid and Softmax.
- Log loss.
- Confusion matrix.
- Precision, Recall and F1 Score.
- ROC and AUC.
- Bayes theorem.
- Euclidean and Manhattan distances.
- Entropy and Information Gain.
- Gini Impurity.
- Hyperplanes and margins.
- Centroids and clustering distances.

---

# 🐍 09. Python Implementation From Scratch

## Problem: House Price Prediction

We will calculate the slope and intercept manually using NumPy.

### Dataset

| Size (X) | Price (Y) |
|---:|---:|
| 800 | 30 |
| 1000 | 40 |
| 1200 | 50 |
| 1400 | 60 |
| 1600 | 70 |

Price is represented in lakhs.

## Mathematical Formulas

### Mean of X

$$
\bar{x}=\frac{\sum x_i}{n}
$$

### Mean of Y

$$
\bar{y}=\frac{\sum y_i}{n}
$$

### Slope

$$
m=\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}
{\sum (x_i-\bar{x})^2}
$$

### Intercept

$$
c=\bar{y}-m\bar{x}
$$

### Prediction

$$
\hat{y}=mx+c
$$

## Complete Python Code

```python
import numpy as np

# Step 1: Create dataset
X = np.array([800, 1000, 1200, 1400, 1600])

Y = np.array([30, 40, 50, 60, 70])

# Step 2: Calculate mean
mean_x = np.mean(X)
mean_y = np.mean(Y)

# Step 3: Calculate slope
numerator = np.sum(
    (X - mean_x) * (Y - mean_y)
)

denominator = np.sum(
    (X - mean_x) ** 2
)

slope = numerator / denominator

# Step 4: Calculate intercept
intercept = mean_y - (slope * mean_x)

# Step 5: Display model parameters
print("Slope:", slope)
print("Intercept:", intercept)

# Step 6: Predict new house price
new_size = 1300

prediction = slope * new_size + intercept

print("Predicted Price:", prediction, "Lakhs")
```

## Expected Output

```text
Slope: 0.05
Intercept: -10.0
Predicted Price: 55.0 Lakhs
```

## Code Explanation

| Code | Purpose |
|---|---|
| `np.array()` | Creates numerical arrays |
| `np.mean()` | Calculates average |
| `np.sum()` | Calculates total |
| `X - mean_x` | Calculates deviations |
| `** 2` | Squares values |
| `slope` | Measures relationship between X and Y |
| `intercept` | Starting value of the model |

**తెలుగు వివరణ:**

ఈ ప్రోగ్రామ్‌లో ముందుగా X మరియు Y డేటాను తయారు చేస్తాము. తర్వాత వాటి సగటు విలువలను లెక్కిస్తాము. ఆ విలువలను ఉపయోగించి Slope మరియు Intercept కనుగొంటాము. చివరగా కొత్త ఇంటి విస్తీర్ణాన్ని ఇచ్చి ధరను అంచనా వేస్తాము.

**Important:** This is a simple Linear Regression implementation using Ordinary Least Squares. Its complete mathematical explanation belongs to Chapter 02 and Chapter 03.

---

# ⚙️ 10. Scikit-learn Implementation

Now implement the same problem using Scikit-learn.

## Complete Python Code

```python
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

# Step 1: Create dataset
X = np.array([
    [800],
    [1000],
    [1200],
    [1400],
    [1600]
])

Y = np.array([30, 40, 50, 60, 70])

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.4,
    random_state=42
)

# Step 3: Create model
model = LinearRegression()

# Step 4: Train model
model.fit(X_train, y_train)

# Step 5: Make predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate model
print("Actual:", y_test)

print("Predicted:", y_pred)

print(
    "MAE:",
    mean_absolute_error(y_test, y_pred)
)

print(
    "R2 Score:",
    r2_score(y_test, y_pred)
)

# Step 7: Predict new house price
new_house = np.array([[1300]])

prediction = model.predict(new_house)

print("New House Price:", prediction[0], "Lakhs")
```

## Expected Output

```text
Actual: [40 70]
Predicted: [40. 70.]

MAE: 0.0
R2 Score: 1.0
New House Price: 55.0 Lakhs
```

## Important Scikit-learn Methods

| Method | Purpose |
|---|---|
| `train_test_split()` | Splits dataset |
| `LinearRegression()` | Creates model |
| `fit()` | Trains model |
| `predict()` | Generates predictions |
| `score()` | Returns model score |
| `mean_absolute_error()` | Calculates average absolute error |
| `r2_score()` | Calculates R² score |

**తెలుగు వివరణ:**

Scikit-learn అనేది మెషిన్ లెర్నింగ్ మోడల్స్‌ను సులభంగా రూపొందించడానికి ఉపయోగించే Python లైబ్రరీ.

- `fit()` ద్వారా మోడల్‌కు శిక్షణ ఇస్తాము.
- `predict()` ద్వారా కొత్త ఫలితాలను అంచనా వేస్తాము.
- `train_test_split()` ద్వారా డేటాను విభజిస్తాము.
- `mean_absolute_error()` ద్వారా అంచనా తప్పును కొలుస్తాము.

## How Scikit-learn Works Internally

When we call:

```python
model.fit(X_train, y_train)
```

Scikit-learn:

1. Receives input features and target values.
2. Runs the selected algorithm.
3. Estimates model parameters.
4. Stores the learned parameters.
5. Makes the trained model available for prediction.

**Important:** In real projects, preprocessing must be fitted only on training data. Use pipelines to avoid data leakage.

**Note:** A 60/40 split is used here to leave two test records in this tiny educational dataset. The perfect score is not evidence of real-world accuracy.

---

# 🔗 11. Formula-to-Code Mapping

| Mathematical Concept | Formula / Idea | Python Code | Purpose |
|---|---|---|---|
| Mean | $\frac{\sum x}{n}$ | `np.mean()` | Average |
| Sum | $\sum x$ | `np.sum()` | Total |
| Prediction | $f(X)$ | `model.predict()` | Generate output |
| Error | $Y-\hat{Y}$ | `y_test-y_pred` | Prediction difference |
| Training | Learn parameters | `model.fit()` | Model learning |
| Data Splitting | Training / Testing | `train_test_split()` | Separate datasets |
| Evaluation | Compare actual and predicted | `mean_absolute_error()` | Measure error |

---

# ⚖️ 12. Advantages and Disadvantages

## Advantages

- Automates repetitive tasks.
- Identifies hidden patterns.
- Helps in decision-making.
- Handles large datasets.
- Supports prediction and classification.
- Can improve through useful new data and retraining.

## Disadvantages

- Requires suitable data.
- Can produce incorrect predictions.
- May be computationally expensive.
- Can inherit bias from training data.
- Requires monitoring and maintenance.

## When to Use Machine Learning

- Historical data contains useful patterns.
- Writing all rules manually is difficult.
- Prediction or classification is required.
- Data-driven automation is useful.

## When Not to Use Machine Learning

- Simple fixed rules solve the problem.
- Data is insufficient or unsuitable.
- Incorrect predictions cannot be safely managed.
- Learning from data is unnecessary.

**తెలుగు వివరణ:**

డేటాలో ఉపయోగకరమైన నమూనాలు ఉన్నప్పుడు, భవిష్యత్తు ఫలితాలను అంచనా వేయాల్సినప్పుడు మెషిన్ లెర్నింగ్ ఉపయోగపడుతుంది.

కానీ సాధారణ నియమాలతోనే సమస్యను పరిష్కరించగలిగితే, అవసరం లేకుండా మెషిన్ లెర్నింగ్ ఉపయోగించాల్సిన అవసరం లేదు.

---

# 🌍 13. Real-world Applications

| Application | Input Features (X) | Output (Y) |
|---|---|---|
| House Price Prediction | Size, bedrooms, location | Price |
| Delivery Prediction | Distance, traffic, weather | Delivery time |
| Customer Churn | Activity, subscription | Churn / No Churn |
| Spam Detection | Email features | Spam / Not Spam |
| Customer Segmentation | Purchase history | Customer group |
| Recommendation System | User and product behavior | Recommended product |

**తెలుగు వివరణ:**

- House Price Prediction: ఇంటి విస్తీర్ణం, గదుల సంఖ్య ఆధారంగా ధరను అంచనా వేయడం.
- Delivery Prediction: దూరం మరియు ట్రాఫిక్ ఆధారంగా డెలివరీ సమయాన్ని అంచనా వేయడం.
- Customer Churn: సేవను వదిలివేసే కస్టమర్లను గుర్తించడం.
- Spam Detection: అనవసరమైన ఇమెయిల్స్‌ను గుర్తించడం.
- Customer Segmentation: కస్టమర్లను వారి కొనుగోలు అలవాట్ల ఆధారంగా సమూహాలుగా విభజించడం.
- Recommendation System: వినియోగదారుల అభిరుచులకు తగిన ఉత్పత్తులను సూచించడం.

---

# 💼 14. Interview Questions

## Beginner-Level Questions

### Q1. What is Machine Learning?

**Answer:** Machine Learning is a subset of AI that enables computers to learn patterns from data and make predictions without explicitly programming every rule.

### Q2. What is the difference between AI and ML?

**Answer:** AI is the broader field of intelligent machines. ML is a subset of AI that learns from data.

### Q3. What are features?

**Answer:** Features are independent input variables used to predict an output.

### Q4. What is a target variable?

**Answer:** A target is the dependent variable that the model tries to predict.

### Q5. Why do we split data into training and testing?

**Answer:** Training data teaches the model, while testing data checks its performance on unseen examples.

## Intermediate-Level Questions

### Q6. Difference between Regression and Classification?

**Answer:** Regression predicts numerical values, whereas classification predicts categories.

### Q7. What is Overfitting?

**Answer:** Overfitting occurs when a model learns training data too closely and performs poorly on unseen data.

### Q8. What is the purpose of random_state?

**Answer:** It makes randomized operations reproducible when the same data and settings are used.

## Scenario-Based Questions

### Q9. You are building a house price prediction model. What are X and Y?

**Answer:**

- X = House size, bedrooms and location.
- Y = House price.
- Problem type = Regression.

### Q10. You are developing an email spam detector. Which ML type would you use?

**Answer:**

- Supervised Learning.
- Classification.
- X = Email features.
- Y = Spam or Not Spam.

---

# ✍️ 15. Practice Exercises

Try to solve these questions yourself before checking solutions.

## A. Conceptual Questions

1. Explain AI, ML and DL with one real-world example each.
2. Explain the difference between supervised and unsupervised learning.

## B. Manual Calculation Problems

### Problem 1 — Mean

Calculate the mean of:

```python
[10, 20, 30, 40, 50]
```

### Problem 2 — Identify X and Y

| Study Hours | Exam Score |
|---:|---:|
| 2 | 40 |
| 4 | 55 |
| 6 | 70 |
| 8 | 85 |

Identify:

- Independent variable.
- Dependent variable.

## C. Python Coding Exercises

1. Create a NumPy array containing five student marks. Calculate its mean, maximum and minimum.
2. Create a dataset with house size and price. Separate X and Y using NumPy.

## D. Mini Project — Student Marks Prediction

**Objective:** Predict student marks based on study hours.

Requirements:

1. Create a dataset.
2. Identify features and target.
3. Split training and testing data.
4. Train a Linear Regression model.
5. Predict marks.
6. Evaluate model performance.

**Rule:** Exercise solutions should be requested separately.

**తెలుగు సూచన:**

ముందుగా మీరే ప్రశ్నలకు సమాధానాలు ప్రయత్నించండి. అవసరమైనప్పుడు మాత్రమే పరిష్కారాలను చూడండి. ఇలా సాధన చేయడం వల్ల మీకు విషయాలు బాగా గుర్తుంటాయి.

---

# 📌 16. Quick Revision

## Important Definitions

| Term | Remember This |
|---|---|
| AI | Making machines intelligent |
| ML | Learning patterns from data |
| DL | Learning using neural networks |
| Supervised Learning | Learning with labeled data |
| Unsupervised Learning | Finding patterns without labels |
| Reinforcement Learning | Learning through rewards and penalties |
| Semi-Supervised Learning | Learning with labeled and unlabeled data |
| Features (X) | Inputs |
| Target (Y) | Output |
| Training | Learning from data |
| Testing | Checking performance |
| Prediction | Estimating output |
| Overfitting | Memorizing training data |
| Underfitting | Failing to learn patterns |

## Important Formulas

### Mean

$$
\bar{x}=\frac{\sum x_i}{n}
$$

### Prediction Error

$$
Error=Y-\hat{Y}
$$

### Percentage

$$
Percentage=\frac{Part}{Total}\times100
$$

### Training Records

$$
Training=Total\times Training\ Ratio
$$

### Testing Records

$$
Testing=Total\times Testing\ Ratio
$$

## Important Python Methods

```python
# NumPy
np.array()
np.mean()
np.sum()
np.max()
np.min()

# Scikit-learn
train_test_split()
LinearRegression()
model.fit()
model.predict()
model.score()

# Evaluation
mean_absolute_error()
r2_score()
```

## Five Important Takeaways

1. AI is the broader field; ML is a subset of AI.
2. DL is a subset of ML.
3. Features are inputs (X); target is output (Y).
4. Training data teaches the model; testing data checks generalization.
5. Machine Learning projects follow a structured workflow from data collection to deployment.

---

# 🧠 17. Memory Tricks

| Concept | Easy Memory Trick |
|---|---|
| AI | Intelligence |
| ML | Learning |
| DL | Neural Networks |
| Features | Input |
| Target | Output |
| Training | Teaching |
| Testing | Checking |
| Prediction | Estimating output |
| Regression | Number |
| Classification | Category |
| Clustering | Grouping |
| Overfitting | Memorizing |
| Underfitting | Not learning enough |

### Telugu Memory Tricks

| Concept | గుర్తుంచుకోవడానికి సులభమైన విధానం |
|---|---|
| AI | తెలివైన యంత్రాలు |
| ML | డేటా నుండి నేర్చుకోవడం |
| DL | న్యూరల్ నెట్‌వర్క్‌ల ద్వారా నేర్చుకోవడం |
| Features | ఇన్‌పుట్ |
| Target | అవుట్‌పుట్ |
| Training | నేర్పించడం |
| Testing | పరీక్షించడం |
| Prediction | అంచనా వేయడం |
| Regression | సంఖ్యను అంచనా వేయడం |
| Classification | వర్గాన్ని గుర్తించడం |
| Clustering | సమూహాలుగా విభజించడం |
| Overfitting | డేటాను ఎక్కువగా గుర్తుంచుకోవడం |
| Underfitting | సరైన నమూనాలను నేర్చుకోలేకపోవడం |

### Super Easy Revision

```text
AI = Intelligence
ML = Learning from Data
DL = Deep Neural Networks

X = Input
Y = Output

Training = Learn
Testing = Check
Prediction = Predict
Evaluation = Measure

Regression = Numbers
Classification = Categories
Clustering = Groups
```

---

# 📚 18. Learning Resources

| Resource | Link |
|---|---|
| Scikit-learn Getting Started | https://scikit-learn.org/stable/getting_started.html |
| Google ML Crash Course | https://developers.google.com/machine-learning/crash-course |
| Kaggle Intro to ML | https://www.kaggle.com/learn/intro-to-machine-learning |
| StatQuest YouTube | https://www.youtube.com/@statquest |
| CampusX YouTube | https://www.youtube.com/@campusx-official |

For chapter-specific Telugu tutorials and GitHub handwritten notes, verify the video and repository before using them.

---

# 🎯 19. Self-Assessment Checklist

Use this checklist to check your understanding.

- [ ] I understand Machine Learning.
- [ ] I understand AI vs ML vs DL.
- [ ] I understand the four ML learning approaches.
- [ ] I understand Regression vs Classification.
- [ ] I understand Features (X) and Target (Y).
- [ ] I understand Training and Testing data.
- [ ] I understand Overfitting and Underfitting.
- [ ] I understand Training, Prediction and Evaluation.
- [ ] I understand the complete ML workflow.
- [ ] I can calculate Mean manually.
- [ ] I can calculate a simple prediction error.
- [ ] I can create NumPy arrays.
- [ ] I can implement a basic model using Python.
- [ ] I can train a model using Scikit-learn.
- [ ] I can explain the house price prediction example.

---

# 🏁 Chapter 01 — Completed

**Chapter:** Introduction to Machine Learning

**Main Topics:**

- AI vs ML vs DL.
- Types of Machine Learning.
- Regression and Classification.
- Features (X) and Target (Y).
- Training and Testing.
- Prediction and Evaluation.
- Machine Learning Workflow.
- Mathematical Foundations.
- Python and Scikit-learn.

## Next Chapter

**Chapter 02 — Linear Regression**

Topics to learn:

- What is Linear Regression?
- Why Linear Regression is required.
- Linear equation.
- Slope and Intercept.
- Ordinary Least Squares.
- Cost Function.
- Mean Squared Error.
- Manual calculations.
- Python implementation.
- Scikit-learn implementation.

---

# 🚀 Learning Commands

| Command | Action |
|---|---|
| `NEXT` | Start next chapter |
| `EXPLAIN` | Simple Telugu explanation |
| `FORMULA` | Mathematical explanation |
| `WHY` | Understand why |
| `CALCULATION` | Manual calculations |
| `CODE` | Python code explanation |
| `VISUALIZE` | Graphical understanding |
| `PRACTICE` | Practice exercises |
| `SOLUTION` | Exercise solutions |
| `REVISION` | Quick revision |
| `INTERVIEW` | Interview preparation |
| `PROJECT` | Practical project |
| `NOTES` | Generate README notes |
| `RESOURCES` | Verified learning resources |

**Learning Rule:** One chapter at a time. Complete the current chapter before moving to the next chapter.

**Keep Learning. Keep Practicing. Build Real Projects.** 🚀