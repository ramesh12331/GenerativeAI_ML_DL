

# 📘 అధ్యాయం 21: Machine Learning లో Clustering

## 🎯 1. ఈ అధ్యాయంలో ఏమి నేర్చుకుంటాం?

ఈ అధ్యాయం పూర్తయ్యేసరికి మీరు క్రింది విషయాలను అర్థం చేసుకుంటారు:

- Clustering అంటే ఏమిటి?
- Supervised Learning మరియు Unsupervised Learning మధ్య తేడా.
- K-Means Clustering.
- Centroid ఎలా లెక్కించాలి?
- SSE మరియు Inertia అంటే ఏమిటి?
- Elbow Method ద్వారా K ఎలా ఎంచుకోవాలి?
- Silhouette Score అంటే ఏమిటి?
- Hierarchical Clustering.
- Dendrogram అంటే ఏమిటి?
- DBSCAN ఎలా పనిచేస్తుంది?
- Python మరియు Scikit-learn ఉపయోగించి Clustering అమలు చేయడం.

---

## 🧠 2. Clustering అంటే ఏమిటి?

**Clustering అనేది Unsupervised Machine Learning పద్ధతి.**

ఇది ఒకే విధమైన లక్షణాలు ఉన్న Data Points ను ఒకే సమూహంలోకి చేర్చుతుంది.

దీని ముఖ్యమైన ఉద్దేశ్యం:

- ఒకే Cluster లో ఉన్న Data Points ఒకదానికొకటి దగ్గరగా ఉండాలి.
- వేర్వేరు Clusters లో ఉన్న Data Points ఒకదానికొకటి భిన్నంగా ఉండాలి.

### సులభమైన ఉదాహరణ

ఒక Shopping Mall లో 100 మంది Customers ఉన్నారని అనుకుందాం.

వారి గురించి ముందుగానే ఎలాంటి Categories ఇవ్వలేదు.

Clustering ద్వారా వారిని మూడు గ్రూపులుగా విభజించవచ్చు.

| Cluster | Customer రకం |
|---|---|
| Cluster 1 | ఎక్కువ ఖర్చు చేసే Customers |
| Cluster 2 | మధ్యస్థంగా ఖర్చు చేసే Customers |
| Cluster 3 | తక్కువ ఖర్చు చేసే Customers |

ఇక్కడ మనం ముందుగానే Target Labels ఇవ్వలేదు. Algorithm స్వయంగా Data లోని Patterns ను గుర్తిస్తుంది.

**గుర్తుంచుకోండి:** Clustering సమూహాలను గుర్తిస్తుంది. ఆ సమూహాలకు వ్యాపారపరమైన అర్థం ఏమిటో మనం విశ్లేషించాలి.

---

## 🔍 3. Supervised vs Unsupervised Learning

| Supervised Learning | Unsupervised Learning |
|---|---|
| Labels ఉన్న Data ఉపయోగిస్తుంది | Labels లేని Data ఉపయోగిస్తుంది |
| Input X మరియు Target Y ఉంటాయి | సాధారణంగా Target Y ఉండదు |
| తెలిసిన సమాధానాల నుంచి నేర్చుకుంటుంది | Data లోని Patterns గుర్తిస్తుంది |
| Regression, Classification | Clustering, Dimensionality Reduction |
| House Price Prediction | Customer Grouping |

### Supervised Learning ఉదాహరణలు

- ఇంటి ధర అంచనా వేయడం.
- Email Spam కాదా గుర్తించడం.
- Customer ఒక సేవను వదిలి వెళ్తాడా అంచనా వేయడం.

### Unsupervised Learning ఉదాహరణలు

- Customers ను గ్రూపులుగా విభజించడం.
- ఒకే విధమైన Documents ను గ్రూప్ చేయడం.
- Shopping Patterns గుర్తించడం.

---

## 🧩 4. Clustering లో ముఖ్యమైన పదాలు

| పదం | అర్థం |
|---|---|
| Cluster | ఒకే విధమైన Data Points సమూహం |
| Centroid | ఒక Cluster యొక్క కేంద్ర స్థానం |
| K | మనకు కావలసిన Clusters సంఖ్య |
| Distance | రెండు Data Points మధ్య దూరం |
| Inertia | Points మరియు వాటి Centroids మధ్య Squared Distances మొత్తం |
| Noise | ఏ Density Cluster లోనూ చేరని Point |
| Outlier | మిగతా Data తో పోలిస్తే చాలా భిన్నమైన Point |
| Dendrogram | Clusters ఎలా కలుస్తాయో చూపే Tree Diagram |

---

# 🔵 5. K-Means Clustering

K-Means అనేది Unsupervised Learning Algorithm.

ఇది Data ను K సమూహాలుగా విభజిస్తుంది.

ఇక్కడ K అంటే మనం సృష్టించాలనుకుంటున్న Clusters సంఖ్య.

### ఉదాహరణ

Customers ను మూడు గ్రూపులుగా విభజించాలనుకుంటే:

\[
K=3
\]

Algorithm మూడు Clusters సృష్టించడానికి ప్రయత్నిస్తుంది.

### ⚙️ 5.1 K-Means ఎలా పనిచేస్తుంది?

<AsyncImage query="K means clustering algorithm five steps initialize centroids assign points update centroids repeat educational diagram" aspectRatio="16:9" width="100%" />

1. ముందుగా K విలువను ఎంచుకోవాలి.
2. K Centroids ను ప్రారంభించాలి.
3. ప్రతి Data Point ను దగ్గరలో ఉన్న Centroid కు కేటాయించాలి.
4. ప్రతి Cluster కు కొత్త Centroid లెక్కించాలి.
5. Centroids మార్పు ఆగే వరకు ఈ ప్రక్రియను పునరావృతం చేయాలి.

### 🧮 5.2 Centroid Formula

Centroid అంటే ఒక Cluster లోని అన్ని Data Points యొక్క Mean Position.

\[
\mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i
\]

ఇక్కడ:

- \(\mu_k\) = k వ Cluster యొక్క Centroid.
- \(C_k\) = ఆ Cluster లోని Data Points.
- \(|C_k|\) = ఆ Cluster లోని Points సంఖ్య.
- \(x_i\) = ఒక్కొక్క Data Point.

### ✏️ 5.3 Centroid ను చేతితో లెక్కించడం

మన దగ్గర మూడు Data Points ఉన్నాయని అనుకుందాం.

| Point | X | Y |
|---|---:|---:|
| A | 2 | 3 |
| B | 4 | 5 |
| C | 6 | 7 |

Centroid ను లెక్కిద్దాం.

**Step 1: X Mean**

\[
X_{mean}=\frac{2+4+6}{3}=4
\]

**Step 2: Y Mean**

\[
Y_{mean}=\frac{3+5+7}{3}=5
\]

**Final Centroid:**

\[
\boxed{(4,5)}
\]

అంటే ఈ మూడు Points యొక్క Centroid (4, 5).

### 📐 5.4 Euclidean Distance

K-Means లో దగ్గరలో ఉన్న Centroid ను గుర్తించడానికి సాధారణంగా Euclidean Distance ఉపయోగిస్తారు.

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

ఉదాహరణ:

Point A = (2, 3)

Centroid = (4, 5)

\[
d=\sqrt{(4-2)^2+(5-3)^2}
\]

\[
d=\sqrt{4+4}
\]

\[
\boxed{d=2.828}
\]

ఈ విధంగా ప్రతి Point ఏ Centroid కు దగ్గరగా ఉందో గుర్తిస్తారు.

### 🎯 5.5 K-Means Objective Function (SSE)

K-Means తన Clusters లోని Points మరియు వాటి Centroids మధ్య Squared Distances మొత్తాన్ని తగ్గించడానికి ప్రయత్నిస్తుంది.

\[
SSE=\sum_{k=1}^{K}\sum_{x_i\in C_k}
||x_i-\mu_k||^2
\]

Scikit-learn లో దీనిని **Inertia** అని కూడా అంటారు.

- Inertia తక్కువగా ఉంటే Points వాటి Centroids కు దగ్గరగా ఉన్నాయని అర్థం.
- K పెరిగే కొద్దీ Inertia సాధారణంగా తగ్గుతుంది.
- Inertia చాలా తక్కువగా ఉందని మాత్రమే Model మంచిదని చెప్పలేం.

---

## 📊 6. Elbow Method ద్వారా K ఎంచుకోవడం

K-Means లో ముఖ్యమైన ప్రశ్న:

**ఎన్ని Clusters సృష్టించాలి?**

దీనికి Elbow Method ఉపయోగించవచ్చు.

### Steps

1. K = 1 తో K-Means అమలు చేయాలి.
2. Inertia లెక్కించాలి.
3. K = 2, 3, 4, 5 ఇలా పెంచుతూ లెక్కించాలి.
4. K మరియు Inertia మధ్య Graph గీయాలి.
5. Inertia తగ్గుదల నెమ్మదించే మలుపును గుర్తించాలి.

<AsyncImage query="Elbow method K means inertia curve optimal number clusters elbow point educational graph" aspectRatio="16:9" width="100%" />

ఆ మలుపును Elbow Point అంటారు.

### ఉదాహరణ

| K | Inertia |
|---:|---:|
| 1 | 1000 |
| 2 | 600 |
| 3 | 300 |
| 4 | 250 |
| 5 | 220 |
| 6 | 200 |

K = 3 తరువాత Inertia తగ్గుదల తక్కువగా ఉంది.

కాబట్టి K = 3 ఒక మంచి ఎంపిక కావచ్చు.

**గమనిక:** ప్రతి Dataset లో స్పష్టమైన Elbow Point కనిపించకపోవచ్చు. ఇది ఒక అంచనా పద్ధతి మాత్రమే.

---

## 📏 7. Silhouette Score

Silhouette Score అనేది ఒక Data Point తన Cluster లో ఎంత బాగా సరిపోతుందో, పక్కనున్న ఇతర Clusters తో పోలిస్తే ఎంత బాగా వేరుగా ఉందో కొలుస్తుంది.

ఇది రెండు విషయాలను పరిశీలిస్తుంది:

- అదే Cluster లోని Points కు ఎంత దగ్గరగా ఉంది?
- దగ్గరలో ఉన్న ఇతర Cluster కు ఎంత దూరంలో ఉంది?

### Formula

\[
s=\frac{b-a}{\max(a,b)}
\]

ఇక్కడ:

- \(a\) = అదే Cluster లోని Points కు సగటు దూరం.
- \(b\) = దగ్గరలో ఉన్న వేరే Cluster లోని Points కు సగటు దూరం.

### Score అర్థం

| Score | అర్థం |
|---:|---|
| +1 కు దగ్గరగా | Clusters బాగా వేరుగా ఉన్నాయి |
| 0 దగ్గరగా | Clusters మధ్య Overlap ఉండవచ్చు |
| Negative | Point తప్పు Cluster లో ఉండవచ్చు |

ప్రతి Point యొక్క Silhouette Score సగటును తీసుకుంటే మొత్తం Dataset యొక్క Score లభిస్తుంది.

**గుర్తుంచుకోండి:** ఎక్కువ Silhouette Score సాధారణంగా మంచిది. కానీ Dataset స్వభావం మరియు ఉపయోగాన్ని కూడా పరిశీలించాలి.

---

# 🌳 8. Hierarchical Clustering

Hierarchical Clustering అనేది Clusters మధ్య సంబంధాలను ఒక క్రమబద్ధమైన నిర్మాణంగా చూపించే పద్ధతి.

K-Means తో పోలిస్తే, ఇందులో Clusters ఎలా కలుస్తాయో Tree రూపంలో పరిశీలించవచ్చు.

దీనిలో రెండు ప్రధాన పద్ధతులు ఉన్నాయి.

### 8.1 Agglomerative Clustering

ఇది Bottom-Up పద్ధతి.

1. మొదట ప్రతి Data Point ఒక ప్రత్యేక Cluster గా ఉంటుంది.
2. దగ్గరగా ఉన్న రెండు Clusters ను గుర్తిస్తుంది.
3. వాటిని ఒక Cluster గా కలుపుతుంది.
4. కావలసిన Clusters సంఖ్య మిగిలే వరకు కొనసాగుతుంది.

### 8.2 Divisive Clustering

ఇది Top-Down పద్ధతి.

1. మొదట మొత్తం Data ఒకే Cluster గా ఉంటుంది.
2. ఆ Cluster ను చిన్న Clusters గా విభజిస్తుంది.
3. అవసరమైన నిర్మాణం వచ్చే వరకు విభజన కొనసాగుతుంది.

### 8.3 Dendrogram

Dendrogram అనేది Clusters ఎలా కలిశాయో చూపించే Tree లాంటి Diagram.

<AsyncImage query="hierarchical agglomerative clustering dendrogram educational labeled diagram" aspectRatio="16:9" width="100%" />

Dendrogram పై ఒక స్థాయిలో గీత గీసి ఎన్ని Clusters కావాలో నిర్ణయించవచ్చు.

### 8.4 Linkage Methods

| Linkage | అర్థం |
|---|---|
| Single | రెండు Clusters మధ్య కనిష్ఠ దూరం |
| Complete | రెండు Clusters మధ్య గరిష్ఠ దూరం |
| Average | అన్ని Pairwise Distances యొక్క సగటు |
| Ward | Within-Cluster Variance లో పెరుగుదల అతి తక్కువగా ఉండే విధంగా కలపడం |

Ward Linkage సాధారణంగా Euclidean Distance తో ఉపయోగిస్తారు.

### ప్రయోజనాలు

- మొదటే Final Clusters సంఖ్య నిర్ణయించాల్సిన అవసరం లేదు.
- Dendrogram ద్వారా సంబంధాలను అర్థం చేసుకోవచ్చు.
- Hierarchical Structures పరిశీలించడానికి ఉపయోగపడుతుంది.

### నష్టాలు

- పెద్ద Datasets పై ఎక్కువ Computational Time అవసరం కావచ్చు.
- ఒకసారి చేసిన Merge నిర్ణయాన్ని సాధారణంగా వెనక్కి మార్చరు.
- Distance మరియు Linkage ఎంపికలపై ఫలితాలు ఆధారపడతాయి.

---

# 🔴 9. DBSCAN Clustering

DBSCAN పూర్తి పేరు:

**Density-Based Spatial Clustering of Applications with Noise.**

ఇది Data Points యొక్క Density ఆధారంగా Clusters ను గుర్తిస్తుంది.

K-Means లాగా ముందుగానే Clusters సంఖ్య ఇవ్వాల్సిన అవసరం లేదు.

ఇది Noise Points ను కూడా గుర్తించగలదు. అలాగే అసమాన ఆకారాల్లో ఉన్న Clusters ను కూడా గుర్తించగలదు.

### 9.1 ముఖ్యమైన Parameters

| Parameter | అర్థం |
|---|---|
| eps | Neighborhood లో పరిశీలించే గరిష్ఠ దూరం |
| min_samples | Dense Region ఏర్పడటానికి అవసరమైన కనీస Points సంఖ్య |
| labels | Algorithm ఇచ్చే Cluster Labels |

### 9.2 DBSCAN లో మూడు రకాల Points

<AsyncImage query="DBSCAN clustering core points border points noise points eps min samples educational diagram" aspectRatio="16:9" width="100%" />

**1. Core Point**

తన eps Neighborhood లో కనీసం `min_samples` Points కలిగి ఉండే Point. ఇందులో ఆ Point కూడా లెక్కించబడుతుంది.

**2. Border Point**

తన చుట్టూ Core Point అయ్యేంత Points లేకపోయినా, ఒక Core Point యొక్క Neighborhood లో ఉండే Point.

**3. Noise Point**

ఏ Cluster లోనూ చేరని Point.

Scikit-learn లో Noise Point కు సాధారణంగా `-1` Label ఇస్తారు.

### 9.3 DBSCAN ప్రయోజనాలు

- ముందుగానే Clusters సంఖ్య ఇవ్వాల్సిన అవసరం లేదు.
- Noise మరియు Outliers ను గుర్తించగలదు.
- అసమాన ఆకారాల్లో ఉన్న Clusters ను గుర్తించగలదు.
- Density ఆధారంగా Clustering చేస్తుంది.

### 9.4 DBSCAN నష్టాలు

- సరైన `eps` ఎంచుకోవడం కష్టంగా ఉండవచ్చు.
- Parameters మారితే ఫలితాలు మారవచ్చు.
- వేర్వేరు Density ఉన్న Clusters ను గుర్తించడం కష్టమవుతుంది.
- High-Dimensional Data లో Distance ఆధారిత పద్ధతులు సమస్యలను ఎదుర్కొనవచ్చు.

---

# ⚖️ 10. K-Means vs Hierarchical vs DBSCAN

| Feature | K-Means | Hierarchical | DBSCAN |
|---|---|---|---|
| Learning Type | Unsupervised | Unsupervised | Unsupervised |
| Cluster సంఖ్య | K ఇవ్వాలి | Hierarchy నుంచి ఎంచుకోవచ్చు | ముందుగా అవసరం లేదు |
| Cluster ఆకారం | Compact Groups కు అనుకూలం | Linkage పై ఆధారపడుతుంది | అసమాన ఆకారాలు కూడా |
| Noise Detection | ప్రత్యేకంగా లేదు | ప్రత్యేకంగా లేదు | ఉంది |
| ప్రధాన భావన | Centroids | Tree Hierarchy | Density |
| Parameters | K, n_init | n_clusters, linkage | eps, min_samples |

### ఏ Algorithm ఎప్పుడు ఉపయోగించాలి?

- **K-Means:** Compact Groups ఉంటాయని భావించినప్పుడు, K అంచనా వేయగలిగినప్పుడు.
- **Hierarchical:** Clusters మధ్య సంబంధాలను Tree రూపంలో చూడాలనుకున్నప్పుడు.
- **DBSCAN:** అసమాన ఆకారాలు ఉన్న Clusters మరియు Noise Points గుర్తించాలనుకున్నప్పుడు.

---

# 🐍 11. Python Environment Setup

అవసరమైన Libraries Install చేయండి:

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```

Libraries Import చేయండి:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
```

---

# 💻 12. K-Means Practical Implementation

### Step 1: Dataset తయారు చేయడం

```python
from sklearn.datasets import make_blobs

X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=0.60,
    random_state=42
)

print(X.shape)
```

ఇక్కడ `y` అనేది Dataset తయారు చేసినప్పుడు వచ్చిన అసలు Labels. K-Means Training కోసం మనం వాటిని ఉపయోగించడం లేదు.

### Step 2: Dataset Visualize చేయడం

```python
plt.scatter(X[:, 0], X[:, 1])

plt.title("Original Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()
```

### Step 3: StandardScaler ఉపయోగించడం

```python
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

Features వేర్వేరు Numerical Ranges లో ఉన్నప్పుడు Scaling ఉపయోగపడుతుంది.

### Step 4: K-Means అమలు చేయడం

```python
kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    random_state=42
)

kmeans.fit(X_scaled)

labels = kmeans.labels_

print("Cluster Labels:")
print(labels)

print("Inertia:", kmeans.inertia_)
```

### Step 5: Clusters Visualize చేయడం

```python
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis"
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()

plt.show()
```

### Step 6: Silhouette Score లెక్కించడం

```python
score = silhouette_score(X_scaled, labels)

print("Silhouette Score:", score)
```

---

# 📈 13. Elbow Method – Python Implementation

```python
inertia_values = []

K_values = range(1, 11)

for k in K_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertia_values.append(model.inertia_)

plt.plot(
    K_values,
    inertia_values,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.xticks(K_values)
plt.show()
```

**వివరణ:** మరిన్ని Clusters జోడించినప్పుడు Inertia తగ్గుదల ఎక్కడ నెమ్మదిస్తుందో పరిశీలించాలి.

---

# 🌳 14. Hierarchical Clustering – Python Implementation

```python
from sklearn.cluster import AgglomerativeClustering

model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

labels_h = model.fit_predict(X_scaled)

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels_h,
    cmap="viridis"
)

plt.title("Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()
```

### Dendrogram Implementation

```python
from scipy.cluster.hierarchy import dendrogram, linkage

Z = linkage(
    X_scaled[:30],
    method="ward"
)

plt.figure(figsize=(12, 6))

dendrogram(Z)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")

plt.show()
```

Dendrogram స్పష్టంగా కనిపించడానికి ఇక్కడ 30 Data Points మాత్రమే తీసుకున్నాం.

---

# 🔴 15. DBSCAN – Python Implementation

```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(
    eps=0.3,
    min_samples=5
)

labels_db = dbscan.fit_predict(X_scaled)

print("DBSCAN Labels:")
print(labels_db)

print("Unique Labels:")
print(np.unique(labels_db))

print("Noise Points:", np.sum(labels_db == -1))
```

### DBSCAN Clusters Visualize చేయడం

```python
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels_db,
    cmap="viridis"
)

plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()
```

**గమనిక:** ఇక్కడ `eps` ఉదాహరణ కోసం మాత్రమే తీసుకున్నాం. Dataset ఆధారంగా దాన్ని పరీక్షించి ఎంచుకోవాలి. Parameters ను బట్టి DBSCAN ఒక Cluster, అనేక Clusters లేదా ఎక్కువ Noise Points ను గుర్తించవచ్చు.

---

# 🧠 16. ముఖ్యమైన Hyperparameters

| Algorithm | Parameter | ఉపయోగం |
|---|---|---|
| K-Means | n_clusters | Clusters సంఖ్య |
| K-Means | init | Centroid ప్రారంభ పద్ధతి |
| K-Means | n_init | ప్రారంభ ప్రయత్నాల సంఖ్య |
| K-Means | max_iter | గరిష్ఠ Iterations |
| K-Means | random_state | ఫలితాలను పునరుత్పత్తి చేయడం |
| Hierarchical | n_clusters | కావలసిన Clusters సంఖ్య |
| Hierarchical | linkage | Clusters కలిపే విధానం |
| DBSCAN | eps | Neighborhood Radius |
| DBSCAN | min_samples | కనీస Neighborhood Points సంఖ్య |

---

# ⚠️ 17. సాధారణంగా జరిగే తప్పులు

1. Distance ఆధారిత Clustering ముందు Features ను Scale చేయకపోవడం.
2. సరైన K ఎంచుకోకుండా Model అమలు చేయడం.
3. Inertia తక్కువగా ఉంటేనే Clustering మంచిదని భావించడం.
4. అసమాన Cluster ఆకారాలకు K-Means ను ఉపయోగించడం.
5. Outliers ను పట్టించుకోకపోవడం.
6. DBSCAN లో `eps` విలువను పరీక్షించకుండా ఎంచుకోవడం.
7. Cluster Numbers కు ముందుగానే అర్థం ఉందని భావించడం.
8. Synthetic Dataset Labels ను Unsupervised Training కు అవసరమైన Labels గా భావించడం.
9. Business Problem అర్థం చేసుకోకుండా Clustering చేయడం.
10. Train/Test Evaluation అవసరమైనప్పుడు Preprocessing లో Data Leakage జరగకుండా చూసుకోకపోవడం.

---

# 🏢 18. Real-World Applications

| Industry | ఉపయోగం |
|---|---|
| E-commerce | Customer Segmentation |
| Banking | Transaction Patterns పరిశీలించడం |
| Healthcare | ఒకే లక్షణాలు ఉన్న Records ను గ్రూప్ చేయడం |
| Marketing | Customer Behavior Analysis |
| Social Media | ఒకే విధమైన Content ను గ్రూప్ చేయడం |
| Retail | Products ను గ్రూప్ చేయడం |
| Computer Vision | Image Segmentation |
| Cybersecurity | అసాధారణ Activity Patterns గుర్తించడం |

---

# 🧪 19. Mini Project – Customer Segmentation

### Project Goal

Customers ను వారి Annual Income మరియు Spending Score ఆధారంగా గ్రూపులుగా విభజించడం.

### Dataset

`customers.csv` అనే File సృష్టించండి.

```csv
CustomerID,AnnualIncome,SpendingScore
1,15000,20
2,18000,25
3,25000,30
4,45000,50
5,48000,55
6,60000,65
7,85000,85
8,90000,90
9,95000,95
```

### Implementation

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("customers.csv")

X = df[
    ["AnnualIncome", "SpendingScore"]
]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print(df)

plt.scatter(
    df["AnnualIncome"],
    df["SpendingScore"],
    c=df["Cluster"],
    cmap="viridis"
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")

plt.show()
```

### Project Tasks

- K = 2, 3, 4, 5 ప్రయత్నించండి.
- Inertia ను పోల్చండి.
- సరైన Clusters ఉన్నప్పుడు Silhouette Score లెక్కించండి.
- K-Means మరియు DBSCAN ను పోల్చండి.
- అసలు Features ఆధారంగా Customer Groups ను వివరించండి.
- ప్రతి Cluster కు అర్థవంతమైన పేరు పెట్టేముందు దాని Data ను పరిశీలించండి.

---

# 🎤 20. Interview Questions and Answers

**Q1. Clustering అంటే ఏమిటి?**

ఒకే విధమైన Data Points ను సమూహాలుగా విభజించే Unsupervised Learning పద్ధతి.

**Q2. K-Means Supervised లేదా Unsupervised?**

Unsupervised Learning.

**Q3. Centroid అంటే ఏమిటి?**

ఒక Cluster లోని Data Points యొక్క Mean Position.

**Q4. K-Means లో K అంటే ఏమిటి?**

Clusters సంఖ్య.

**Q5. Inertia అంటే ఏమిటి?**

Data Points మరియు వాటి Centroids మధ్య Squared Distances మొత్తం.

**Q6. Elbow Method అంటే ఏమిటి?**

Inertia Graph ఆధారంగా సరైన K ను అంచనా వేసే పద్ధతి.

**Q7. Silhouette Score అంటే ఏమిటి?**

ఒక Point తన Cluster లో ఎంత బాగా సరిపోతుందో అంచనా వేసే Metric.

**Q8. Hierarchical Clustering అంటే ఏమిటి?**

Clusters మధ్య సంబంధాలను క్రమబద్ధంగా నిర్మించే పద్ధతి.

**Q9. Dendrogram అంటే ఏమిటి?**

Clusters కలిసే విధానాన్ని చూపించే Tree Diagram.

**Q10. DBSCAN అంటే ఏమిటి?**

Density ఆధారంగా Clusters ను గుర్తించే Algorithm.

**Q11. DBSCAN లో eps అంటే ఏమిటి?**

Neighborhood లో పరిశీలించే గరిష్ఠ దూరం.

**Q12. min_samples అంటే ఏమిటి?**

Core Point గా గుర్తించడానికి Neighborhood లో అవసరమైన కనీస Points సంఖ్య.

**Q13. K-Means Outliers ను గుర్తించగలదా?**

DBSCAN లాగా ప్రత్యేక Noise Label ఇవ్వదు.

**Q14. Feature Scaling ఎందుకు అవసరం?**

పెద్ద Numerical Range ఉన్న Features Distance లెక్కింపును ఎక్కువగా ప్రభావితం చేయకుండా ఉండటానికి.

**Q15. K-Means మరియు DBSCAN మధ్య తేడా ఏమిటి?**

K-Means Centroids ఉపయోగించి ముందుగా K అవసరం చేస్తుంది. DBSCAN Density ఆధారంగా పనిచేసి Noise ను కూడా గుర్తించగలదు.

---

# 📝 21. Practice Questions

### Beginner Level

1. Clustering అంటే ఏమిటి?
2. Supervised మరియు Unsupervised Learning మధ్య తేడా ఏమిటి?
3. Centroid అంటే ఏమిటి?
4. K-Means లో K అంటే ఏమిటి?
5. Inertia ను నిర్వచించండి.

### Intermediate Level

6. K-Means Algorithm ఎలా పనిచేస్తుంది?
7. Elbow Method వివరించండి.
8. Silhouette Score వివరించండి.
9. Agglomerative మరియు Divisive Clustering మధ్య తేడా ఏమిటి?
10. DBSCAN లో Core, Border, Noise Points వివరించండి.

### Practical Level

11. Scikit-learn ఉపయోగించి K-Means అమలు చేయండి.
12. Elbow Curve గీయండి.
13. Silhouette Score లెక్కించండి.
14. Agglomerative Clustering అమలు చేయండి.
15. DBSCAN అమలు చేసి Noise Points సంఖ్యను లెక్కించండి.

---

# ⚡ 22. Quick Revision Cheat Sheet

| Concept | గుర్తుంచుకోవాల్సిన విషయం |
|---|---|
| Clustering | ఒకే విధమైన Data ను గ్రూప్ చేయడం |
| Learning Type | Unsupervised |
| K-Means | Centroid ఆధారితం |
| K | Clusters సంఖ్య |
| Centroid | Cluster యొక్క Mean |
| Euclidean Distance | సరళరేఖ దూరం |
| Inertia | Cluster లోని Squared Distance మొత్తం |
| Elbow Method | K ఎంచుకోవడం |
| Silhouette Score | Cluster Quality |
| Hierarchical | Clusters యొక్క క్రమబద్ధమైన నిర్మాణం |
| Dendrogram | Tree Diagram |
| DBSCAN | Density ఆధారితం |
| eps | Neighborhood Radius |
| min_samples | కనీస Points సంఖ్య |
| Noise | Scikit-learn DBSCAN లో -1 Label |

### ముఖ్యమైన Formulas

**Centroid:**

\[
\mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i
\]

**Euclidean Distance:**

\[
d=\sqrt{\sum_{j=1}^{n}(x_j-y_j)^2}
\]

**Inertia / SSE:**

\[
SSE=\sum_{k=1}^{K}\sum_{x_i\in C_k}||x_i-\mu_k||^2
\]

**Silhouette Score:**

\[
s=\frac{b-a}{\max(a,b)}
\]

---

# 🧠 23. గుర్తుంచుకోవడానికి సులభమైన Tricks

- **Clustering** = ఒకే విధమైన Data ను గ్రూప్ చేయడం.
- **K-Means** = K Groups + Mean Centers.
- **Centroid** = Group యొక్క Center.
- **Inertia** = Cluster లోని Distance Error.
- **Elbow** = సరైన K ను గుర్తించడం.
- **Silhouette** = Clusters ఎంత బాగా వేరుగా ఉన్నాయో చూడటం.
- **Hierarchical** = Groups యొక్క Tree.
- **Dendrogram** = Clusters Family Tree.
- **DBSCAN** = Density ఆధారంగా Groups.
- **eps** = ఎంత దూరం వరకు పరిశీలించాలి?
- **min_samples** = ఎన్ని Points అవసరం?
- **Noise** = ఏ Cluster లోనూ చేరని Point.

---

# 📚 24. Official Learning Resources

1. [Scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html)
2. [K-Means Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
3. [DBSCAN Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)
4. [Agglomerative Clustering Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html)
5. [Silhouette Score Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
6. [StandardScaler Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

---

# ✅ 25. Self-Assessment Checklist

- [ ] Clustering అంటే ఏమిటో అర్థమైంది.
- [ ] Supervised మరియు Unsupervised Learning మధ్య తేడా తెలుసు.
- [ ] K-Means అర్థమైంది.
- [ ] Centroid ను చేతితో లెక్కించగలను.
- [ ] Euclidean Distance అర్థమైంది.
- [ ] Inertia మరియు SSE అర్థమయ్యాయి.
- [ ] Elbow Method ఉపయోగించగలను.
- [ ] Scikit-learn తో Silhouette Score లెక్కించగలను.
- [ ] Hierarchical Clustering అర్థమైంది.
- [ ] Dendrogram ను అర్థం చేసుకోగలను.
- [ ] DBSCAN అర్థమైంది.
- [ ] eps మరియు min_samples వివరించగలను.
- [ ] మూడు Algorithms ను Python లో అమలు చేయగలను.
- [ ] Customer Segmentation Project చేయగలను.

---

# 🏁 అధ్యాయం 21 పూర్తయింది!

మీరు అందించిన **21 అధ్యాయాల Machine Learning Syllabus పూర్తయింది.**

ఇకపై మీరు చేయాల్సిన ముఖ్యమైన పనులు:

1. అన్ని Algorithms ను మళ్లీ Revision చేయండి.
2. Python లో ప్రతి Algorithm ను స్వయంగా అమలు చేయండి.
3. Real-world Datasets తో Projects చేయండి.
4. Interview Questions సాధన చేయండి.
5. ML Concepts ను Deep Learning మరియు GenAI తో అనుసంధానం చేసుకోండి.

