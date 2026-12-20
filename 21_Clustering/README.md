

# 📘 Chapter 21: Clustering in Machine Learning

## 🎯 1. Learning Objectives

After completing this chapter, you will understand:

- What clustering is and why we use it.
- Difference between supervised and unsupervised learning.
- K-Means Clustering algorithm.
- Centroid calculation and SSE (Inertia).
- Elbow Method to select the optimal K.
- Silhouette Score to evaluate clusters.
- Hierarchical Clustering and Dendrograms.
- DBSCAN and its important parameters.
- Practical implementation using Python and Scikit-learn.
- How to choose the right clustering algorithm.

---

## 🧠 2. What Is Clustering?

**Clustering** is an unsupervised machine learning technique that groups similar data points into clusters.

The main goal is:

- Data points within the same cluster should be similar.
- Data points belonging to different clusters should be dissimilar.

### Simple Example

Imagine a shopping mall has 100 customers.

We don't know their customer categories in advance.

Clustering can automatically group them:

| Cluster | Customer type |
|---|---|
| Cluster 1 | High-spending customers |
| Cluster 2 | Medium-spending customers |
| Cluster 3 | Low-spending customers |

The algorithm discovers patterns from the data without predefined target labels.

<text color="secondary" size="xs">Remember: Clustering finds groups; it does not know the business meaning of those groups automatically.</text>

---

## 🔍 3. Supervised vs Unsupervised Learning

| Supervised Learning | Unsupervised Learning |
|---|---|
| Uses labeled data | Uses unlabeled data |
| Has input features (X) and target (Y) | Usually has input features (X), no target (Y) |
| Learns from known answers | Discovers hidden patterns |
| Regression and Classification | Clustering and Dimensionality Reduction |
| Example: Predict house price | Example: Group customers |

### Examples

**Supervised:**
- Predicting house prices.
- Predicting whether an email is spam.
- Predicting customer churn.

**Unsupervised:**
- Customer segmentation.
- Grouping similar documents.
- Discovering patterns in shopping behavior.

---

## 🧩 4. Important Clustering Terminology

| Term | Meaning |
|---|---|
| Cluster | A group of similar data points |
| Centroid | Center point of a cluster |
| K | Number of clusters |
| Distance | Difference between two data points |
| Inertia | Sum of squared distances from points to their assigned centroids |
| Noise | Data points that do not belong to a dense cluster |
| Outlier | An unusually different data point |
| Dendrogram | Tree diagram showing hierarchical cluster merging |

---

# 🔵 5. K-Means Clustering

K-Means is an unsupervised learning algorithm that divides data into K clusters.

Here, K represents the number of clusters we want to create.

### Example

Suppose we have customer spending data.

We want to divide customers into three groups.

Therefore:

\[
K=3
\]

The algorithm attempts to create three groups based on the similarity of the input features.

### ⚙️ 5.1 How K-Means Works

<AsyncImage query="K means clustering algorithm five steps initialize centroids assign points update centroids repeat educational diagram" aspectRatio="16:9" width="100%" />

1. Choose the number of clusters (K).
2. Initialize K centroids.
3. Assign each data point to its nearest centroid.
4. Calculate new centroids.
5. Repeat assignment and centroid updates until convergence.

### 🧮 5.2 Centroid Formula

A centroid is the mean position of all points belonging to a cluster.

\[
\mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i
\]

Where:

- \(\mu_k\) = centroid of cluster k.
- \(C_k\) = all points in cluster k.
- \(|C_k|\) = number of points in that cluster.
- \(x_i\) = an individual data point.

### ✏️ 5.3 Manual Centroid Calculation

Consider these three data points:

| Point | X | Y |
|---|---:|---:|
| A | 2 | 3 |
| B | 4 | 5 |
| C | 6 | 7 |

Calculate the centroid.

**Step 1: Calculate X mean**

\[
X_{mean}=\frac{2+4+6}{3}=4
\]

**Step 2: Calculate Y mean**

\[
Y_{mean}=\frac{3+5+7}{3}=5
\]

**Final centroid:**

\[
\boxed{(4,5)}
\]

### 📐 5.4 Euclidean Distance

K-Means commonly uses Euclidean distance to determine the nearest centroid.

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

Example:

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

The algorithm assigns the point to the closest centroid.

### 🎯 5.5 K-Means Objective Function (SSE)

K-Means attempts to minimize the sum of squared distances between data points and their assigned centroids.

\[
SSE=\sum_{k=1}^{K}\sum_{x_i\in C_k}
||x_i-\mu_k||^2
\]

This is also called **Inertia** in Scikit-learn.

- Lower inertia means points are closer to their centroids.
- Inertia generally decreases as K increases.
- A very low inertia does not automatically mean the clustering is good.

---

## 📊 6. How to Choose K – Elbow Method

One important question in K-Means is:

**How many clusters should we create?**

We can use the Elbow Method.

### Steps

1. Run K-Means with K = 1.
2. Calculate inertia.
3. Repeat for K = 2, 3, 4, 5, and so on.
4. Plot K against inertia.
5. Look for the point where the decrease in inertia begins to slow down.

<AsyncImage query="Elbow method K means inertia curve optimal number clusters elbow point educational graph" aspectRatio="16:9" width="100%" />

The elbow point is a possible choice for the number of clusters.

### Example

| K | Inertia |
|---:|---:|
| 1 | 1000 |
| 2 | 600 |
| 3 | 300 |
| 4 | 250 |
| 5 | 220 |
| 6 | 200 |

The decrease becomes smaller after K = 3.

Therefore, K = 3 may be a reasonable choice.

**Important:** The Elbow Method is a heuristic. Sometimes there is no clear elbow.

---

## 📏 7. Silhouette Score

Silhouette Score measures how well each data point fits into its assigned cluster compared with other clusters.

It considers:

- How close a point is to its own cluster.
- How far it is from the nearest other cluster.

### Formula

\[
s=\frac{b-a}{\max(a,b)}
\]

Where:

- \(a\) = average distance to points in the same cluster.
- \(b\) = average distance to points in the nearest different cluster.

### Score Interpretation

| Score | Interpretation |
|---:|---|
| Close to +1 | Well-separated clusters |
| Around 0 | Overlapping or boundary points |
| Negative | Point may be assigned to the wrong cluster |

The overall Silhouette Score is generally the average of individual point scores.

**Remember:** A higher Silhouette Score is generally better, but it should be interpreted with the dataset and business objective.

---

# 🌳 8. Hierarchical Clustering

Hierarchical Clustering builds a hierarchy of clusters.

Unlike K-Means, we can inspect the hierarchy before deciding the number of clusters.

There are two main approaches.

### 8.1 Agglomerative Clustering

Bottom-up approach.

1. Initially, every data point is its own cluster.
2. Find the two closest clusters.
3. Merge them.
4. Repeat until the desired number of clusters remains.

### 8.2 Divisive Clustering

Top-down approach.

1. Initially, all data points belong to one cluster.
2. Split the cluster into smaller clusters.
3. Continue splitting until the required structure is achieved.

### 8.3 Dendrogram

A dendrogram is a tree-like diagram showing how clusters are merged or split.

<AsyncImage query="hierarchical agglomerative clustering dendrogram educational labeled diagram" aspectRatio="16:9" width="100%" />

A horizontal cut through the dendrogram can help determine the number of clusters.

### 8.4 Linkage Methods

| Linkage | Meaning |
|---|---|
| Single | Minimum distance between points in two clusters |
| Complete | Maximum distance between points in two clusters |
| Average | Average pairwise distance |
| Ward | Merge that produces the smallest increase in within-cluster variance |

Ward linkage is commonly used with Euclidean distance.

### Advantages

- Does not require choosing the final number of clusters at the beginning.
- Dendrogram helps visualize cluster relationships.
- Useful for understanding hierarchical structures.

### Disadvantages

- Can be computationally expensive on large datasets.
- Early merging decisions are generally not reversed.
- Sensitive to distance and linkage choices.

---

# 🔴 9. DBSCAN Clustering

DBSCAN stands for:

**Density-Based Spatial Clustering of Applications with Noise.**

It groups data points based on density.

Unlike K-Means, DBSCAN does not require the number of clusters to be specified beforehand.

It can identify noise points and discover clusters with irregular shapes.

### 9.1 Important Parameters

| Parameter | Meaning |
|---|---|
| eps | Maximum neighborhood distance |
| min_samples | Minimum number of points needed to form a dense region |
| labels | Cluster labels assigned by the algorithm |

### 9.2 Three Types of Points

<AsyncImage query="DBSCAN clustering core points border points noise points eps min samples educational diagram" aspectRatio="16:9" width="100%" />

**1. Core Point**

A point that has at least `min_samples` points in its eps neighborhood, including itself.

**2. Border Point**

A point that does not have enough neighbors to be a core point but lies within the neighborhood of a core point.

**3. Noise Point**

A point that is not assigned to a cluster.

Scikit-learn generally represents noise with label `-1`.

### 9.3 DBSCAN Advantages

- Does not require the number of clusters in advance.
- Can identify noise and outliers.
- Can discover irregularly shaped clusters.
- Useful when clusters are separated by density.

### 9.4 DBSCAN Disadvantages

- Choosing `eps` can be difficult.
- Results can be sensitive to parameter choices.
- Can struggle when clusters have very different densities.
- Distance calculations become less meaningful with high-dimensional data.

---

# ⚖️ 10. K-Means vs Hierarchical vs DBSCAN

| Feature | K-Means | Hierarchical | DBSCAN |
|---|---|---|---|
| Learning type | Unsupervised | Unsupervised | Unsupervised |
| Number of clusters | Must specify K | Can choose by cutting hierarchy | Not required in advance |
| Cluster shape | Best for compact, roughly spherical groups | Depends on linkage | Can find irregular shapes |
| Noise detection | No built-in noise label | No built-in noise label | Yes |
| Main concept | Centroids | Tree hierarchy | Density |
| Important parameters | K, n_init | n_clusters, linkage | eps, min_samples |
| Large datasets | Often efficient | Can be expensive | Depends on implementation and data |

### Which Algorithm Should You Choose?

- Use **K-Means** when you expect compact groups and can estimate K.
- Use **Hierarchical Clustering** when you want to inspect relationships between groups.
- Use **DBSCAN** when you expect irregularly shaped clusters and want to identify noise.

---

# 🐍 11. Python Environment Setup

Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```

Import libraries:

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

### Step 1: Create a Dataset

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

`y` contains the generated dataset's original group labels. We will not use it to train K-Means.

### Step 2: Visualize the Dataset

```python
plt.scatter(X[:, 0], X[:, 1])

plt.title("Original Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()
```

### Step 3: Apply StandardScaler

```python
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

Scaling is important when features have different ranges.

### Step 4: Apply K-Means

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

### Step 5: Visualize Clusters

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

### Step 6: Calculate Silhouette Score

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

**Interpretation:** Look for a point where adding more clusters provides diminishing reductions in inertia.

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

We use only 30 observations here to keep the dendrogram readable.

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

### Visualize DBSCAN Clusters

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

**Note:** The selected `eps` is an example value. It should be tuned for the dataset. DBSCAN may identify one cluster, multiple clusters, or mostly noise depending on the parameters.

---

# 🧠 16. Important Hyperparameters

| Algorithm | Parameter | Purpose |
|---|---|---|
| K-Means | n_clusters | Number of clusters |
| K-Means | init | Centroid initialization method |
| K-Means | n_init | Number of initializations |
| K-Means | max_iter | Maximum iterations per run |
| K-Means | random_state | Reproducibility |
| Hierarchical | n_clusters | Desired number of clusters |
| Hierarchical | linkage | Cluster merging strategy |
| DBSCAN | eps | Neighborhood radius |
| DBSCAN | min_samples | Minimum neighborhood count |

---

# ⚠️ 17. Common Mistakes

1. Not scaling features before distance-based clustering.
2. Selecting K without evaluating the result.
3. Assuming lower inertia always means better clustering.
4. Using K-Means for strongly irregular cluster shapes.
5. Ignoring outliers.
6. Choosing DBSCAN `eps` without testing.
7. Treating cluster numbers as meaningful categories automatically.
8. Using labels from a synthetic dataset as if they were required for unsupervised training.
9. Applying clustering without understanding the business problem.
10. Fitting a scaler on the entire dataset before a train/test evaluation when that evaluation requires a leakage-safe preprocessing workflow.

---

# 🏢 18. Real-World Applications

| Industry | Application |
|---|---|
| E-commerce | Customer segmentation |
| Banking | Transaction pattern exploration |
| Healthcare | Grouping similar records for exploratory analysis |
| Marketing | Customer behavior analysis |
| Social Media | Grouping similar content |
| Retail | Product grouping |
| Computer Vision | Image segmentation |
| Cybersecurity | Exploring unusual activity patterns |

---

# 🧪 19. Mini Project – Customer Segmentation

### Project Goal

Group customers based on their annual income and spending score.

### Dataset

Create a CSV file named:

`customers.csv`

Example:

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

- Try K = 2, 3, 4, and 5.
- Compare inertia.
- Calculate Silhouette Score for valid clusterings.
- Compare K-Means with DBSCAN.
- Describe the customer groups using the original features.
- Give each cluster a meaningful business description only after examining its actual data.

---

# 🎤 20. Interview Questions and Answers

**Q1. What is clustering?**

Clustering is an unsupervised learning technique used to group similar data points.

**Q2. Is K-Means supervised or unsupervised?**

Unsupervised.

**Q3. What is a centroid?**

The mean position of the data points in a cluster.

**Q4. What does K represent in K-Means?**

The number of clusters.

**Q5. What is inertia?**

The sum of squared distances between data points and their assigned centroids.

**Q6. What is the Elbow Method?**

A technique used to estimate a suitable number of clusters by examining inertia.

**Q7. What is Silhouette Score?**

A metric that evaluates how well data points fit within their own clusters compared with neighboring clusters.

**Q8. What is Hierarchical Clustering?**

A clustering method that builds a hierarchy of clusters.

**Q9. What is a dendrogram?**

A tree diagram showing how clusters are merged or split.

**Q10. What is DBSCAN?**

A density-based clustering algorithm that can identify noise points.

**Q11. What is eps in DBSCAN?**

The maximum neighborhood distance.

**Q12. What is min_samples?**

The minimum number of points required in a neighborhood to qualify as a core point.

**Q13. Can K-Means detect outliers?**

It does not have a dedicated noise-label mechanism like DBSCAN.

**Q14. Why is feature scaling important?**

Because distance-based algorithms can be dominated by features with larger numerical ranges.

**Q15. What is the difference between K-Means and DBSCAN?**

K-Means uses centroids and requires K. DBSCAN uses density and can label noise points.

---

# 📝 21. Practice Questions

### Beginner Level

1. Define clustering.
2. Explain supervised and unsupervised learning.
3. What is a centroid?
4. What is K in K-Means?
5. Define inertia.

### Intermediate Level

6. Explain the K-Means algorithm step by step.
7. Explain the Elbow Method.
8. Explain Silhouette Score.
9. Compare Agglomerative and Divisive Clustering.
10. Explain core, border, and noise points in DBSCAN.

### Practical Level

11. Implement K-Means using Scikit-learn.
12. Plot an Elbow curve.
13. Calculate Silhouette Score.
14. Implement Agglomerative Clustering.
15. Implement DBSCAN and count noise points.

---

# ⚡ 22. Quick Revision Cheat Sheet

| Concept | Remember |
|---|---|
| Clustering | Group similar data |
| Learning type | Unsupervised |
| K-Means | Centroid-based |
| K | Number of clusters |
| Centroid | Mean of cluster points |
| Euclidean Distance | Straight-line distance |
| Inertia | Within-cluster squared distance |
| Elbow Method | Estimate K |
| Silhouette Score | Cluster quality |
| Hierarchical | Builds a hierarchy |
| Dendrogram | Tree diagram |
| DBSCAN | Density-based |
| eps | Neighborhood radius |
| min_samples | Minimum neighborhood count |
| Noise | Label -1 in Scikit-learn DBSCAN |

### Important Formulas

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

# 🧠 23. Memory Tricks

- **Clustering** = Group similar data.
- **K-Means** = K groups + mean centers.
- **Centroid** = Center of a group.
- **Inertia** = Distance error inside clusters.
- **Elbow** = Find a suitable K.
- **Silhouette** = Check cluster separation.
- **Hierarchical** = Tree of groups.
- **Dendrogram** = Cluster family tree.
- **DBSCAN** = Density-based grouping.
- **eps** = How far to search.
- **min_samples** = How many points are needed.
- **Noise** = Point not assigned to a cluster.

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

- [ ] I understand clustering.
- [ ] I can explain supervised vs unsupervised learning.
- [ ] I understand K-Means.
- [ ] I can calculate a centroid manually.
- [ ] I understand Euclidean distance.
- [ ] I understand inertia and SSE.
- [ ] I can use the Elbow Method.
- [ ] I can calculate Silhouette Score using Scikit-learn.
- [ ] I understand Hierarchical Clustering.
- [ ] I can read a dendrogram.
- [ ] I understand DBSCAN.
- [ ] I can explain eps and min_samples.
- [ ] I can implement all three algorithms.
- [ ] I can complete the Customer Segmentation project.

---

## 🏁 Chapter 21 Completed!

**You have now completed the 21 chapters in your provided Machine Learning syllabus.**

Your next goal should be to revise the algorithms, practise Python implementations, and build end-to-end projects using real datasets.

