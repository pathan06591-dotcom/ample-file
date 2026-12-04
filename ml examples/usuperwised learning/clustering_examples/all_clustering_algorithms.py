"""
ALL 13 CLUSTERING ALGORITHMS IN ONE PROGRAM (one dataset)
=========================================================
Data : customer_data.xlsx (keep it in the same folder as this program)
Run  : python all_clustering_algorithms.py

Clustering = finding groups of similar customers WITHOUT being told the groups.
There is no "right answer" column, so we judge a result with:
  Silhouette      -1 to 1, higher = tighter, better separated groups
  Davies-Bouldin  lower is better
  ARI             Adjusted Rand Index: how well the groups match the hidden
                  True_Group column (1.0 = identical, 0 = random).
                  Used ONLY for checking; no algorithm sees True_Group.

Steps
  STEP 1  Import libraries
  STEP 2  Load the data from Excel
  STEP 3  Choose the columns and scale them
  STEP 4  How many groups? (elbow + silhouette)
  STEP 5  Hand-written helpers: K-Medoids and Fuzzy C-Means
  STEP 6  Run all 13 algorithms
  STEP 7  Results table
  STEP 8  Charts (13 scatter plots + dendrogram)
  STEP 9  Describe the groups found by the best algorithm
  STEP 10 Fuzzy C-Means: one customer can belong to several groups
"""

# ---------------------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ---------------------------------------------------------------------------
import glob
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import (OPTICS, AffinityPropagation, AgglomerativeClustering, Birch,
                             BisectingKMeans, DBSCAN, KMeans, MeanShift, SpectralClustering,
                             estimate_bandwidth)
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# STEP 2: LOAD THE DATA FROM EXCEL
# ---------------------------------------------------------------------------
file = sorted(glob.glob("*customer_data*.xlsx"))[0]
df = pd.read_excel(file, sheet_name="Data")
print("STEP 2:", len(df), "customers loaded from", file)
print(df.head(), "\n")

# ---------------------------------------------------------------------------
# STEP 3: CHOOSE COLUMNS AND SCALE THEM
# ---------------------------------------------------------------------------
# Clustering uses DISTANCES, so every column must be on the same scale
# (otherwise income, with big numbers, would drown out visits per month).
features = ["Age", "Annual_Income_k", "Spending_Score", "Visits_per_month"]
X = StandardScaler().fit_transform(df[features])
truth = df["True_Group"]                  # only used for the ARI check

# ---------------------------------------------------------------------------
# STEP 4: HOW MANY GROUPS?  (many algorithms need K)
# ---------------------------------------------------------------------------
print("STEP 4: choosing K (inertia falls as K grows; silhouette peaks at a good K)")
sil = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    sil[k] = silhouette_score(X, km.labels_)
    print(f"  K={k}  inertia={km.inertia_:8.1f}  silhouette={sil[k]:.3f}")
K = 4         # the business has 4 customer types; the silhouette check above agrees it is a good choice
print(f"  -> using K = {K}\n")

# ---------------------------------------------------------------------------
# STEP 5: HAND-WRITTEN HELPERS (not in scikit-learn)
# ---------------------------------------------------------------------------
def k_medoids(X, k, max_iter=100, n_starts=20, seed=RANDOM_STATE):
    """K-Medoids: like K-Means, but each cluster centre is an ACTUAL customer
    (the medoid), which makes it less sensitive to unusual customers."""
    rng = np.random.default_rng(seed)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)       # distance between every pair
    best = None
    for _ in range(n_starts):                                       # several random starts, keep the best
        medoids = rng.choice(len(X), k, replace=False)
        for _ in range(max_iter):
            labels = D[:, medoids].argmin(axis=1)                   # nearest medoid
            new = medoids.copy()
            for c in range(k):
                members = np.where(labels == c)[0]
                if len(members):                                   # best member = smallest total distance to others
                    new[c] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
            if set(new) == set(medoids):
                break
            medoids = new
        cost = D[:, medoids].min(axis=1).sum()                      # total distance to the nearest medoid
        if best is None or cost < best[0]:
            best = (cost, medoids.copy())
    medoids = best[1]
    return D[:, medoids].argmin(axis=1), medoids


def fuzzy_c_means(X, k, m=2.0, max_iter=300, tol=1e-6, seed=RANDOM_STATE):
    """Fuzzy C-Means: every customer gets a MEMBERSHIP (0 to 1) in every group,
    and the memberships of one customer add up to 1.  m > 1 sets the fuzziness."""
    rng = np.random.default_rng(seed)
    U = rng.random((len(X), k))
    U /= U.sum(axis=1, keepdims=True)
    for _ in range(max_iter):
        Um = U ** m
        centres = (Um.T @ X) / Um.sum(axis=0)[:, None]              # weighted average position
        d = np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2) + 1e-12
        U_new = 1.0 / np.sum((d[:, :, None] / d[:, None, :]) ** (2 / (m - 1)), axis=2)
        if np.abs(U_new - U).max() < tol:
            U = U_new
            break
        U = U_new
    return U, centres

# ---------------------------------------------------------------------------
# STEP 6: RUN ALL 13 ALGORITHMS
# ---------------------------------------------------------------------------
labels = {}                                # name -> cluster number of each customer (-1 = noise)
notes = {}                                 # name -> short remark

labels["1. K-Means"] = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
notes["1. K-Means"] = "needs K"

labels["2. K-Medoids"], medoids = k_medoids(X, K)
notes["2. K-Medoids"] = "needs K; centres are real customers"

Z = linkage(X, method="ward")              # the merge tree used by Hierarchical Clustering
labels["3. Hierarchical (Ward tree)"] = fcluster(Z, K, criterion="maxclust") - 1
notes["3. Hierarchical (Ward tree)"] = "tree cut into K groups"

labels["4. Agglomerative"] = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)
notes["4. Agglomerative"] = "bottom-up merging"

labels["5. Divisive (Bisecting K-Means)"] = BisectingKMeans(n_clusters=K, random_state=RANDOM_STATE).fit_predict(X)
notes["5. Divisive (Bisecting K-Means)"] = "top-down: splits one cluster at a time; early splits cannot be undone"

labels["6. DBSCAN"] = DBSCAN(eps=0.6, min_samples=6).fit_predict(X)
notes["6. DBSCAN"] = "no K; eps=0.6, min_samples=6; -1 = noise"

labels["7. OPTICS"] = OPTICS(min_samples=8, xi=0.05, min_cluster_size=0.1).fit_predict(X)
notes["7. OPTICS"] = "no K; sensitive to min_samples and xi; -1 = noise"

labels["8. Mean Shift"] = MeanShift(bandwidth=1.2).fit_predict(X)
notes["8. Mean Shift"] = "no K; bandwidth 1.2; also makes tiny groups for unusual customers"

gmm = GaussianMixture(n_components=K, n_init=5, random_state=RANDOM_STATE).fit(X)
labels["9. Gaussian Mixture (GMM)"] = gmm.predict(X)
notes["9. Gaussian Mixture (GMM)"] = "needs K; gives probabilities"

labels["10. Spectral"] = SpectralClustering(n_clusters=K, affinity="nearest_neighbors", n_neighbors=12,
                                            random_state=RANDOM_STATE).fit_predict(X)
notes["10. Spectral"] = "needs K; graph of neighbours"

labels["11. BIRCH"] = Birch(n_clusters=K, threshold=0.3).fit_predict(X)
notes["11. BIRCH"] = "needs K; built for very large data"

labels["12. Affinity Propagation"] = AffinityPropagation(damping=0.9, preference=-25, random_state=RANDOM_STATE,
                                                         max_iter=1000).fit_predict(X)
notes["12. Affinity Propagation"] = "no K; picks example customers itself"

U, fuzzy_centres = fuzzy_c_means(X, K)
labels["13. Fuzzy C-Means"] = U.argmax(axis=1)
notes["13. Fuzzy C-Means"] = "needs K; hard label = highest membership"

# ---------------------------------------------------------------------------
# STEP 7: RESULTS TABLE
# ---------------------------------------------------------------------------
rows = []
for name, lab in labels.items():
    lab = np.asarray(lab)
    real = lab != -1                                         # ignore noise points when scoring
    n_groups = len(set(lab[real]))
    ok = n_groups >= 2
    rows.append({"Algorithm": name, "Groups found": n_groups, "Noise points": int((~real).sum()),
                 "Silhouette": silhouette_score(X[real], lab[real]) if ok else np.nan,
                 "Davies-Bouldin": davies_bouldin_score(X[real], lab[real]) if ok else np.nan,
                 "ARI vs hidden groups": adjusted_rand_score(truth, lab), "Note": notes[name]})
results = pd.DataFrame(rows)
print("STEP 7: RESULTS (higher Silhouette and ARI are better; lower Davies-Bouldin is better)\n")
print(results.round(3).to_string(index=False))
results.round(4).to_csv("clustering_results.csv", index=False)
best = results.sort_values("ARI vs hidden groups", ascending=False).iloc[0]["Algorithm"]
print(f"\nClosest to the hidden groups: {best}\n")

# ---------------------------------------------------------------------------
# STEP 8: CHARTS
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 5, figsize=(20, 11))
for ax, (name, lab) in zip(axes.ravel(), labels.items()):
    ax.scatter(df["Annual_Income_k"], df["Spending_Score"], c=lab, cmap="tab10", s=14)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Annual income (k)"); ax.set_ylabel("Spending score")
ax = axes.ravel()[13]
dendrogram(Z, truncate_mode="lastp", p=20, ax=ax, no_labels=True)
ax.set_title("Dendrogram (Hierarchical)", fontsize=10)
axes.ravel()[14].axis("off")
plt.tight_layout()
plt.savefig("clustering_plot.png", dpi=90)
print("STEP 8: chart saved to clustering_plot.png\n")

# ---------------------------------------------------------------------------
# STEP 9: DESCRIBE THE GROUPS (K-Means)
# ---------------------------------------------------------------------------
df["Cluster"] = labels["1. K-Means"]
print("STEP 9: average customer in each K-Means group")
print(df.groupby("Cluster")[features].mean().round(1).assign(Customers=df["Cluster"].value_counts().sort_index()).to_string(), "\n")

# ---------------------------------------------------------------------------
# STEP 10: FUZZY C-MEANS - SHARED MEMBERSHIP
# ---------------------------------------------------------------------------
member = pd.DataFrame(U, columns=[f"Group {i}" for i in range(K)]).round(2)
member.insert(0, "Customer_ID", df["Customer_ID"])
borderline = member.loc[np.sort(U, axis=1)[:, -1] < 0.6].head(5)
print("STEP 10: customers who sit between groups (highest membership under 0.6)")
print(borderline.to_string(index=False))
member.to_csv("fuzzy_memberships.csv", index=False)
df.drop(columns="True_Group").to_csv("customers_with_clusters.csv", index=False)
print("\nSaved: clustering_results.csv, fuzzy_memberships.csv, customers_with_clusters.csv")
