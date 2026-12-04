"""
ALL DIMENSIONALITY REDUCTION ALGORITHMS IN ONE PROGRAM (one dataset)
====================================================================
Data : grain_data.xlsx (keep it in the same folder as this program)
Run  : python all_dimensionality_reduction.py

Idea : the data has 15 columns, but they really describe only ~3 things (size,
       chemistry, colour) plus 3 useless columns. Dimensionality reduction squeezes
       the 15 columns into a few new columns (here 2, so we can draw them) while
       keeping as much useful information as possible.

How we judge a result (there is no single "right answer"):
  kNN accuracy       Can a simple classifier tell the 3 varieties apart using ONLY the
                     2 new columns? (5-fold cross-validated, higher = more useful)
  Trustworthiness    0..1: are houses/samples that were neighbours in 15 columns still
                     neighbours in 2 columns? (higher = structure kept)
  Reconstruction R2  how well the 15 original columns can be rebuilt from the 2 new
                     ones (only for methods that can rebuild)
  "Variety" is NEVER used by the unsupervised methods. LDA and NCA are supervised and
  use it, but only on the training part of each fold, so the score is fair.

Steps
  STEP 1   Import libraries
  STEP 2   Load the data from Excel
  STEP 3   Choose columns, scale them
  STEP 4   How many components? (PCA scree + explained variance)
  STEP 5   Hand-written Autoencoder (neural-network compression)
  STEP 6   Build all feature-EXTRACTION algorithms (new columns are created)
  STEP 7   Train and score every algorithm
  STEP 8   Results table
  STEP 9   Charts
  STEP 10  Feature SELECTION methods (keep a few of the ORIGINAL columns)
"""

# ---------------------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ---------------------------------------------------------------------------
import glob
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import (NMF, FactorAnalysis, FastICA, IncrementalPCA, KernelPCA,
                                   PCA, SparsePCA, TruncatedSVD)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, VarianceThreshold,
                                       f_classif, mutual_info_classif)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import (MDS, TSNE, Isomap, LocallyLinearEmbedding, SpectralEmbedding,
                              trustworthiness)
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:                                   # UMAP is a separate install: pip install umap-learn
    import umap
except ImportError:
    umap = None

# ---------------------------------------------------------------------------
# STEP 2: LOAD THE DATA FROM EXCEL
# ---------------------------------------------------------------------------
file = sorted(glob.glob("*grain_data*.xlsx"))[0]
df = pd.read_excel(file, sheet_name="Data")
print("STEP 2:", len(df), "samples loaded from", file)
print(df.head(), "\n")

# ---------------------------------------------------------------------------
# STEP 3: CHOOSE COLUMNS
# ---------------------------------------------------------------------------
features = [c for c in df.columns if c not in ("Sample_ID", "Variety")]      # the 15 measurement columns
X = df[features]
y = df["Variety"]
Xs = StandardScaler().fit_transform(X)      # scaled copy, used for plots and scores
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print(f"STEP 3: {len(features)} input columns -> we will reduce them to 2\n")

# ---------------------------------------------------------------------------
# STEP 4: HOW MANY COMPONENTS?  (PCA explained variance)
# ---------------------------------------------------------------------------
pca_full = PCA().fit(Xs)
ratio = pca_full.explained_variance_ratio_
cumulative = np.cumsum(ratio)
print("STEP 4: PCA - share of the information kept by the first components")
for i in range(8):
    print(f"  {i + 1} component(s): {cumulative[i]:6.1%}")
print(f"  -> {int(np.argmax(cumulative >= 0.90)) + 1} components keep 90%, "
      f"{int(np.argmax(cumulative >= 0.95)) + 1} keep 95%\n")

# ---------------------------------------------------------------------------
# STEP 5: HAND-WRITTEN AUTOENCODER
# ---------------------------------------------------------------------------
class AutoEncoder(BaseEstimator, TransformerMixin):
    """A small neural network that learns to copy its input through a narrow
    'bottleneck' of 2 numbers. Those 2 numbers are the compressed version.
    input(15) -> 8 -> [2] -> 8 -> output(15, should equal the input)"""
    def __init__(self, n_components=2, hidden=8, random_state=RANDOM_STATE):
        self.n_components, self.hidden, self.random_state = n_components, hidden, random_state

    def fit(self, X, y=None):
        sizes = (self.hidden, self.n_components, self.hidden)
        self.net_ = MLPRegressor(hidden_layer_sizes=sizes, activation="tanh", max_iter=3000,
                                 random_state=self.random_state).fit(X, X)   # learn to rebuild X from X
        return self

    def transform(self, X):                 # run only the first two layers (up to the bottleneck)
        W, b = self.net_.coefs_, self.net_.intercepts_
        h = np.tanh(np.asarray(X) @ W[0] + b[0])
        return np.tanh(h @ W[1] + b[1])

    def inverse_transform(self, Z):         # run the last two layers (bottleneck -> 15 columns)
        W, b = self.net_.coefs_, self.net_.intercepts_
        h = np.tanh(Z @ W[2] + b[2])
        return h @ W[3] + b[3]

# ---------------------------------------------------------------------------
# STEP 6: BUILD ALL FEATURE-EXTRACTION ALGORITHMS
# ---------------------------------------------------------------------------
# name: (model, scaler, family, supervised?)  -- every one reduces 15 columns to 2.
# NMF needs values that are never negative, so it gets MinMax scaling (0..1).
S = StandardScaler
M = lambda: MinMaxScaler(clip=True)      # clip=True keeps unseen test values inside 0..1 (NMF forbids negatives)
ALGOS = {
    "PCA":                      (PCA(2, random_state=RANDOM_STATE), S, "Linear", False),
    "Incremental PCA":          (IncrementalPCA(2, batch_size=100), S, "Linear", False),
    "Kernel PCA (RBF)":         (KernelPCA(2, kernel="rbf", gamma=0.05, fit_inverse_transform=True,
                                           alpha=0.1), S, "Kernel", False),
    "Sparse PCA":               (SparsePCA(2, alpha=1.0, random_state=RANDOM_STATE), S, "Linear", False),
    "Truncated SVD":            (TruncatedSVD(2, random_state=RANDOM_STATE), S, "Linear", False),
    "Factor Analysis":          (FactorAnalysis(2, random_state=RANDOM_STATE), S, "Linear", False),
    "FastICA (ICA)":            (FastICA(2, random_state=RANDOM_STATE, max_iter=1000), S, "Linear", False),
    "NMF":                      (NMF(2, init="nndsvda", max_iter=1000, random_state=RANDOM_STATE), M, "Linear", False),
    "LDA (supervised)":         (LinearDiscriminantAnalysis(n_components=2), S, "Supervised", True),
    "NCA (supervised)":         (NeighborhoodComponentsAnalysis(2, random_state=RANDOM_STATE), S, "Supervised", True),
    "Gaussian Random Proj.":    (GaussianRandomProjection(2, random_state=RANDOM_STATE), S, "Random", False),
    "Sparse Random Proj.":      (SparseRandomProjection(2, density=0.5, random_state=RANDOM_STATE), S, "Random", False),
    "MDS":                      (MDS(2, random_state=RANDOM_STATE, n_init=1, normalized_stress="auto"), S, "Manifold", False),
    "Isomap":                   (Isomap(n_neighbors=12, n_components=2), S, "Manifold", False),
    "LLE":                      (LocallyLinearEmbedding(n_neighbors=12, n_components=2, random_state=RANDOM_STATE), S, "Manifold", False),
    "Modified LLE":             (LocallyLinearEmbedding(n_neighbors=12, n_components=2, method="modified",
                                                        random_state=RANDOM_STATE), S, "Manifold", False),
    "Hessian LLE":              (LocallyLinearEmbedding(n_neighbors=30, n_components=2, method="hessian",
                                                        eigen_solver="dense", random_state=RANDOM_STATE), S, "Manifold", False),
    "LTSA":                     (LocallyLinearEmbedding(n_neighbors=30, n_components=2, method="ltsa",
                                                        eigen_solver="dense", random_state=RANDOM_STATE), S, "Manifold", False),
    "Spectral Embedding":       (SpectralEmbedding(2, n_neighbors=12, random_state=RANDOM_STATE), S, "Manifold", False),
    "t-SNE":                    (TSNE(2, perplexity=30, init="pca", random_state=RANDOM_STATE), S, "Manifold", False),
    "Autoencoder":              (AutoEncoder(2), S, "Neural network", False),
}
if umap is not None:
    ALGOS["UMAP"] = (umap.UMAP(n_components=2, random_state=RANDOM_STATE), S, "Manifold", False)
else:
    print("(UMAP skipped: run  pip install umap-learn  to include it)\n")

# These can only embed the data they were fitted on; they cannot transform NEW samples.
TRANSDUCTIVE = {"MDS", "Spectral Embedding", "t-SNE"}

# ---------------------------------------------------------------------------
# STEP 7: TRAIN AND SCORE EVERY ALGORITHM
# ---------------------------------------------------------------------------
knn = KNeighborsClassifier(n_neighbors=7)
rows, embeddings = [], {}
print("STEP 7: reducing 15 columns to 2 with every algorithm ...")
for name, (model, scaler, family, supervised) in ALGOS.items():
    try:
        t0 = time.time()
        Xin = scaler().fit_transform(X)
        Z = clone(model).fit_transform(Xin, y) if supervised else clone(model).fit_transform(Xin)
        Z = np.asarray(Z)
        embeddings[name] = Z
        if name in TRANSDUCTIVE:
            # cannot transform new samples: score the kNN on the embedding of all data
            acc = cross_val_score(knn, Z, y, cv=cv).mean()
            how = "embedding of all data"
        else:
            # fair test: inside every fold, learn the reduction on the training part only
            pipe = Pipeline([("scale", scaler()), ("reduce", clone(model)), ("knn", knn)])
            acc = cross_val_score(pipe, X, y, cv=cv).mean()
            how = "fold by fold"
        # reconstruction: rebuild the 15 columns from the 2 and compare (if the method can)
        try:
            m2 = clone(model).fit(Xin, y) if supervised else clone(model).fit(Xin)
            rebuilt = m2.inverse_transform(m2.transform(Xin))
            recon = r2_score(Xin, rebuilt)
        except Exception:
            recon = np.nan
        rows.append({"Algorithm": name, "Family": family, "kNN accuracy": acc,
                     "Trustworthiness": trustworthiness(Xs, Z, n_neighbors=10),
                     "Reconstruction R2": recon, "Seconds": time.time() - t0, "Scored by": how})
        print(f"  ok      {name:<24} accuracy {acc:.3f}")
    except Exception as error:
        rows.append({"Algorithm": name, "Family": family, "Scored by": f"FAILED: {type(error).__name__}"})
        print(f"  FAILED  {name:<24} {type(error).__name__}: {str(error)[:70]}")

# ---------------------------------------------------------------------------
# STEP 8: RESULTS TABLE
# ---------------------------------------------------------------------------
results = pd.DataFrame(rows).sort_values("kNN accuracy", ascending=False).reset_index(drop=True)
results.index += 1
print("\nSTEP 8: RESULTS (2 new columns from 15; best kNN accuracy first)\n")
print(results.round(3).to_string())
results.round(4).to_csv("dimred_results.csv", index_label="Rank")
base = cross_val_score(Pipeline([("s", StandardScaler()), ("k", knn)]), X, y, cv=cv).mean()
print(f"\nFor comparison: kNN on ALL 15 original columns scores {base:.3f}\n")

# ---------------------------------------------------------------------------
# STEP 9: CHARTS
# ---------------------------------------------------------------------------
classes = list(y.unique())
palette = {c: col for c, col in zip(classes, ["#1f77b4", "#d62728", "#2ca02c"])}
n = len(embeddings)
ncols = 5
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
for ax in axes.ravel():
    ax.axis("off")
for ax, (name, Z) in zip(axes.ravel(), embeddings.items()):
    ax.axis("on")
    for c in classes:
        ax.scatter(Z[y == c, 0], Z[y == c, 1], s=8, color=palette[c], label=c, alpha=0.7)
    acc = results.loc[results["Algorithm"] == name, "kNN accuracy"].iloc[0]
    ax.set_title(f"{name}  (acc {acc:.2f})", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
axes.ravel()[0].legend(fontsize=8, loc="best")
plt.tight_layout()
plt.savefig("dimred_plot.png", dpi=85)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, len(ratio) + 1), ratio, label="each component")
ax.plot(range(1, len(ratio) + 1), cumulative, "o-", color="darkred", label="running total")
ax.axhline(0.90, ls="--", color="grey")
ax.set_xlabel("PCA component"); ax.set_ylabel("share of information")
ax.set_title("Scree plot: 15 columns carry only a few real ideas"); ax.legend()
plt.tight_layout()
plt.savefig("dimred_scree.png", dpi=100)
print("STEP 9: charts saved: dimred_plot.png, dimred_scree.png\n")

# ---------------------------------------------------------------------------
# STEP 10: FEATURE SELECTION (keep a few ORIGINAL columns instead of making new ones)
# ---------------------------------------------------------------------------
class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop a column when it is almost a copy (|correlation| > 0.9) of an earlier one."""
    def __init__(self, threshold=0.9):
        self.threshold = threshold
    def fit(self, X, y=None):
        corr = np.abs(np.corrcoef(np.asarray(X), rowvar=False))
        keep = []
        for j in range(corr.shape[0]):
            if all(corr[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(keep)
        return self
    def transform(self, X):
        return np.asarray(X)[:, self.keep_]
    def get_support(self):
        mask = np.zeros(len(features), bool); mask[self.keep_] = True
        return mask

lr = LogisticRegression(max_iter=2000)
SELECTORS = {
    "Variance Threshold (<0.01, raw units)":        (VarianceThreshold(0.01), None),
    "Correlation Filter (drop near-copies)":        (CorrelationFilter(0.9), S),
    "SelectKBest, ANOVA F-test (4)":                (SelectKBest(f_classif, k=4), S),
    "SelectKBest, Mutual Information (4)":          (SelectKBest(mutual_info_classif, k=4), S),
    "RFE with Logistic Regression (4)":             (RFE(lr, n_features_to_select=4), S),
    "L1 / Lasso-style (Logistic L1)":               (SelectFromModel(LogisticRegression(penalty="l1", solver="saga", C=0.1, max_iter=5000)), S),
    "Random Forest importance (top 4)":             (SelectFromModel(RandomForestClassifier(100, random_state=RANDOM_STATE),
                                                                       max_features=4, threshold=-np.inf), S),
}
print("STEP 10: FEATURE SELECTION (kNN accuracy using only the kept original columns)")
print(f"  {'Method':<46} {'Kept':>4} {'Accuracy':>9}   Columns kept")
sel_rows = []
for name, (selector, scaler) in SELECTORS.items():
    pipe = Pipeline([("scale", scaler() if scaler else "passthrough"), ("select", clone(selector)), ("knn", knn)])
    acc = cross_val_score(pipe, X, y, cv=cv).mean()
    fitted = Pipeline([("scale", scaler() if scaler else "passthrough"), ("select", clone(selector))]).fit(X, y)
    mask = fitted.named_steps["select"].get_support()
    kept = [f for f, k in zip(features, mask) if k]
    sel_rows.append({"Method": name, "Columns kept": len(kept), "kNN accuracy": acc, "Which": ", ".join(kept)})
    print(f"  {name:<46} {len(kept):>4} {acc:9.3f}   {', '.join(kept)}")
pd.DataFrame(sel_rows).round(4).to_csv("feature_selection_results.csv", index=False)
print("\nSaved: dimred_results.csv, feature_selection_results.csv, dimred_plot.png, dimred_scree.png")
