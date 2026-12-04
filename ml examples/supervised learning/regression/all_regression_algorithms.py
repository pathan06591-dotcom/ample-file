"""
ALL REGRESSION ALGORITHMS IN ONE PROGRAM  (single file, one dataset)
====================================================================
Goal   : run the whole list of 63 regression algorithms on ONE dataset and
         show clearly which ones ran, which are the same thing under another
         name, and which cannot be used on this kind of data.
Data   : house_prices_all_regression.xlsx  (keep it in the same folder)
Run    : python all_regression_algorithms.py   (takes a few minutes)

Steps in this file
  STEP 1   Import libraries
  STEP 2   Load the data from Excel
  STEP 3   Split into train and test
  STEP 4   Helper functions (preprocessing + one wrapper style for every model)
  STEP 5   Build every algorithm
  STEP 6   Train and score every algorithm on the PRICE (main comparison)
  STEP 7   Models with more than one output (Multivariate, Multi-task)
  STEP 8   Models for COUNT data (Poisson, Negative Binomial, Tweedie)
  STEP 9   Coverage table: all 63 items of your list
  STEP 10  Charts
  STEP 11  Predict a new house

Extra libraries (optional - only 3 algorithms need them):
  pip install xgboost lightgbm catboost
If they are missing, those 3 are skipped and everything else still runs.

Important note: your list has about 63 NAMES, not 63 different algorithms.
Some names are repeated (Polynomial appears twice, Bayesian Ridge twice,
Gradient Boosting and GBM are the same), some are families (Robust, Kernel SVR),
and 4 deep-learning models need images or sequences, which this table does not have.
STEP 9 shows exactly how each of the 63 names is handled.
"""

# ----------------------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ----------------------------------------------------------------------------
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from scipy.special import gammaln

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import (ARDRegression, BayesianRidge, ElasticNetCV,
                                  GammaRegressor, HuberRegressor, LarsCV,
                                  LassoCV, LassoLarsCV, LinearRegression,
                                  MultiTaskElasticNetCV, MultiTaskLassoCV,
                                  OrthogonalMatchingPursuitCV, PoissonRegressor,
                                  QuantileRegressor, RANSACRegressor, RidgeCV,
                                  TheilSenRegressor, TweedieRegressor)
from sklearn.metrics import (mean_absolute_error, mean_poisson_deviance,
                             mean_squared_error, r2_score)
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")   # hides harmless convergence warnings

# XGBoost, LightGBM and CatBoost are separate installs. Import them carefully.
MISSING_LIBS = []
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
    MISSING_LIBS.append("XGBoost")
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None
    MISSING_LIBS.append("LightGBM")
try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None
    MISSING_LIBS.append("CatBoost")

RANDOM_STATE = 42   # fixed number so the results are the same every run

# ----------------------------------------------------------------------------
# STEP 2: LOAD THE DATA FROM EXCEL
# ----------------------------------------------------------------------------
import glob
import os
HERE = os.path.dirname(os.path.abspath(__file__))     # folder that holds this program
os.chdir(HERE)                                        # so every file is read/written next to the program
# Find the Excel file even if the download added a prefix to its name
# (e.g. "0.house_prices_all_regression.xlsx" or "abc123-0.house_prices_all_regression.xlsx").
found = sorted(glob.glob("*house_prices_all_regression*.xlsx"))
if not found:
    raise FileNotFoundError("Put house_prices_all_regression.xlsx in the same folder as this program: " + HERE)
df = pd.read_excel(found[0], sheet_name="Data")
print("STEP 2: using file", found[0])
print("STEP 2: data loaded -", len(df), "rows")
print(df.head(), "\n")

# ----------------------------------------------------------------------------
# STEP 3: INPUTS, OUTPUTS AND TRAIN / TEST SPLIT
# ----------------------------------------------------------------------------
numeric_cols = ["Size_sqft", "Bedrooms", "Bathrooms", "Age_of_house", "Distance_to_city_km"]
category_cols = ["Location"]                    # text column

X = df[numeric_cols + category_cols]            # inputs (the same for every model)
y = df["Price_lakhs"]                           # main output: price
counts = df["Enquiries_per_month"]              # second output: a count (STEP 7 and 8 only)
Y2 = df[["Price_lakhs", "Enquiries_per_month"]]  # both outputs together (STEP 7)

# 80% train / 20% test. We split row numbers so every output uses the same split.
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=RANDOM_STATE)
X_train, X_test = X.loc[train_idx], X.loc[test_idx]
y_train, y_test = y.loc[train_idx], y.loc[test_idx]
print(f"STEP 3: {len(train_idx)} training rows, {len(test_idx)} test rows\n")

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ----------------------------------------------------------------------------
# STEP 4: HELPER FUNCTIONS
# ----------------------------------------------------------------------------
# Every algorithm is turned into ONE function with the same shape:
#
#       fit_predict(X_learn, y_learn, [X_a, X_b, ...])  ->  [predictions_a, predictions_b, ...]
#
# It learns from (X_learn, y_learn) and then predicts every table in the list.
# Because all 60+ algorithms look the same from outside, one loop (STEP 6) can
# train, test and cross-validate all of them - even the hand-written ones.

def make_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)   # scikit-learn 1.2 or newer
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)          # older scikit-learn


def make_preprocessor(scale=False, numeric=None, text=True):
    """Text column -> 0/1 columns. Optionally scale the number columns
    (same average and spread), which distance- and penalty-based models need."""
    numeric = numeric_cols if numeric is None else numeric
    parts = [("numbers", StandardScaler() if scale else "passthrough", numeric)]
    if text:
        parts.append(("text", make_encoder(), category_cols))
    return ColumnTransformer(parts)


def sk(make_model, scale=False, scale_y=False, numeric=None, text=True):
    """Wrap any scikit-learn style model: preprocessing + model (+ optional target scaling)."""
    def fit_predict(Xa, ya, Xbs):
        model = Pipeline([("prep", make_preprocessor(scale, numeric, text)),
                          ("model", make_model())])
        if scale_y:   # e.g. SVR and neural networks train better when the price is scaled too
            model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
        model.fit(Xa, ya)
        return [np.ravel(model.predict(Xb)) for Xb in Xbs]
    return fit_predict


# ---- Hand-written least squares family (OLS, WLS, GLS) ----------------------
def design_matrix(Xa, Xbs):
    """Numbers + 0/1 text columns + a column of ones (the intercept)."""
    prep = make_preprocessor(scale=False)
    Za = prep.fit_transform(Xa)
    add_one = lambda Z: np.column_stack([np.ones(len(Z)), Z])
    return add_one(Za), [add_one(prep.transform(Xb)) for Xb in Xbs]


def ols_fp(Xa, ya, Xbs):
    """OLS: choose coefficients that make the sum of squared errors smallest.
    np.linalg.lstsq solves the normal equations  (A'A) b = A'y  safely."""
    A, Bs = design_matrix(Xa, Xbs)
    beta = np.linalg.lstsq(A, ya.to_numpy(), rcond=None)[0]
    return [B @ beta for B in Bs]


def estimate_noise_sd(A, y):
    """Feasible weights: fit OLS first, then model how big the errors are
    as a straight line of the fitted price. Expensive houses -> bigger errors."""
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    fitted = A @ beta
    abs_resid = np.abs(y - fitted)
    S = np.column_stack([np.ones(len(y)), np.clip(fitted, 5, None)])
    g = np.linalg.lstsq(S, abs_resid, rcond=None)[0]
    return np.clip(S @ g, 1.0, None)          # estimated spread of the error for each house


def wls_fp(Xa, ya, Xbs):
    """WLS: like OLS, but each house counts with weight 1 / variance, so very noisy
    houses influence the line less.  b = (A'WA)^-1 A'W y"""
    A, Bs = design_matrix(Xa, Xbs)
    y_arr = ya.to_numpy()
    w = 1.0 / estimate_noise_sd(A, y_arr) ** 2
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(A * sw[:, None], y_arr * sw, rcond=None)[0]
    return [B @ beta for B in Bs]


def gls_fp(Xa, ya, Xbs):
    """GLS: the general form. We describe the errors with a covariance matrix Omega,
    'whiten' the data with its Cholesky factor L (Omega = L L'), then do OLS:
        b = (A' Omega^-1 A)^-1 A' Omega^-1 y.
    Here Omega is diagonal (independent errors with different sizes), so GLS gives the
    SAME answer as WLS. They only differ when errors are correlated (e.g. time series)."""
    A, Bs = design_matrix(Xa, Xbs)
    y_arr = ya.to_numpy()
    omega = np.diag(estimate_noise_sd(A, y_arr) ** 2)
    L = np.linalg.cholesky(omega)
    A_white = np.linalg.solve(L, A)
    y_white = np.linalg.solve(L, y_arr)
    beta = np.linalg.lstsq(A_white, y_white, rcond=None)[0]
    return [B @ beta for B in Bs]


# ---- Curve fitting with ONE input (size): Nonlinear, Exponential, ... --------
def curve_fp(function, start, lower, upper):
    """Nonlinear least squares with scipy.curve_fit. Uses only Size_sqft (in 1000s)."""
    def fit_predict(Xa, ya, Xbs):
        xa = Xa["Size_sqft"].to_numpy() / 1000.0
        params, _ = curve_fit(function, xa, ya.to_numpy(), p0=start,
                              bounds=(lower, upper), max_nfev=20000)
        return [function(Xb["Size_sqft"].to_numpy() / 1000.0, *params) for Xb in Xbs]
    return fit_predict


def isotonic_fp(Xa, ya, Xbs):
    """Isotonic: a step-like line that may only go UP as size grows (never down)."""
    model = IsotonicRegression(out_of_bounds="clip", y_min=0).fit(Xa["Size_sqft"], ya)
    return [model.predict(Xb["Size_sqft"]) for Xb in Xbs]


# ---- Radius neighbours: average of all houses within a distance --------------
def radius_fp(Xa, ya, Xbs):
    prep = make_preprocessor(scale=True)
    Za = prep.fit_transform(Xa)
    model = RadiusNeighborsRegressor(radius=1.5, weights="distance").fit(Za, ya)
    out = []
    for Xb in Xbs:
        pred = model.predict(prep.transform(Xb))
        # a house with NO neighbours inside the radius has no prediction -> use the overall average
        out.append(np.where(np.isnan(pred), ya.mean(), pred))
    return out


# ---- Random Forest Quantile Regression (Meinshausen 2006) --------------------
def forest_quantiles(Xa, ya, Xbs, quantiles):
    """For each new house, find the training houses that share a leaf with it in
    each tree. Those houses (weighted) form a distribution of prices; read the
    wanted quantiles (10%, 50%, 90% ...) straight from it."""
    prep = make_preprocessor(scale=False)
    Za = prep.fit_transform(Xa)
    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                   random_state=RANDOM_STATE, n_jobs=-1).fit(Za, ya)
    leaves_a = forest.apply(Za)                       # leaf number of every training house, per tree
    y_arr = ya.to_numpy()
    order = np.argsort(y_arr)
    y_sorted = y_arr[order]
    results = []
    for Xb in Xbs:
        leaves_b = forest.apply(prep.transform(Xb))
        W = np.zeros((len(leaves_b), len(Za)))
        for t in range(leaves_a.shape[1]):
            same_leaf = leaves_b[:, t][:, None] == leaves_a[:, t][None, :]
            W += same_leaf / same_leaf.sum(axis=1, keepdims=True)
        W /= leaves_a.shape[1]                        # each row of weights now adds up to 1
        cum = np.cumsum(W[:, order], axis=1)
        results.append({q: y_sorted[(cum >= q - 1e-9).argmax(axis=1)] for q in quantiles})
    return results


def forest_median_fp(Xa, ya, Xbs):
    return [r[0.5] for r in forest_quantiles(Xa, ya, Xbs, [0.5])]


# ---- Negative Binomial regression for counts (written with scipy) ------------
NEGBIN_ALPHA = {}     # remembers the estimated "extra variation" for printing

def negbin_fp(Xa, ya, Xbs):
    """Negative Binomial (NB2): like Poisson, but allows the variance to be bigger
    than the mean:  variance = mean + alpha * mean^2.  We find the coefficients and
    alpha by maximum likelihood (the most likely values given the data)."""
    prep = make_preprocessor(scale=True)
    Za = prep.fit_transform(Xa)
    A = np.column_stack([np.ones(len(Za)), Za])
    y_arr = ya.to_numpy().astype(float)

    def negative_log_likelihood(theta):
        beta, log_alpha = theta[:-1], theta[-1]
        mu = np.exp(np.clip(A @ beta, -20, 20))             # predicted average count (always > 0)
        r = 1.0 / np.exp(np.clip(log_alpha, -10, 5))
        ll = (gammaln(y_arr + r) - gammaln(r) - gammaln(y_arr + 1)
              + r * np.log(r / (r + mu)) + y_arr * np.log(mu / (r + mu)))
        return -ll.sum() + 1e-3 * np.sum(beta[1:] ** 2)     # tiny penalty keeps it stable

    start = np.zeros(A.shape[1] + 1)
    start[0] = np.log(y_arr.mean() + 0.1)
    fit = minimize(negative_log_likelihood, start, method="L-BFGS-B")
    beta = fit.x[:-1]
    NEGBIN_ALPHA["alpha"] = float(np.exp(fit.x[-1]))
    return [np.exp(np.column_stack([np.ones(len(Xb)), prep.transform(Xb)]) @ beta) for Xb in Xbs]


# ----------------------------------------------------------------------------
# STEP 5: BUILD EVERY ALGORITHM
# ----------------------------------------------------------------------------
# MODELS maps a short key -> fit_predict function. Settings are simple and
# untuned (except where a "CV" version picks its own penalty by cross-validation)
# so the comparison is fair and easy to read.
ALPHAS = np.logspace(-2, 2, 40)
MODELS = {}

# ---- 1. Linear family -------------------------------------------------------
MODELS["simple_linear"] = sk(LinearRegression, numeric=["Size_sqft"], text=False)   # ONE input only
MODELS["multiple_linear"] = sk(LinearRegression)                                    # all inputs
MODELS["polynomial"] = sk(lambda: make_pipeline(PolynomialFeatures(2, include_bias=False),
                                                LinearRegression()))
# Stepwise: add inputs one at a time (forward selection), keep going while the
# cross-validated score still improves by at least 0.005.
MODELS["stepwise"] = sk(lambda: make_pipeline(
    SequentialFeatureSelector(LinearRegression(), n_features_to_select="auto", tol=0.005,
                              direction="forward", cv=5),
    LinearRegression()))
MODELS["ols"] = ols_fp
MODELS["wls"] = wls_fp
MODELS["gls"] = gls_fp

# ---- 2. Regularization (scaling recommended) --------------------------------
MODELS["ridge"] = sk(lambda: RidgeCV(alphas=ALPHAS), scale=True)
MODELS["lasso"] = sk(lambda: LassoCV(cv=5, random_state=RANDOM_STATE), scale=True)
MODELS["elastic_net"] = sk(lambda: ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5,
                                                random_state=RANDOM_STATE), scale=True)
MODELS["bayesian_ridge"] = sk(BayesianRidge, scale=True)
MODELS["lars"] = sk(lambda: LarsCV(cv=5), scale=True)
MODELS["lasso_lars"] = sk(lambda: LassoLarsCV(cv=5), scale=True)
MODELS["omp"] = sk(lambda: OrthogonalMatchingPursuitCV(cv=5), scale=True)

# ---- 3. Nonlinear curves (size only; x is size in 1000 sq ft) ---------------
MODELS["nonlinear"] = curve_fp(lambda x, a, b, c: a + b * x ** c,
                               [0, 30, 1.5], [-200, 0, 0.1], [200, 500, 5])
MODELS["exponential"] = curve_fp(lambda x, a, b: a * np.exp(b * x),
                                 [10, 1], [0, 0], [500, 5])
MODELS["logarithmic"] = curve_fp(lambda x, a, b: a + b * np.log(x),
                                 [0, 50], [-500, 0], [500, 500])
MODELS["power"] = curve_fp(lambda x, a, b: a * x ** b,
                           [30, 1.5], [0, 0], [1000, 5])
MODELS["sigmoid"] = curve_fp(lambda x, L, k, x0: L / (1 + np.exp(-k * (x - x0))),
                             [300, 1, 2.5], [50, 0.01, 0], [1000, 10, 10])

# ---- 4. Trees (no scaling needed) -------------------------------------------
MODELS["decision_tree"] = sk(lambda: DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE))
MODELS["random_forest"] = sk(lambda: RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
MODELS["extra_trees"] = sk(lambda: ExtraTreesRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
MODELS["rf_quantile"] = forest_median_fp                       # median (50% quantile) of the forest
MODELS["gradient_boosting"] = sk(lambda: GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                                                   max_depth=3, random_state=RANDOM_STATE))
MODELS["hist_gb"] = sk(lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE))

# ---- 5. Boosting ------------------------------------------------------------
MODELS["adaboost"] = sk(lambda: AdaBoostRegressor(n_estimators=200, random_state=RANDOM_STATE))
MODELS["stochastic_gb"] = sk(lambda: GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                                               max_depth=3, subsample=0.5,
                                                               random_state=RANDOM_STATE))
if XGBRegressor is not None:
    MODELS["xgboost"] = sk(lambda: XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=3,
                                                random_state=RANDOM_STATE))
if LGBMRegressor is not None:
    MODELS["lightgbm"] = sk(lambda: LGBMRegressor(n_estimators=200, learning_rate=0.1, num_leaves=15,
                                                  random_state=RANDOM_STATE, verbose=-1))
if CatBoostRegressor is not None:
    def catboost_fp(Xa, ya, Xbs):
        # CatBoost reads the text column directly - no 0/1 columns needed
        model = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=4,
                                  cat_features=category_cols, random_state=RANDOM_STATE,
                                  verbose=0, allow_writing_files=False)
        model.fit(Xa, ya)
        return [model.predict(Xb) for Xb in Xbs]
    MODELS["catboost"] = catboost_fp

# ---- 6. Support Vector Regression (scale inputs AND price) ------------------
MODELS["svr_linear"] = sk(lambda: LinearSVR(C=10, epsilon=0.0, max_iter=50000, random_state=RANDOM_STATE),
                          scale=True, scale_y=True)
MODELS["svr_poly"] = sk(lambda: SVR(kernel="poly", degree=2, C=10, coef0=1), scale=True, scale_y=True)
MODELS["svr_rbf"] = sk(lambda: SVR(kernel="rbf", C=10), scale=True, scale_y=True)
# "Kernel SVR": SVR accepts ANY kernel. Here we pass our own function (a Laplacian kernel).
# (The built-in "sigmoid" kernel is not a valid kernel and can blow up, so it is not used.)
MODELS["svr_kernel"] = sk(lambda: SVR(kernel=lambda A, B: laplacian_kernel(A, B, gamma=0.1), C=10),
                         scale=True, scale_y=True)

# ---- 7. Bayesian -------------------------------------------------------------
MODELS["ard"] = sk(ARDRegression, scale=True)

# ---- 8. Nearest neighbours (scaling needed) ---------------------------------
MODELS["knn"] = sk(lambda: KNeighborsRegressor(n_neighbors=5), scale=True)
MODELS["radius_neighbors"] = radius_fp

# ---- 9. Other regression algorithms -----------------------------------------
MODELS["quantile"] = sk(lambda: QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs"), scale=True)
MODELS["huber"] = sk(lambda: HuberRegressor(max_iter=1000), scale=True)
MODELS["ransac"] = sk(lambda: RANSACRegressor(LinearRegression(), random_state=RANDOM_STATE))
MODELS["theil_sen"] = sk(lambda: TheilSenRegressor(random_state=RANDOM_STATE, max_subpopulation=3000), scale=True)
# Poisson, Gamma and Tweedie are "generalized linear models" with a log link.
# On the PRICE (positive, skewed) Gamma and Tweedie are natural; Poisson is allowed
# because the price is not negative, but it is really meant for counts (see STEP 8).
MODELS["poisson"] = sk(lambda: PoissonRegressor(alpha=1e-3, max_iter=2000), scale=True)
MODELS["gamma"] = sk(lambda: GammaRegressor(alpha=1e-3, max_iter=2000), scale=True)
MODELS["tweedie"] = sk(lambda: TweedieRegressor(power=1.5, alpha=1e-3, link="log", max_iter=2000), scale=True)
MODELS["pls"] = sk(lambda: PLSRegression(n_components=3), scale=True)
MODELS["pcr"] = sk(lambda: make_pipeline(PCA(n_components=4), LinearRegression()), scale=True)
MODELS["gp"] = sk(lambda: GaussianProcessRegressor(
    kernel=ConstantKernel(1.0) * RBF(length_scale=3.0) + WhiteKernel(0.1),
    normalize_y=True, random_state=RANDOM_STATE), scale=True)
MODELS["isotonic"] = isotonic_fp

# ---- 10. Neural networks (tabular). CNN / RNN / LSTM / Transformer: see STEP 9 -
MODELS["ann"] = sk(lambda: MLPRegressor(hidden_layer_sizes=(32,), max_iter=3000,
                                        random_state=RANDOM_STATE), scale=True, scale_y=True)
MODELS["dnn"] = sk(lambda: MLPRegressor(hidden_layer_sizes=(64, 64, 32), max_iter=3000,
                                        random_state=RANDOM_STATE), scale=True, scale_y=True)

print(f"STEP 5: {len(MODELS)} algorithms built")
if MISSING_LIBS:
    print("        not installed (skipped):", ", ".join(MISSING_LIBS),
          "-> run: pip install xgboost lightgbm catboost")
print()

# ----------------------------------------------------------------------------
# THE CATALOG: all 63 names from your list, and how each one is handled
# ----------------------------------------------------------------------------
# kind = "run"      -> trained in STEP 6 (key in MODELS)
#        "alias"    -> same algorithm as another entry (key points to it)
#        "section"  -> trained in STEP 7 or STEP 8 (different outputs)
#        "umbrella" -> a family name; its members are listed separately
#        "na"       -> cannot be used on this kind of data (reason given)
DL_REASON = ("needs a deep-learning library (PyTorch/TensorFlow) and image or "
             "sequence data; this table has neither")
CATALOG = [
    # number, name, family, key, kind, note
    (1, "Simple Linear Regression", "Linear", "simple_linear", "run", "size column only"),
    (2, "Multiple Linear Regression", "Linear", "multiple_linear", "run", ""),
    (3, "Polynomial Regression", "Linear", "polynomial", "run", "degree 2"),
    (4, "Stepwise Regression", "Linear", "stepwise", "run", "forward selection by cross-validation score (not p-values)"),
    (5, "Multivariate Regression", "Linear", "multivariate", "section", "several outputs at once (STEP 7)"),
    (6, "Ordinary Least Squares (OLS)", "Linear", "ols", "run", "same answer as #2, written by hand"),
    (7, "Weighted Least Squares (WLS)", "Linear", "wls", "run", "weights = 1 / estimated error variance"),
    (8, "Generalized Least Squares (GLS)", "Linear", "gls", "run", "equals WLS here: errors are independent"),
    (9, "Ridge Regression (L2)", "Regularization", "ridge", "run", ""),
    (10, "Lasso Regression (L1)", "Regularization", "lasso", "run", ""),
    (11, "Elastic Net Regression", "Regularization", "elastic_net", "run", ""),
    (12, "Bayesian Ridge Regression", "Regularization", "bayesian_ridge", "run", ""),
    (13, "LARS (Least Angle Regression)", "Regularization", "lars", "run", ""),
    (14, "Lasso Lars Regression", "Regularization", "lasso_lars", "run", ""),
    (15, "Orthogonal Matching Pursuit (OMP)", "Regularization", "omp", "run", ""),
    (16, "Polynomial Regression", "Nonlinear", "polynomial", "alias", "same as #3 (listed twice)"),
    (17, "Nonlinear Regression", "Nonlinear", "nonlinear", "run", "general curve a + b*size^c (size only)"),
    (18, "Exponential Regression", "Nonlinear", "exponential", "run", "a*exp(b*size) (size only)"),
    (19, "Logarithmic Regression", "Nonlinear", "logarithmic", "run", "a + b*ln(size) (size only)"),
    (20, "Power Regression", "Nonlinear", "power", "run", "a*size^b (size only)"),
    (21, "Sigmoid Regression", "Nonlinear", "sigmoid", "run", "S-curve with a ceiling (size only)"),
    (22, "Decision Tree Regression", "Trees", "decision_tree", "run", ""),
    (23, "Random Forest Regression", "Trees", "random_forest", "run", ""),
    (24, "Extra Trees Regression", "Trees", "extra_trees", "run", ""),
    (25, "Random Forest Quantile Regression", "Trees", "rf_quantile", "run", "median shown; 10%/50%/90% in STEP 11"),
    (26, "Gradient Boosting Regression", "Trees", "gradient_boosting", "run", ""),
    (27, "HistGradientBoosting Regression", "Trees", "hist_gb", "run", ""),
    (28, "AdaBoost Regression", "Boosting", "adaboost", "run", ""),
    (29, "XGBoost Regression", "Boosting", "xgboost", "run", "needs: pip install xgboost"),
    (30, "LightGBM Regression", "Boosting", "lightgbm", "run", "needs: pip install lightgbm"),
    (31, "CatBoost Regression", "Boosting", "catboost", "run", "needs: pip install catboost"),
    (32, "Gradient Boosting Machine (GBM)", "Boosting", "gradient_boosting", "alias", "same as #26"),
    (33, "Stochastic Gradient Boosting", "Boosting", "stochastic_gb", "run", "gradient boosting on random 50% of rows per tree"),
    (34, "Linear SVR", "SVR", "svr_linear", "run", ""),
    (35, "Polynomial SVR", "SVR", "svr_poly", "run", "degree 2 kernel"),
    (36, "RBF SVR", "SVR", "svr_rbf", "run", ""),
    (37, "Kernel SVR", "SVR", "svr_kernel", "run", "umbrella name; #34-#36 are kernels too, this passes a custom Laplacian kernel"),
    (38, "Bayesian Linear Regression", "Bayesian", "bayesian_ridge", "alias", "scikit-learn's Bayesian linear model is Bayesian Ridge (#12)"),
    (39, "Bayesian Ridge Regression", "Bayesian", "bayesian_ridge", "alias", "same as #12 (listed twice)"),
    (40, "ARD Regression", "Bayesian", "ard", "run", ""),
    (41, "K-Nearest Neighbors (KNN)", "Neighbours", "knn", "run", ""),
    (42, "Radius Neighbors Regression", "Neighbours", "radius_neighbors", "run", "all houses within a distance, not a fixed count"),
    (43, "Quantile Regression", "Other", "quantile", "run", "median (50%) line"),
    (44, "Robust Regression", "Other", None, "umbrella", "family name: see Huber #45, RANSAC #46, Theil-Sen #47"),
    (45, "Huber Regression", "Other", "huber", "run", ""),
    (46, "RANSAC Regression", "Other", "ransac", "run", ""),
    (47, "Theil-Sen Regression", "Other", "theil_sen", "run", ""),
    (48, "Poisson Regression", "Other", "poisson", "run", "on price here; proper use on counts in STEP 8"),
    (49, "Gamma Regression", "Other", "gamma", "run", ""),
    (50, "Tweedie Regression", "Other", "tweedie", "run", "power 1.5; also on counts in STEP 8"),
    (51, "Negative Binomial Regression", "Other", "neg_binomial", "section", "needs COUNT data (STEP 8)"),
    (52, "Partial Least Squares (PLS)", "Other", "pls", "run", ""),
    (53, "Principal Component Regression (PCR)", "Other", "pcr", "run", ""),
    (54, "Gaussian Process Regression", "Other", "gp", "run", ""),
    (55, "Isotonic Regression", "Other", "isotonic", "run", "size only, price may only rise with size"),
    (56, "Multi-task Elastic Net", "Other", "mt_elastic_net", "section", "several outputs at once (STEP 7)"),
    (57, "Multi-task Lasso", "Other", "mt_lasso", "section", "several outputs at once (STEP 7)"),
    (58, "Artificial Neural Network (ANN)", "Neural networks", "ann", "run", "1 hidden layer"),
    (59, "Deep Neural Network (DNN)", "Neural networks", "dnn", "run", "3 hidden layers"),
    (60, "Convolutional Neural Network (CNN)", "Neural networks", None, "na", DL_REASON),
    (61, "Recurrent Neural Network (RNN)", "Neural networks", None, "na", DL_REASON),
    (62, "LSTM Regression", "Neural networks", None, "na", DL_REASON),
    (63, "Transformer-based Regression", "Neural networks", None, "na", DL_REASON),
]
FAMILY_OF = {}                    # key -> family (first catalog entry that uses the key)
for no, name, family, key, kind, note in CATALOG:
    if key and kind == "run":
        FAMILY_OF.setdefault(key, family)
NAME_OF = {key: name for no, name, family, key, kind, note in CATALOG if key and kind == "run"}

# ----------------------------------------------------------------------------
# STEP 6: TRAIN AND SCORE EVERY ALGORITHM ON THE PRICE
# ----------------------------------------------------------------------------
#   Train R2  - fit on the data the model learned from
#   Test R2   - fit on 20% hidden houses (1.0 = perfect, 0 = no better than the average)
#   Test MAE  - average mistake in lakhs (lower is better)
#   Test RMSE - like MAE but punishes big mistakes more
#   CV R2     - average R2 over 5 different train/test splits of ALL the data
#               (the most reliable score)
rows = []
print("STEP 6: training algorithms on the price ...")
for key, fit_predict in MODELS.items():
    try:
        start = time.time()
        pred_train, pred_test = fit_predict(X_train, y_train, [X_train, X_test])
        seconds = time.time() - start

        cv_scores = []
        for learn, check in cv.split(X):
            pred_check, = fit_predict(X.iloc[learn], y.iloc[learn], [X.iloc[check]])
            cv_scores.append(r2_score(y.iloc[check], pred_check))

        rows.append({
            "Key": key, "Algorithm": NAME_OF.get(key, key), "Family": FAMILY_OF.get(key, ""),
            "Train R2": r2_score(y_train, pred_train), "Test R2": r2_score(y_test, pred_test),
            "Test MAE": mean_absolute_error(y_test, pred_test),
            "Test RMSE": np.sqrt(mean_squared_error(y_test, pred_test)),
            "CV R2": float(np.mean(cv_scores)), "Seconds": seconds,
        })
        print(f"  ok      {NAME_OF.get(key, key):<40} CV R2 = {rows[-1]['CV R2']:.4f}")
    except Exception as error:      # one failing model must not stop the others
        rows.append({"Key": key, "Algorithm": NAME_OF.get(key, key), "Family": FAMILY_OF.get(key, ""),
                     "Error": f"{type(error).__name__}: {str(error)[:80]}"})
        print(f"  FAILED  {NAME_OF.get(key, key):<40} {type(error).__name__}: {str(error)[:80]}")

results = pd.DataFrame(rows)
ok = results[results["CV R2"].notna()].sort_values("CV R2", ascending=False).reset_index(drop=True)
ok.index += 1
shown = ["Algorithm", "Family", "Train R2", "Test R2", "Test MAE", "Test RMSE", "CV R2", "Seconds"]
print("\nRESULTS ON PRICE (best CV R2 first)\n")
print(ok[shown].round(3).to_string())
ok.drop(columns="Key").round(4).to_csv("all_regression_results.csv", index_label="Rank")
print("\nSaved results to all_regression_results.csv")

# ----------------------------------------------------------------------------
# STEP 7: MODELS WITH MORE THAN ONE OUTPUT (Multivariate, Multi-task)
# ----------------------------------------------------------------------------
# These predict Price AND Enquiries_per_month together. We scale both outputs so
# the penalty treats them fairly. Score = R2 of each output on the hidden houses.
def multi_output(make_model):
    def fit_predict(Xa, Ya, Xbs):
        model = TransformedTargetRegressor(
            regressor=Pipeline([("prep", make_preprocessor(scale=True)), ("model", make_model())]),
            transformer=StandardScaler())
        model.fit(Xa, Ya)
        return [model.predict(Xb) for Xb in Xbs]
    return fit_predict

multi_models = {
    "multivariate": ("Multivariate Linear (both outputs at once)", multi_output(LinearRegression)),
    "mt_elastic_net": ("Multi-task Elastic Net", multi_output(
        lambda: MultiTaskElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5, random_state=RANDOM_STATE))),
    "mt_lasso": ("Multi-task Lasso", multi_output(lambda: MultiTaskLassoCV(cv=5, random_state=RANDOM_STATE))),
    "separate_lasso": ("(for comparison) separate Lasso per output", multi_output(
        lambda: MultiOutputRegressor(LassoCV(cv=5, random_state=RANDOM_STATE)))),
}
Y2_train, Y2_test = Y2.loc[train_idx], Y2.loc[test_idx]
MULTI = {}
print("\nSTEP 7: several outputs at once (test R2 per output)")
print(f"  {'Model':<46} {'Price':>7} {'Enquiries':>10}")
for key, (label, fit_predict) in multi_models.items():
    pred, = fit_predict(X_train, Y2_train, [X_test])
    r2_price = r2_score(Y2_test["Price_lakhs"], pred[:, 0])
    r2_enq = r2_score(Y2_test["Enquiries_per_month"], pred[:, 1])
    MULTI[key] = (r2_price, r2_enq)
    print(f"  {label:<46} {r2_price:7.3f} {r2_enq:10.3f}")

# ----------------------------------------------------------------------------
# STEP 8: MODELS FOR COUNT DATA (Poisson, Negative Binomial, Tweedie)
# ----------------------------------------------------------------------------
# Enquiries_per_month is a COUNT: 0, 1, 2, ... never negative, and the spread grows
# with the average. Count models respect that. We compare them with:
#   - "predict the average" (a model that has learned nothing)
#   - plain Linear Regression (can predict impossible negative counts)
# Score:  MAE (lower is better) and "explained deviance" D2
#         (1.0 = perfect, 0 = no better than the average, like R2 for counts).
c_train, c_test = counts.loc[train_idx], counts.loc[test_idx]
count_models = {
    "Predict the average (baseline)": sk(DummyRegressor),
    "Linear Regression (can go negative)": sk(LinearRegression),
    "Poisson Regression": sk(lambda: PoissonRegressor(alpha=1e-3, max_iter=2000), scale=True),
    "Negative Binomial Regression": negbin_fp,
    "Tweedie Regression (power 1.5)": sk(lambda: TweedieRegressor(power=1.5, alpha=1e-3, link="log",
                                                                  max_iter=2000), scale=True),
}
COUNT = {}
floor = lambda p: np.clip(p, 1e-3, None)      # deviance needs positive predictions
baseline_dev = None
print("\nSTEP 8: count models on Enquiries_per_month (test houses)")
print(f"  {'Model':<40} {'MAE':>6} {'Poisson deviance':>17} {'D2':>7}")
for label, fit_predict in count_models.items():
    pred, = fit_predict(X_train, c_train, [X_test])
    dev = mean_poisson_deviance(c_test, floor(pred))
    if baseline_dev is None:
        baseline_dev = dev
    d2 = 1 - dev / baseline_dev
    COUNT[label] = (mean_absolute_error(c_test, pred), dev, d2)
    print(f"  {label:<40} {COUNT[label][0]:6.3f} {dev:17.3f} {d2:7.3f}")
print(f"  (Negative Binomial estimated extra variation alpha = {NEGBIN_ALPHA.get('alpha', float('nan')):.3f}; "
      f"alpha near 0 would mean Poisson is enough)")

# ----------------------------------------------------------------------------
# STEP 9: COVERAGE TABLE - ALL 63 ITEMS OF YOUR LIST
# ----------------------------------------------------------------------------
by_key = ok.set_index("Key")
failed = {r["Key"]: r["Error"] for _, r in results.iterrows() if isinstance(r.get("Error"), str)}
section_text = {
    "multivariate": lambda: f"STEP 7: test R2 price {MULTI['multivariate'][0]:.3f}, enquiries {MULTI['multivariate'][1]:.3f}",
    "mt_elastic_net": lambda: f"STEP 7: test R2 price {MULTI['mt_elastic_net'][0]:.3f}, enquiries {MULTI['mt_elastic_net'][1]:.3f}",
    "mt_lasso": lambda: f"STEP 7: test R2 price {MULTI['mt_lasso'][0]:.3f}, enquiries {MULTI['mt_lasso'][1]:.3f}",
    "neg_binomial": lambda: "STEP 8: count data, D2 = {:.3f}".format(COUNT["Negative Binomial Regression"][2]),
}
cover_rows = []
for no, name, family, key, kind, note in CATALOG:
    if kind in ("run", "alias") and key in by_key.index:
        score = f"CV R2 {by_key.loc[key, 'CV R2']:.3f}, test R2 {by_key.loc[key, 'Test R2']:.3f}"
        status = "Ran" if kind == "run" else "Same as another"
        detail = f"{score}" + (f" | {note}" if note else "")
    elif kind in ("run", "alias") and key in failed:
        status, detail = "Failed", failed[key]
    elif kind in ("run", "alias"):
        status, detail = "Skipped", f"library not installed ({note})"
    elif kind == "section":
        status, detail = "Ran (other outputs)", section_text[key]()
    elif kind == "umbrella":
        status, detail = "Family name", note
    else:
        status, detail = "Not applicable", note
    cover_rows.append({"No": no, "Algorithm": name, "Family": family, "Status": status, "Result / note": detail})

coverage = pd.DataFrame(cover_rows)
print("\nSTEP 9: COVERAGE OF YOUR 63-ITEM LIST\n")
print(coverage.to_string(index=False, max_colwidth=95))
coverage.to_csv("all_63_coverage.csv", index=False)
print("\nSummary:", coverage["Status"].value_counts().to_dict())
print("Saved coverage to all_63_coverage.csv")

# ----------------------------------------------------------------------------
# STEP 10: CHARTS
# ----------------------------------------------------------------------------
plot_df = ok.iloc[::-1]                              # best at the top
families = list(dict.fromkeys(plot_df["Family"]))
colors = {f: plt.cm.tab10(i % 10) for i, f in enumerate(families)}
fig, axes = plt.subplots(1, 2, figsize=(16, max(8, 0.32 * len(plot_df) + 2)))

pos = np.arange(len(plot_df))
axes[0].barh(pos, plot_df["CV R2"], color=[colors[f] for f in plot_df["Family"]])
axes[0].set_yticks(pos)
axes[0].set_yticklabels(plot_df["Algorithm"], fontsize=8)
axes[0].set_xlim(min(0, plot_df["CV R2"].min() - 0.05), 1)
axes[0].set_xlabel("CV R2 (5 splits; higher is better, 1.0 = perfect)")
axes[0].set_title("Accuracy on unseen houses")
axes[0].grid(axis="x")
axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in families],
               labels=families, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=5, fontsize=8)   # legend below the chart

axes[1].barh(pos, plot_df["Test MAE"], color=[colors[f] for f in plot_df["Family"]])
axes[1].set_yticks(pos)
axes[1].set_yticklabels(plot_df["Algorithm"], fontsize=8)
axes[1].set_xlabel("Average error in lakhs (lower is better)")
axes[1].set_title("Test MAE")
axes[1].grid(axis="x")

plt.tight_layout()
plt.savefig("all_regression_plot.png", dpi=110, bbox_inches="tight")
plt.show()

# ----------------------------------------------------------------------------
# STEP 11: PREDICT A NEW HOUSE
# ----------------------------------------------------------------------------
new_house = pd.DataFrame({
    "Size_sqft": [1800], "Bedrooms": [3], "Bathrooms": [2], "Age_of_house": [8],
    "Distance_to_city_km": [6.0], "Location": ["Suburb"],
})
print("\nSTEP 11: new house = 1800 sq ft, 3 bed, 2 bath, 8 years old, 6 km, Suburb\n")
print("Price predicted by the 5 best algorithms (by CV R2):")
for key in ok["Key"].head(5):
    price_pred, = MODELS[key](X_train, y_train, [new_house])
    print(f"  {NAME_OF.get(key, key):<40} {price_pred[0]:8.2f} lakhs")

q = forest_quantiles(X_train, y_train, [new_house], [0.1, 0.5, 0.9])[0]
print(f"\nRandom Forest Quantile Regression: price is between {q[0.1][0]:.1f} and {q[0.9][0]:.1f} lakhs "
      f"with 80% probability (median {q[0.5][0]:.1f}).")

for label in ["Poisson Regression", "Negative Binomial Regression"]:
    enq, = count_models[label](X_train, c_train, [new_house])
    print(f"{label}: expected enquiries per month = {enq[0]:.1f}")
