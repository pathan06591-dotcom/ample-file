DIMENSIONALITY REDUCTION EXAMPLES - 21 algorithms + 7 feature-selection methods, one dataset
============================================================================================
Files
  grain_data.xlsx                      450 grain samples, 15 measurement columns, 3 varieties (synthetic)
                                       The 15 columns really describe 3 things (size, chemistry, colour)
                                       plus 3 useless columns.
  all_dimensionality_reduction.py      the program (10 commented steps)
  create_grain_dataset.py              optional: regenerates the Excel file

How to run
  1. pip install pandas openpyxl scikit-learn matplotlib       (optional: pip install umap-learn)
  2. Keep the Excel file and the program in the same folder
  3. python all_dimensionality_reduction.py

Output files
  dimred_results.csv, feature_selection_results.csv, dimred_plot.png, dimred_scree.png

Feature EXTRACTION (new columns): PCA, Incremental PCA, Kernel PCA, Sparse PCA, Truncated SVD,
  Factor Analysis, FastICA, NMF, LDA, NCA, Gaussian and Sparse Random Projection, MDS, Isomap,
  LLE, Modified LLE, Hessian LLE, LTSA, Spectral Embedding, t-SNE, Autoencoder (hand-written
  with a small neural network), UMAP (only if umap-learn is installed).
Feature SELECTION (keep original columns): Variance Threshold, Correlation Filter, SelectKBest
  (ANOVA and Mutual Information), RFE, L1 selection, Random Forest importance.

Notes
  - MDS, Spectral Embedding and t-SNE cannot transform NEW samples, so they are scored on the
    embedding of all data; all others are scored fold by fold (fair).
  - Results belong to this synthetic dataset and untuned settings.
