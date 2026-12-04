CLUSTERING EXAMPLES - 13 algorithms, one dataset, one program
=============================================================
Files
  customer_data.xlsx               300 shop customers (Age, Annual_Income_k, Spending_Score, Visits_per_month)
                                   True_Group = hidden answer, used ONLY to check results
  all_clustering_algorithms.py     the program (10 commented steps)
  create_customer_dataset.py       optional: regenerates the Excel file

How to run
  1. pip install pandas openpyxl scikit-learn scipy matplotlib
  2. Keep the Excel file and the program in the same folder
  3. python all_clustering_algorithms.py

Output files
  clustering_results.csv, clustering_plot.png, fuzzy_memberships.csv, customers_with_clusters.csv

The 13 algorithms
  1 K-Means   2 K-Medoids (hand-written)   3 Hierarchical (Ward tree)   4 Agglomerative
  5 Divisive (Bisecting K-Means)   6 DBSCAN   7 OPTICS   8 Mean Shift   9 Gaussian Mixture
  10 Spectral   11 BIRCH   12 Affinity Propagation   13 Fuzzy C-Means (hand-written)

Notes
  - K-Medoids and Fuzzy C-Means are written with numpy because scikit-learn does not include them.
  - Results belong to this synthetic data and these simple settings; DBSCAN, OPTICS and Mean Shift
    depend strongly on their settings (eps, min_samples, xi, bandwidth).
