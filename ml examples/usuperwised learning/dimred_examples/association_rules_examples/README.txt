ASSOCIATION RULE LEARNING - 12 algorithms, one dataset, one program (no extra libraries)
=======================================================================================
Files
  basket_data.xlsx                 sheets: Transactions (1000 supermarket baskets), Sequences (200 customers,
                                   visits in time order), Categories (item -> category), Notes. Synthetic data.
  all_association_rules.py         the program (11 commented steps)
  create_basket_dataset.py         optional: regenerates the Excel file

How to run
  1. pip install pandas openpyxl matplotlib numpy
  2. Keep the Excel file and the program in the same folder
  3. python all_association_rules.py

Algorithms (all hand-written)
  Frequent itemsets: Apriori, AIS, DHP, Partition, FP-Growth, Eclat, dEclat
  Summaries:         FP-Max (maximal itemsets), FP-Close (closed itemsets)
  Multi-level:       rules between categories (Dairy -> Bakery)
  Sequential:        GSP, PrefixSpan
  Measures:          support, confidence, lift, leverage, conviction

Output files
  association_rules.csv, category_rules.csv, sequential_patterns.csv,
  itemset_algorithms_timing.csv, association_plot.png

Notes
  - All 7 itemset algorithms must find identical itemsets and counts (checked in STEP 7).
  - Speed differences are tiny on 1000 baskets; they matter on millions.
  - FP-Max and FP-Close here are summaries computed from the frequent itemsets, not tree-based versions.
