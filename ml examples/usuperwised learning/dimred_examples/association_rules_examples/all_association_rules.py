"""
ALL ASSOCIATION RULE LEARNING ALGORITHMS IN ONE PROGRAM (one dataset)
=====================================================================
Data : basket_data.xlsx (keep it in the same folder as this program)
Run  : python all_association_rules.py
No extra library is needed: every algorithm is written by hand with plain Python,
so you can read exactly how it works.

Idea : find items that are bought together ("if Bread then Butter").
  support     share of baskets that contain the itemset
  confidence  of the baskets with the left side, the share that also have the right side
  lift        confidence / how common the right side is anyway. Above 1 = a real link,
              1 = coincidence, below 1 = items avoid each other.

Algorithms (all find the SAME frequent itemsets - the check in STEP 7 proves it)
  1 Apriori           level by level, prune candidates using the "Apriori rule"
  2 AIS               the original (1993) method; grows itemsets from each basket
  3 DHP               Apriori + hash table that throws away useless pairs early
  4 Partition         mine small parts of the data, then verify with ONE full scan
  5 FP-Growth         compress baskets into a tree, mine the tree (no candidates)
  6 Eclat             vertical format: each item keeps the list of baskets it is in
  7 dEclat            Eclat with "diffsets" (stores only the differences)
  8 FP-Max            only MAXIMAL itemsets (no frequent bigger set contains them)
  9 FP-Close          only CLOSED itemsets (lossless summary)
  10 Multi-level      rules between categories (Dairy -> Bakery) as well as items
  11 GSP              sequential patterns, level by level (item A, LATER item B)
  12 PrefixSpan       sequential patterns by pattern growth

Steps
  STEP 1   Import libraries
  STEP 2   Load the data from Excel
  STEP 3   Settings (minimum support and confidence)
  STEP 4   Helper: one-hot view of the baskets
  STEP 5   The algorithms
  STEP 6   Run and time every itemset algorithm
  STEP 7   Check that they agree
  STEP 8   Make rules and measure them
  STEP 9   Maximal / closed itemsets and multi-level rules
  STEP 10  Sequential patterns (GSP, PrefixSpan)
  STEP 11  Charts
"""

# ---------------------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ---------------------------------------------------------------------------
import glob
import math
import os
import time
import zlib
from collections import defaultdict
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# STEP 2: LOAD THE DATA FROM EXCEL
# ---------------------------------------------------------------------------
file = sorted(glob.glob("*basket_data*.xlsx"))[0]
trans_df = pd.read_excel(file, sheet_name="Transactions")
seq_df = pd.read_excel(file, sheet_name="Sequences")
cat_df = pd.read_excel(file, sheet_name="Categories")
T = [frozenset(s.split(", ")) for s in trans_df["Items"]]          # each basket = a set of items
CATEGORY = dict(zip(cat_df["Item"], cat_df["Category"]))
print(f"STEP 2: {len(T)} baskets, {len(set().union(*T))} different items, "
      f"average basket {np.mean([len(t) for t in T]):.1f} items")
print(trans_df.head(), "\n")

# ---------------------------------------------------------------------------
# STEP 3: SETTINGS
# ---------------------------------------------------------------------------
MIN_SUPPORT = 0.03        # itemset must appear in at least 3% of baskets
MIN_CONFIDENCE = 0.5      # rule must be right at least 50% of the time
N = len(T)
MIN_COUNT = math.ceil(MIN_SUPPORT * N)
print(f"STEP 3: minimum support {MIN_SUPPORT:.0%} (= {MIN_COUNT} baskets), minimum confidence {MIN_CONFIDENCE:.0%}\n")

# ---------------------------------------------------------------------------
# STEP 4: HELPER - count single items
# ---------------------------------------------------------------------------
def frequent_items(transactions, min_count):
    counts = defaultdict(int)
    for t in transactions:
        for i in t:
            counts[i] += 1
    return {frozenset([i]): c for i, c in counts.items() if c >= min_count}

# ---------------------------------------------------------------------------
# STEP 5: THE ALGORITHMS
# ---------------------------------------------------------------------------
STATS = {}      # name -> number of candidate itemsets that had to be counted

# ---- 1. APRIORI -------------------------------------------------------------
def join_and_prune(prev_level, k):
    """Build size-k candidates from frequent (k-1)-itemsets. PRUNE any candidate that has
    an infrequent subset: if {A,B} is rare then {A,B,C} cannot be frequent (Apriori rule)."""
    prev_sorted = sorted(tuple(sorted(s)) for s in prev_level)
    prev_set = set(prev_level)
    out = []
    for a, b in combinations(prev_sorted, 2):
        if a[:-1] == b[:-1]:                                    # share the first k-2 items
            cand = frozenset(a + (b[-1],))
            if all(cand - {x} in prev_set for x in cand):       # every smaller subset frequent?
                out.append(cand)
    return out

def apriori_from(transactions, min_count, level, k, result, counted):
    """Continue Apriori from level k (given the frequent (k-1)-itemsets in `level`)."""
    while level:
        cands = join_and_prune(level, k)
        counted[0] += len(cands)
        counts = {c: 0 for c in cands}
        for t in transactions:                                  # one pass over all baskets per level
            for c in cands:
                if c <= t:
                    counts[c] += 1
        level = {c: n for c, n in counts.items() if n >= min_count}
        result.update(level)
        k += 1
    return result

def apriori(transactions, min_count):
    counted = [0]
    level = frequent_items(transactions, min_count)
    result = dict(level)
    apriori_from(transactions, min_count, level, 2, result, counted)
    STATS["Apriori"] = counted[0]
    return result

# ---- 2. AIS -----------------------------------------------------------------
def ais(transactions, min_count):
    """AIS (1993): candidates are created ON THE FLY while reading each basket by adding
    the basket's later items to itemsets found frequent in the previous pass. It makes many
    more useless candidates than Apriori, which is why Apriori replaced it."""
    level = frequent_items(transactions, min_count)
    result, generated = dict(level), 0
    while level:
        counts = defaultdict(int)
        for t in transactions:
            for f in level:
                if f <= t:
                    for item in t:
                        if item > max(f):                       # only extend with a bigger item
                            counts[f | {item}] += 1
        generated += len(counts)
        level = {c: n for c, n in counts.items() if n >= min_count}
        result.update(level)
    STATS["AIS"] = generated
    return result

# ---- 3. DHP (Direct Hashing and Pruning) ------------------------------------
def dhp(transactions, min_count, n_buckets=61):
    """While counting single items, hash EVERY pair in each basket into a small table.
    A pair whose bucket total is below min_count cannot be frequent, so it is dropped
    before it is ever counted."""
    bucket = [0] * n_buckets
    h = lambda pair: zlib.crc32("|".join(sorted(pair)).encode()) % n_buckets
    for t in transactions:
        for pair in combinations(sorted(t), 2):
            bucket[h(pair)] += 1
    L1 = frequent_items(transactions, min_count)
    items = sorted(next(iter(s)) for s in L1)
    pairs_all = list(combinations(items, 2))
    pairs = [frozenset(p) for p in pairs_all if bucket[h(p)] >= min_count]     # hash filter
    counts = {p: 0 for p in pairs}
    for t in transactions:
        for p in pairs:
            if p <= t:
                counts[p] += 1
    L2 = {p: n for p, n in counts.items() if n >= min_count}
    result = dict(L1); result.update(L2)
    counted = [len(pairs)]
    apriori_from(transactions, min_count, L2, 3, result, counted)
    STATS["DHP"] = counted[0]
    STATS["DHP pairs saved by hash"] = len(pairs_all) - len(pairs)
    return result

# ---- 4. PARTITION -----------------------------------------------------------
def partition(transactions, min_count, n_parts=4):
    """Split baskets into parts; anything frequent overall MUST be frequent in at least one
    part. Mine each part (small, fits in memory), then do ONE full scan to confirm."""
    size = math.ceil(len(transactions) / n_parts)
    candidates = set()
    for p in range(n_parts):
        part = transactions[p * size:(p + 1) * size]
        local_min = max(1, math.floor(min_count * len(part) / len(transactions)))
        candidates |= set(apriori(part, local_min))
    counts = {c: 0 for c in candidates}
    for t in transactions:                                       # the single global scan
        for c in candidates:
            if c <= t:
                counts[c] += 1
    STATS["Partition"] = len(candidates)
    return {c: n for c, n in counts.items() if n >= min_count}

# ---- 5. FP-GROWTH -----------------------------------------------------------
class FPNode:
    def __init__(self, item, parent):
        self.item, self.parent, self.count, self.children = item, parent, 0, {}

def build_fp_tree(weighted_transactions, min_count):
    """FP-tree: baskets sharing the same start (most popular items first) share the same branch."""
    counts = defaultdict(int)
    for items, w in weighted_transactions:
        for i in items:
            counts[i] += w
    keep = {i: c for i, c in counts.items() if c >= min_count}
    order = {i: r for r, (i, _) in enumerate(sorted(keep.items(), key=lambda x: (-x[1], x[0])))}
    root, header = FPNode(None, None), defaultdict(list)
    for items, w in weighted_transactions:
        node = root
        for i in sorted((i for i in items if i in keep), key=order.get):
            if i not in node.children:
                node.children[i] = FPNode(i, node)
                header[i].append(node.children[i])
            node = node.children[i]
            node.count += w
    return header, keep

def fp_growth(transactions, min_count):
    result = {}
    def mine(weighted, suffix):
        header, keep = build_fp_tree(weighted, min_count)
        for item in sorted(keep, key=lambda i: (keep[i], i)):      # least frequent first
            new_set = suffix | {item}
            result[frozenset(new_set)] = keep[item]
            # conditional pattern base: the paths above every node of this item
            base = []
            for node in header[item]:
                path, p = [], node.parent
                while p.item is not None:
                    path.append(p.item); p = p.parent
                if path:
                    base.append((path, node.count))
            if base:
                mine(base, new_set)
    mine([(t, 1) for t in transactions], frozenset())
    STATS["FP-Growth"] = 0                                        # builds no candidates at all
    return result

# ---- 6. ECLAT ---------------------------------------------------------------
def eclat(transactions, min_count):
    """Vertical format: item -> set of basket numbers. Support of {A,B} = how many baskets
    are in BOTH lists (set intersection). Depth-first search."""
    tids = defaultdict(set)
    for n, t in enumerate(transactions):
        for i in t:
            tids[i].add(n)
    items = sorted((i, s) for i, s in tids.items() if len(s) >= min_count)
    result, counted = {}, [0]
    def dfs(prefix, group):
        for a in range(len(group)):
            item, tid = group[a]
            result[frozenset(prefix | {item})] = len(tid)
            nxt = []
            for b in range(a + 1, len(group)):
                inter = tid & group[b][1]
                counted[0] += 1
                if len(inter) >= min_count:
                    nxt.append((group[b][0], inter))
            if nxt:
                dfs(prefix | {item}, nxt)
    dfs(frozenset(), items)
    STATS["Eclat"] = counted[0]
    return result

# ---- 7. dECLAT (diffsets) ---------------------------------------------------
def declat(transactions, min_count):
    """Same search as Eclat but stores DIFFSETS: d(XY) = d(Y) - d(X), support(XY) =
    support(X) - |d(XY)|. Diffsets stay small in dense data, so memory use is much lower."""
    tids = defaultdict(set)
    for n, t in enumerate(transactions):
        for i in t:
            tids[i].add(n)
    items = sorted((i, s) for i, s in tids.items() if len(s) >= min_count)
    result, counted = {}, [0]
    def dfs(prefix, group):                    # group = [(item, diffset, support)]
        for a in range(len(group)):
            item, d_a, s_a = group[a]
            result[frozenset(prefix | {item})] = s_a
            nxt = []
            for b in range(a + 1, len(group)):
                counted[0] += 1
                d_new = group[b][1] - d_a
                s_new = s_a - len(d_new)
                if s_new >= min_count:
                    nxt.append((group[b][0], d_new, s_new))
            if nxt:
                dfs(prefix | {item}, nxt)
    for a in range(len(items)):                # first level: build diffsets from tidsets
        item, t_a = items[a]
        result[frozenset([item])] = len(t_a)
        nxt = []
        for b in range(a + 1, len(items)):
            counted[0] += 1
            d = t_a - items[b][1]
            s = len(t_a) - len(d)
            if s >= min_count:
                nxt.append((items[b][0], d, s))
        if nxt:
            dfs(frozenset([item]), nxt)
    STATS["dEclat"] = counted[0]
    return result

# ---- 8. / 9. MAXIMAL and CLOSED itemsets (summaries of the frequent itemsets) -
def maximal_itemsets(freq):
    """FP-Max idea: keep only itemsets that have NO frequent superset (smallest summary)."""
    by_size = sorted(freq, key=len, reverse=True)
    out = {}
    for s in by_size:
        if not any(s < big for big in out):
            out[s] = freq[s]
    return out

def closed_itemsets(freq):
    """FP-Close idea: keep itemsets with no superset of the SAME support (lossless summary:
    the support of every frequent itemset can be recovered from the closed ones)."""
    return {s: c for s, c in freq.items()
            if not any(s < o and freq[o] == c for o in freq if len(o) == len(s) + 1)}

# ---- Rule generation + measures ---------------------------------------------
def make_rules(freq, n, min_conf):
    rows = []
    for itemset, count in freq.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for left in combinations(sorted(itemset), r):
                left = frozenset(left); right = itemset - left
                conf = count / freq[left]
                if conf < min_conf:
                    continue
                supp_l, supp_r, supp = freq[left] / n, freq[right] / n, count / n
                rows.append({"If (left)": " + ".join(sorted(left)), "Then (right)": " + ".join(sorted(right)),
                             "Support": supp, "Confidence": conf, "Lift": conf / supp_r,
                             "Leverage": supp - supp_l * supp_r,
                             "Conviction": (1 - supp_r) / (1 - conf) if conf < 1 else np.inf})
    return pd.DataFrame(rows).sort_values("Lift", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# STEP 6: RUN AND TIME EVERY ITEMSET ALGORITHM
# ---------------------------------------------------------------------------
runners = {"Apriori": apriori, "AIS": ais, "DHP": dhp, "Partition": partition,
           "FP-Growth": fp_growth, "Eclat": eclat, "dEclat": declat}
found, timing = {}, []
print("STEP 6: finding frequent itemsets with every algorithm")
for name, fn in runners.items():
    t0 = time.time()
    found[name] = fn(T, MIN_COUNT)
    seconds = time.time() - t0
    timing.append({"Algorithm": name, "Frequent itemsets": len(found[name]),
                   "Candidates counted": STATS.get(name), "Seconds": seconds})
    print(f"  {name:<10} {len(found[name]):>4} frequent itemsets   {seconds:6.3f} s")
print(f"  (DHP's hash table removed {STATS['DHP pairs saved by hash']} pairs before counting)\n")

# ---------------------------------------------------------------------------
# STEP 7: DO THEY AGREE?
# ---------------------------------------------------------------------------
reference = found["Apriori"]
print("STEP 7: same frequent itemsets AND same counts as Apriori?")
for name, res in found.items():
    print(f"  {name:<10} {'YES' if res == reference else 'NO  <-- differs'}")
freq = reference
by_size = pd.Series([len(s) for s in freq]).value_counts().sort_index()
print("  itemsets by size:", by_size.to_dict(), "\n")
pd.DataFrame(timing).round(4).to_csv("itemset_algorithms_timing.csv", index=False)

# ---------------------------------------------------------------------------
# STEP 8: MAKE RULES
# ---------------------------------------------------------------------------
rules = make_rules(freq, N, MIN_CONFIDENCE)
print(f"STEP 8: {len(rules)} rules with confidence >= {MIN_CONFIDENCE:.0%}. Top 12 by lift:\n")
print(rules.head(12).round(3).to_string())
rules.round(4).to_csv("association_rules.csv", index=False)
print("\n  Rules with lift below 1.2 are weak (the items are almost independent):",
      int((rules["Lift"] < 1.2).sum()), "of", len(rules), "\n")

# ---------------------------------------------------------------------------
# STEP 9: MAXIMAL / CLOSED ITEMSETS AND MULTI-LEVEL RULES
# ---------------------------------------------------------------------------
maximal, closed = maximal_itemsets(freq), closed_itemsets(freq)
print(f"STEP 9: of {len(freq)} frequent itemsets, {len(closed)} are CLOSED and {len(maximal)} are MAXIMAL")
print("  biggest maximal itemsets:", [" + ".join(sorted(s)) for s in sorted(maximal, key=len, reverse=True)[:4]])

# Multi-level: replace each item by its category (the basket holds each category once).
T_cat = [frozenset(CATEGORY[i] for i in t) for t in T]
freq_cat = fp_growth(T_cat, math.ceil(0.10 * N))                # categories are bigger groups -> 10% support
rules_cat = make_rules(freq_cat, N, 0.5)
print(f"\n  MULTI-LEVEL: rules between CATEGORIES (support 10%, top 5 by lift):")
print(rules_cat.head(5).round(3).to_string(), "\n")
rules_cat.round(4).to_csv("category_rules.csv", index=False)

# ---------------------------------------------------------------------------
# STEP 10: SEQUENTIAL PATTERNS  (item A in one visit, item B in a LATER visit)
# ---------------------------------------------------------------------------
sequences = [[frozenset(v.split(", ")) for v in g.sort_values("Visit_No")["Items"]]
             for _, g in seq_df.groupby("Customer_ID")]
MIN_SEQ = math.ceil(0.12 * len(sequences))                      # in at least 12% of customers
MAX_LEN = 3

def contains(sequence, pattern):
    """Is pattern (item1, item2, ...) found in order, each item in a LATER visit than the previous?"""
    v = 0
    for item in pattern:
        while v < len(sequence) and item not in sequence[v]:
            v += 1
        if v == len(sequence):
            return False
        v += 1
    return True

def gsp(sequences, min_count, max_len):
    """GSP: level by level. Join patterns whose tail matches another's head, then count."""
    counts = defaultdict(int)
    for s in sequences:
        for i in set().union(*s):
            counts[(i,)] += 1
    level = {p: c for p, c in counts.items() if c >= min_count}
    result, k = dict(level), 2
    while level and k <= max_len:
        prev = set(level)
        cands = {a + (b[-1],) for a in prev for b in prev if a[1:] == b[:-1]}
        cands = {c for c in cands if all(c[:i] + c[i + 1:] in prev for i in range(len(c)))}   # prune
        counts = {c: sum(contains(s, c) for s in sequences) for c in cands}
        level = {p: c for p, c in counts.items() if c >= min_count}
        result.update(level); k += 1
    return result

def prefixspan(sequences, min_count, max_len):
    """PrefixSpan: take a frequent prefix, look only at what comes AFTER it ("projected
    database"), find frequent next items there, and grow the pattern. No candidates."""
    result = {}
    def grow(prefix, projected):                # projected = [(sequence, first visit still available)]
        counts, first_pos = defaultdict(int), []
        for s, start in projected:
            seen = {}
            for v in range(start, len(s)):
                for item in s[v]:
                    seen.setdefault(item, v)    # earliest visit containing the item
            first_pos.append((s, seen))
            for item in seen:
                counts[item] += 1
        for item, c in counts.items():
            if c >= min_count:
                pattern = prefix + (item,)
                result[pattern] = c
                if len(pattern) < max_len:
                    grow(pattern, [(s, seen[item] + 1) for s, seen in first_pos if item in seen])
    grow((), [(s, 0) for s in sequences])
    return result

t0 = time.time(); seq_gsp = gsp(sequences, MIN_SEQ, MAX_LEN); t_gsp = time.time() - t0
t0 = time.time(); seq_ps = prefixspan(sequences, MIN_SEQ, MAX_LEN); t_ps = time.time() - t0
print(f"STEP 10: sequential patterns in {len(sequences)} customers (min {MIN_SEQ} customers, length up to {MAX_LEN})")
print(f"  GSP {len(seq_gsp)} patterns in {t_gsp:.3f}s | PrefixSpan {len(seq_ps)} patterns in {t_ps:.3f}s | "
      f"same result: {'YES' if seq_gsp == seq_ps else 'NO'}")
seq_table = pd.DataFrame([{"Pattern (in time order)": " -> ".join(p), "Customers": c,
                           "Support": c / len(sequences)} for p, c in seq_ps.items() if len(p) >= 2])
seq_table = seq_table.sort_values("Customers", ascending=False).reset_index(drop=True)
print(seq_table.head(8).round(3).to_string(), "\n")
seq_table.round(4).to_csv("sequential_patterns.csv", index=False)

# ---------------------------------------------------------------------------
# STEP 11: CHARTS
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(15, 10))
tm = pd.DataFrame(timing).sort_values("Seconds")
ax[0, 0].barh(tm["Algorithm"], tm["Seconds"], color="#1F77B4")
ax[0, 0].set_xlabel("seconds (same result for all)"); ax[0, 0].set_title("Speed of each itemset algorithm")

top = rules.head(10).iloc[::-1]
ax[0, 1].barh([f"{a} -> {b}" for a, b in zip(top["If (left)"], top["Then (right)"])], top["Lift"], color="#2CA02C")
ax[0, 1].axvline(1, color="grey", ls="--"); ax[0, 1].set_xlabel("lift"); ax[0, 1].set_title("Top 10 rules by lift")
ax[0, 1].tick_params(axis="y", labelsize=8)

sc = ax[1, 0].scatter(rules["Support"], rules["Confidence"], c=rules["Lift"], cmap="viridis", s=25)
plt.colorbar(sc, ax=ax[1, 0], label="lift")
ax[1, 0].set_xlabel("support"); ax[1, 0].set_ylabel("confidence"); ax[1, 0].set_title("All rules")

top_items = sorted(((next(iter(s)), c) for s, c in freq.items() if len(s) == 1), key=lambda x: -x[1])[:12]
names = [i for i, _ in top_items]
lift = np.ones((12, 12))
for a, b in combinations(range(12), 2):
    pair = frozenset([names[a], names[b]])
    if pair in freq:
        lift[a, b] = lift[b, a] = (freq[pair] / N) / ((freq[frozenset([names[a]])] / N) * (freq[frozenset([names[b]])] / N))
im = ax[1, 1].imshow(lift, cmap="RdYlGn", vmin=0.5, vmax=2.0)
ax[1, 1].set_xticks(range(12)); ax[1, 1].set_xticklabels(names, rotation=60, ha="right", fontsize=8)
ax[1, 1].set_yticks(range(12)); ax[1, 1].set_yticklabels(names, fontsize=8)
plt.colorbar(im, ax=ax[1, 1], label="lift (green = bought together)")
ax[1, 1].set_title("Lift between the 12 most popular items")
plt.tight_layout()
plt.savefig("association_plot.png", dpi=90)
print("STEP 11: chart saved to association_plot.png")
print("\nSaved: association_rules.csv, category_rules.csv, sequential_patterns.csv, "
      "itemset_algorithms_timing.csv, association_plot.png")
