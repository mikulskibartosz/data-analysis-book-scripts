"""The code of the chapter "Which segment won?" (#segments), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/segments.py

It prints every number and table of the chapter. Where the book shows a bare expression and
its result, the way a notebook would, the expression is here as the second argument of `show()`.
"""

import numpy as np
import pandas as pd
from scipy import stats

import shop_data


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


def lift_and_p(ordered, in_b):
    """The relative lift of group B and the p-value of the chi-square test, customers as rows."""
    a, b = ordered[~in_b], ordered[in_b]
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    return b.mean() / a.mean() - 1, stats.chi2_contingency(table, correction=False).pvalue


test = shop_data.load_experiment()
customers = test.groupby("user").agg(variant=("variant", "first"), ordered=("converted", "max"))
customers = customers.join(shop_data.load_checkout_customers().set_index("user"))
ordered = customers["ordered"].to_numpy()
in_b = (customers["variant"] == "B").to_numpy()
show("customers.head()", customers.head())

# --- Twenty segments ----------------------------------------------------------------------------

segments = [(column, value) for column in ["country", "device", "channel", "account"]
            for value in sorted(customers[column].unique())]
show("Number of segments", len(segments))
members = {segment: (customers[segment[0]] == segment[1]).to_numpy() for segment in segments}


def segment_p_values(in_b):
    return np.array([lift_and_p(ordered[members[s]], in_b[members[s]])[1] for s in segments])


rows = []
for segment in segments:
    inside = members[segment]
    lift, p = lift_and_p(ordered[inside], in_b[inside])
    rows.append({"segment": f"{segment[0]}: {segment[1]}", "customers": inside.sum(), "lift": lift, "p": p})
table = pd.DataFrame(rows).set_index("segment").sort_values("p")
show("The test by segment", table.round(4))
show("Segments with p < 0.05", int((table["p"] < 0.05).sum()))
show("All customers again: lift and p", lift_and_p(ordered, in_b))

p_sorted = table["p"].to_numpy()
count = len(p_sorted)
show("Bonferroni threshold and winners", (0.05 / count, int((p_sorted < 0.05 / count).sum())))
holm_winners = 0
for rank, p in enumerate(p_sorted):                     # The smallest first
    if p < 0.05 / (count - rank):
        holm_winners += 1
    else:
        break
show("Holm winners", holm_winners)
adjusted = stats.false_discovery_control(p_sorted, method="bh")
show("Benjamini-Hochberg: adjusted p-values of the five smallest, winners", (adjusted[:5].round(3), int((adjusted < 0.05).sum())))
bh_winners = 0
for rank in range(count, 0, -1):                        # The largest p that passes its own line
    if p_sorted[rank - 1] <= 0.05 * rank / count:
        bh_winners = rank
        break
show("Benjamini-Hochberg by hand, winners", bh_winners)

# Shuffled labels: no segment differs from any other
rng = np.random.default_rng(34)
SHUFFLES = 2000
any_plain = any_bonferroni = any_bh = 0
winners_per_shuffle = np.empty(SHUFFLES)
for i in range(SHUFFLES):
    fake_b = rng.permutation(in_b)
    p_values = segment_p_values(fake_b)
    winners_per_shuffle[i] = (p_values < 0.05).sum()
    any_plain += (p_values < 0.05).any()
    any_bonferroni += (p_values < 0.05 / count).any()
    any_bh += (stats.false_discovery_control(p_values, method="bh") < 0.05).any()
show("Shuffled labels: at least one segment 'wins' or 'loses' (plain, Bonferroni, Benjamini-Hochberg)",
     (any_plain / SHUFFLES, any_bonferroni / SHUFFLES, any_bh / SHUFFLES))
show("If the 20 tests were independent", 1 - 0.95 ** 20)
show("Shuffled labels: average number of segments below 0.05, share with as many as the real test or more",
     (winners_per_shuffle.mean(), (winners_per_shuffle >= (table["p"] < 0.05).sum()).mean()))


# --- Is the Netherlands different from the rest? ---------------------------------------------

dutch = members[("country", "NL")]
lift_inside, _ = lift_and_p(ordered[dutch], in_b[dutch])
lift_outside, p_outside = lift_and_p(ordered[~dutch], in_b[~dutch])
show("Lift in the Netherlands, lift everywhere else (with its p), the gap in points of lift",
     (round(lift_inside, 3), round(lift_outside, 3), round(p_outside, 3), round(100 * (lift_inside - lift_outside), 1)))

rng = np.random.default_rng(36)
gaps = np.empty(10_000)
for i in range(10_000):
    rows = rng.integers(0, len(ordered), len(ordered))          # Resample the customers
    o, b, d = ordered[rows], in_b[rows], dutch[rows]
    inside = o[d & b].mean() / o[d & ~b].mean() - 1
    outside = o[~d & b].mean() / o[~d & ~b].mean() - 1
    gaps[i] = 100 * (inside - outside)
show("95% interval of the gap, share of resamples with a gap of 0 or less",
     (np.percentile(gaps, [2.5, 97.5]).round(1), (gaps <= 0).mean()))

# The same gap for every segment under shuffled labels: how often is the largest one this large?
def largest_gap(in_b):
    best = 0.0
    for s in segments:
        m = members[s]
        inside = ordered[m & in_b].mean() / ordered[m & ~in_b].mean() - 1
        outside = ordered[~m & in_b].mean() / ordered[~m & ~in_b].mean() - 1
        best = max(best, abs(inside - outside))
    return 100 * best


rng = np.random.default_rng(37)
largest = np.array([largest_gap(rng.permutation(in_b)) for _ in range(2000)])
show("Shuffled labels: share of tables whose largest gap is at least the Dutch one",
     (largest >= abs(100 * (lift_inside - lift_outside))).mean())
show("The largest gap of the real table", round(largest_gap(in_b), 1))
