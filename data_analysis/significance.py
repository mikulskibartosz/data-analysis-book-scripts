"""The code of the chapter "Is the difference real?" (#significance), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/significance.py

It prints every number and table of the chapter and writes its charts to
images/books/data-analysis. Where the book shows a bare expression and its result, the
way a notebook would, the expression is here as the second argument of `show()`.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import shop_data
from chart_style import HIGHLIGHT, MUTED, SERIES, save_for_book

IMAGES_DIR = "images/books/data-analysis"


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


# --- "We can all see it" ----------------------------------------------------------------------

requests = shop_data.load_requests()
show("By host", requests.groupby("host")["latency_ms"].agg(requests="size", mean="mean", median="median").round(1))

suspect = requests.loc[requests["host"] == "checkout-3", "latency_ms"].to_numpy()
others = requests.loc[requests["host"].isin(["checkout-1", "checkout-2"]), "latency_ms"].to_numpy()
gap_with_real_labels = suspect.mean() - others.mean()
show("len(suspect), len(others)", (len(suspect), len(others)))
show("suspect.mean(), others.mean(), gap", (round(suspect.mean(), 1), round(others.mean(), 1), round(gap_with_real_labels, 1)))
show("The gap as a share of the others' mean", f"{gap_with_real_labels / others.mean():.1%}")

# --- Shuffle the labels ---------------------------------------------------------------------

rng = np.random.default_rng(6)
pool = np.concatenate([suspect, others])

gaps_with_shuffled_labels = []
for _ in range(10_000):
    shuffled = rng.permutation(pool)
    fake_suspect, fake_others = shuffled[:len(suspect)], shuffled[len(suspect):]
    gaps_with_shuffled_labels.append(fake_suspect.mean() - fake_others.mean())
gaps_with_shuffled_labels = np.array(gaps_with_shuffled_labels)

show("Shuffled gaps: 2.5th and 97.5th percentile", np.percentile(gaps_with_shuffled_labels, [2.5, 97.5]).round(1))
as_large = (np.abs(gaps_with_shuffled_labels) >= abs(gap_with_real_labels)).sum()
show("Shuffles with a gap at least as large as the one with the real labels, in either direction", (as_large, f"{as_large / len(gaps_with_shuffled_labels):.3f}"))
show("Shuffles with a gap at least as large, in the real direction only", f"{(gaps_with_shuffled_labels >= gap_with_real_labels).mean():.3f}")

fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.hist(gaps_with_shuffled_labels, bins=60)
ax.axvline(gap_with_real_labels, color=HIGHLIGHT, linewidth=1.5)
ax.annotate("the gap with\nthe real labels", xy=(gap_with_real_labels, ax.get_ylim()[1]), xytext=(5, -4), textcoords="offset points",
            color=HIGHLIGHT, va="top")
ax.set_title("The gap between the hosts after shuffling the labels")
ax.set_xlabel("Mean of the fake checkout-3 minus mean of the others (ms)")
ax.set_yticks([])
ax.grid(False)
save_for_book(fig, "significance-shuffled-gaps", images_dir=IMAGES_DIR)
plt.close(fig)


def shuffled_gaps(a, b, statistic, rng, rounds=1000):
    """The gap between the two groups after each of `rounds` shuffles of the labels.

    `statistic` takes a matrix with one shuffle per row and returns one number per row."""
    pool = np.concatenate([a, b])
    shuffled = rng.permuted(np.tile(pool, (rounds, 1)), axis=1)
    return statistic(shuffled[:, :len(a)]) - statistic(shuffled[:, len(a):])


def permutation_p(a, b, statistic, rng, rounds=1000):
    """The share of label shuffles whose gap is at least as large as the gap with the real labels.

    `statistic` takes a matrix with one shuffle per row and returns one number per row.
    The real labeling counts as one of the shuffles, so the result is never 0."""
    gap_with_real_labels = statistic(a[None, :])[0] - statistic(b[None, :])[0]
    gaps = shuffled_gaps(a, b, statistic, rng, rounds)
    return ((np.abs(gaps) >= abs(gap_with_real_labels)).sum() + 1) / (rounds + 1)


def mean_of_rows(matrix):
    return matrix.mean(axis=1)


def median_of_rows(matrix):
    return np.median(matrix, axis=1)


# --- The two kinds of error -----------------------------------------------------------------

first = requests.loc[requests["host"] == "checkout-1", "latency_ms"].to_numpy()
second = requests.loc[requests["host"] == "checkout-2", "latency_ms"].to_numpy()
show("checkout-1 against checkout-2: gap of the means and p", (round(first.mean() - second.mean(), 1),
                                                                permutation_p(first, second, mean_of_rows, rng)))

is_miss = ~requests["cache_hit"].to_numpy()
host = requests["host"].to_numpy()
other_misses = requests.loc[is_miss & np.isin(host, ["checkout-1", "checkout-2"]), "latency_ms"].to_numpy()
show("Cache misses of checkout-1 and checkout-2", len(other_misses))

# False alarms: two groups that are the same by construction
EXPERIMENTS = 400
p_values = []
for _ in range(EXPERIMENTS):
    shuffled = rng.permutation(other_misses)
    a, b = shuffled[:1000], shuffled[1000:2000]
    p_values.append(permutation_p(a, b, median_of_rows, rng, rounds=400))
p_values = np.array(p_values)
show("Experiments with no difference: p below 0.05, below 0.01", ((p_values < 0.05).sum(), (p_values < 0.01).sum()))
show("The smallest p among them", p_values.min())
show("p-values in ten equal bins", np.histogram(p_values, bins=10, range=(0, 1))[0])

# Misses: one group is really slower, by a factor we choose
rows = []
for slowdown in [1.04, 1.10]:
    for n in [100, 250, 500, 1000, 2000]:
        found = 0
        for _ in range(EXPERIMENTS):
            shuffled = rng.permutation(other_misses)
            a, b = shuffled[:n] * slowdown, shuffled[n:2 * n]
            if permutation_p(a, b, median_of_rows, rng, rounds=400) < 0.05:
                found += 1
        rows.append({"slowdown": f"{slowdown - 1:.0%}", "misses per group": n, "found": found / EXPERIMENTS})
power = pd.DataFrame(rows).pivot(index="misses per group", columns="slowdown", values="found")[["4%", "10%"]]
show(f"Share of {EXPERIMENTS} experiments in which the test found the slowdown", power)

fig, ax = plt.subplots(figsize=(7.6, 3.8))
for column, color in zip(power.columns, [SERIES[0], SERIES[1]]):
    ax.plot(power.index, power[column], marker="o", color=color)
    ax.annotate(f"{column} slower", xy=(power.index[-1], power[column].iloc[-1]), xytext=(-8, -16),
                textcoords="offset points", color=color, ha="right")
ax.axhline(0.05, color=MUTED, linewidth=1, linestyle=":")
ax.set_xscale("log")
ax.set_xticks(list(power.index))
ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.set_ylim(0, 1.05)
ax.set_title("How often the test finds a real slowdown")
ax.set_xlabel("Cache misses per group")
save_for_book(fig, "significance-found-by-sample-size", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Where a host can differ -----------------------------------------------------------------

by_host_misses = requests[is_miss].groupby("host")["latency_ms"].agg(misses="size", mean="mean", median="median").round(1)
show("Cache misses by host", by_host_misses)
suspect_misses = requests.loc[is_miss & (host == "checkout-3"), "latency_ms"].to_numpy()
median_gap_with_real_labels = np.median(suspect_misses) - np.median(other_misses)
show("Medians of the misses: checkout-3, the others, gap", (np.median(suspect_misses), np.median(other_misses), round(median_gap_with_real_labels, 1)))
show("The gap as a share", f"{median_gap_with_real_labels / np.median(other_misses):.1%}")
median_gaps_with_shuffled_labels = shuffled_gaps(suspect_misses, other_misses, median_of_rows, rng, rounds=10_000)
as_large = (np.abs(median_gaps_with_shuffled_labels) >= abs(median_gap_with_real_labels)).sum()
show("Shuffles of the misses with a gap of the medians at least as large", as_large)
show("p for the medians of the misses, 10,000 shuffles", (as_large + 1) / 10_001)
show("Shuffled gaps of the medians: 2.5th and 97.5th percentile, smallest, largest",
     (np.percentile(median_gaps_with_shuffled_labels, [2.5, 97.5]).round(1),
      round(median_gaps_with_shuffled_labels.min(), 1), round(median_gaps_with_shuffled_labels.max(), 1)))

fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.hist(median_gaps_with_shuffled_labels, bins=60)
ax.axvline(median_gap_with_real_labels, color=HIGHLIGHT, linewidth=1.5)
ax.annotate("the gap with\nthe real labels", xy=(median_gap_with_real_labels, ax.get_ylim()[1]), xytext=(-5, -4),
            textcoords="offset points", color=HIGHLIGHT, va="top", ha="right")
ax.set_title("Cache misses: the gap between the medians after shuffling the labels")
ax.set_xlabel("Median of the fake checkout-3 minus median of the others (ms)")
ax.set_yticks([])
ax.grid(False)
save_for_book(fig, "significance-shuffled-median-gaps", images_dir=IMAGES_DIR)
plt.close(fig)
show("p for the means of the misses, 10,000 shuffles", permutation_p(suspect_misses, other_misses, mean_of_rows, rng, rounds=10_000))
show("Means of the misses: checkout-3, the others", (round(suspect_misses.mean(), 1), round(other_misses.mean(), 1)))
first_misses = requests.loc[is_miss & (host == "checkout-1"), "latency_ms"].to_numpy()
second_misses = requests.loc[is_miss & (host == "checkout-2"), "latency_ms"].to_numpy()
show("Medians of the misses, checkout-1 and checkout-2", (np.median(first_misses), np.median(second_misses)))
show("p for the medians of the misses, checkout-1 against checkout-2",
     permutation_p(first_misses, second_misses, median_of_rows, rng, rounds=10_000))

# --- The size of the difference ----------------------------------------------------------------


def bootstrap_gap(a, b, statistic, rng, rounds=5000):
    """A 95% interval for statistic(a) - statistic(b): resample each group on its own."""
    gaps = (statistic(rng.choice(a, size=(rounds, len(a)))) - statistic(rng.choice(b, size=(rounds, len(b)))))
    return np.percentile(gaps, [2.5, 97.5])


sizes = {}
for name, a, b, statistic in [("mean, all requests", suspect, others, mean_of_rows),
                              ("mean, cache misses", suspect_misses, other_misses, mean_of_rows),
                              ("median, cache misses", suspect_misses, other_misses, median_of_rows)]:
    base = statistic(b[None, :])[0]
    real = statistic(a[None, :])[0] - base
    low, high = bootstrap_gap(a, b, statistic, rng)
    sizes[name] = {"gap (ms)": real, "from": low, "to": high, "gap (%)": 100 * real / base,
                   "from (%)": 100 * low / base, "to (%)": 100 * high / base}
sizes = pd.DataFrame(sizes).T
show("The gap between checkout-3 and the others, with 95% intervals", sizes.round(1))

fig, ax = plt.subplots(figsize=(7.6, 3.2))
for i, (name, row) in enumerate(sizes.iloc[::-1].iterrows()):
    ax.plot([row["from (%)"], row["to (%)"]], [i, i], color=SERIES[0], linewidth=3)
    ax.plot([row["gap (%)"]], [i], "o", color=SERIES[0])
ax.set_yticks(range(len(sizes)), list(sizes.index[::-1]))
ax.axvline(0, color=MUTED, linewidth=1)
ax.axvline(10, color=HIGHLIGHT, linewidth=1.5)
ax.annotate("worth a ticket", xy=(10, len(sizes) - 0.6), xytext=(5, 0), textcoords="offset points", color=HIGHLIGHT)
ax.set_ylim(-0.6, len(sizes) - 0.3)
ax.xaxis.set_major_formatter(lambda value, _: "0%" if value == 0 else f"{value:+.0f}%")
ax.grid(axis="y", visible=False)
ax.set_title("How much slower is checkout-3?")
save_for_book(fig, "significance-size-with-interval", images_dir=IMAGES_DIR)
plt.close(fig)

# --- With enough rows, everything is significant ----------------------------------------------

BIG = 300_000
a = rng.choice(other_misses, size=BIG) * 1.01
b = rng.choice(other_misses, size=BIG)
big_gaps = shuffled_gaps(a, b, median_of_rows, rng, rounds=200)
show("A 1% slowdown with 300,000 misses per group: gap of the medians and p",
     (round(np.median(a) - np.median(b), 1), ((np.abs(big_gaps) >= abs(np.median(a) - np.median(b))).sum() + 1) / 201))
show("Shuffled gaps with 300,000 per group: 2.5th and 97.5th percentile", np.percentile(big_gaps, [2.5, 97.5]).round(1))
show("The largest shuffled gap with 300,000 per group, in either direction", round(np.abs(big_gaps).max(), 1))
show("The largest shuffled gap with the week's misses, in either direction", round(np.abs(median_gaps_with_shuffled_labels).max(), 1))
small = [permutation_p(rng.choice(suspect_misses, 150, replace=False), rng.choice(other_misses, 150, replace=False),
                       median_of_rows, rng, rounds=400) for _ in range(200)]
show("checkout-3 against the others with 150 misses each, 200 times: share with p below 0.05", np.mean(np.array(small) < 0.05))

# --- The shortcuts ------------------------------------------------------------------------------

show("Welch's t-test, means of all requests", stats.ttest_ind(suspect, others, equal_var=False))
show("Welch's t-test, means of the misses", stats.ttest_ind(suspect_misses, other_misses, equal_var=False))
show("Mann-Whitney, misses", stats.mannwhitneyu(suspect_misses, other_misses))
u = stats.mannwhitneyu(suspect_misses, other_misses).statistic
show("Chance that a random miss of checkout-3 is slower than a random miss of the others",
     f"{u / (len(suspect_misses) * len(other_misses)):.1%}")
result = stats.permutation_test((suspect_misses, other_misses), lambda x, y, axis: np.median(x, axis=axis) - np.median(y, axis=axis),
                                n_resamples=10_000, vectorized=True, rng=rng)
show("scipy.stats.permutation_test, medians of the misses", (round(result.statistic, 1), result.pvalue))

errors = requests["status"].to_numpy() >= 500
table = np.array([[errors[host == "checkout-3"].sum(), (~errors[host == "checkout-3"]).sum()],
                  [errors[np.isin(host, ["checkout-1", "checkout-2"])].sum(),
                   (~errors[np.isin(host, ["checkout-1", "checkout-2"])]).sum()]])
show("Server errors and other requests: checkout-3, the others", table)
show("Error shares", (f"{table[0, 0] / table[0].sum():.2%}", f"{table[1, 0] / table[1].sum():.2%}"))
show("Chi-square test", stats.chi2_contingency(table, correction=False))
is_error = errors.astype(float)
suspect_errors = is_error[host == "checkout-3"]
other_errors = is_error[np.isin(host, ["checkout-1", "checkout-2"])]
show("The same by shuffling", permutation_p(suspect_errors, other_errors, mean_of_rows, rng, rounds=5000))
