"""The code of the chapter "How many errors were there?" (#sampling), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/sampling.py

It prints every number and table of the chapter and writes its chart to
images/books/data-analysis. Where the book shows a bare expression and its result, the
way a notebook would, the expression is here as the second argument of `show()`.
"""
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import shop_data
from chart_style import HIGHLIGHT, MUTED, SERIES, save_for_book

IMAGES_DIR = "images/books/data-analysis"
RATE = 0.01


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


# --- The data

sample = shop_data.load_log_sample()
show("The sample: rows and first rows", (len(sample), sample.head(3)))
show("Errors in the sample", sample.loc[sample["status"] == 500, "error"].value_counts())
seen = (sample["error"] == "coupon_crash").sum()
show("Coupon errors in the sample, and scaled up", (seen, seen / RATE))
show("The three rows", sample[sample["error"] == "coupon_crash"])


# --- Which true counts fit three rows?

rng = np.random.default_rng(81)
rows = []
for true_count in range(10, 1500, 5):
    kept = np.zeros(20_000, dtype=int)
    for i in range(20_000):                        # 20,000 pipelines sample the same evening
        kept[i] = (rng.random(true_count) < RATE).sum()
    rows.append({"true count": true_count, "three or more": (kept >= seen).mean(),
                 "three or fewer": (kept <= seen).mean()})
fits = pd.DataFrame(rows)
plausible = fits[(fits["three or more"] >= 0.025) & (fits["three or fewer"] >= 0.025)]
show("True counts that fit three rows, lowest and highest", (plausible["true count"].min(), plausible["true count"].max()))
show("The same loop at a few true counts", fits[fits["true count"].isin([60, 65, 100, 300, 600, 875, 880, 900])].round(4))

low, high = stats.chi2.ppf(0.025, 2 * seen) / 2, stats.chi2.ppf(0.975, 2 * seen + 2) / 2
show("The exact Poisson interval for a count of three, and scaled up", ((low, high), (low / RATE, high / RATE)))
interval = stats.poisson.interval(0.95, seen)
show("stats.poisson.interval(0.95, 3), which is something else", interval)
show("Intervals for other counts, scaled up",
     pd.DataFrame([{"rows in the sample": k, "estimate": k / RATE,
                    "from": stats.chi2.ppf(0.025, 2 * k) / 2 / RATE if k else 0.0,
                    "to": stats.chi2.ppf(0.975, 2 * k + 2) / 2 / RATE,
                    } for k in [0, 1, 3, 10, 30, 100, 1000]]).round(0))

full = shop_data.load_full_log()
show("The full log: rows, users", (len(full), full["user_id"].nunique()))
show("Errors in the full log", full.loc[full["status"] == 500, "error"].value_counts())


# --- What the sample never saw

gift = (full["error"] == "gift_card_crash").sum()
show("Gift-card errors in the full log and in the sample", (gift, (sample["error"] == "gift_card_crash").sum()))
misses = 0
for _ in range(20_000):
    if (rng.random(gift) < RATE).sum() == 0:
        misses += 1
show("Share of 20,000 samples without a single gift-card row, and the formula", (misses / 20_000, (1 - RATE) ** gift))
show("Upper end for zero rows: 3 / rate, and the exact one", (3 / RATE, -np.log(0.05) / RATE, stats.chi2.ppf(0.975, 2) / 2 / RATE))
show("Occurrences needed to be seen with 95%", np.log(0.05) / np.log(1 - RATE))


# --- Percentiles from a sample

levels = [50, 99, 99.9, 100]
ok = full["status"] == 200
latency = full.loc[ok, "latency_ms"].to_numpy()
table = pd.DataFrame({"full log": np.percentile(latency, levels),
                      "the sample": np.percentile(sample.loc[sample["status"] == 200, "latency_ms"], levels)},
                     index=["p50", "p99", "p99.9", "max"])
estimates = np.empty((500, len(levels)))
for i in range(500):
    estimates[i] = np.percentile(latency[rng.random(len(latency)) < RATE], levels)
table["500 samples, 2.5%"] = np.percentile(estimates, 2.5, axis=0)
table["500 samples, 97.5%"] = np.percentile(estimates, 97.5, axis=0)
show("Latency percentiles of the successful requests", table.round(0))
show("Rows of the sample above its p99 and above its p99.9",
     ((sample["status"] == 200).sum() * 0.01, (sample["status"] == 200).sum() * 0.001))


# --- A sample that is biased on purpose

traces = shop_data.load_tail_sample()
show("The tail sample: rows, failed, slow, the rest", (len(traces), (traces["status"] == 500).sum(),
     ((traces["status"] == 200) & (traces["latency_ms"] > shop_data.SLOW_MS)).sum(),
     ((traces["status"] == 200) & (traces["latency_ms"] <= shop_data.SLOW_MS)).sum()))
show("Errors in the tail sample", traces.loc[traces["status"] == 500, "error"].value_counts())
coupon = traces[traces["error"] == "coupon_crash"]
show("Coupon errors in the tail sample: rows, customers, first, last",
     (len(coupon), coupon["user_id"].nunique(), coupon["time"].min(), coupon["time"].max()))
good = traces[traces["status"] == 200].sort_values("latency_ms").reset_index(drop=True)
show("Naive percentiles of the tail sample", np.percentile(good["latency_ms"], levels).round(0))
show("Share of slow requests, naive", (good["latency_ms"] > shop_data.SLOW_MS).mean())

good["weight"] = np.where(good["latency_ms"] > shop_data.SLOW_MS, 1, 1 / RATE)   # Each row stands for this many requests


def weighted_percentile(frame, level):
    """The latency under which `level` percent of the weight lies. `frame` is sorted by latency."""
    target, below = frame["weight"].sum() * level / 100, 0.0
    for latency_ms, weight in zip(frame["latency_ms"], frame["weight"]):
        below += weight
        if below >= target:
            return latency_ms


show("Sum of the weights, and the successful requests of the full log", (good["weight"].sum(), ok.sum()))
show("Weighted percentiles of the tail sample", [weighted_percentile(good, level) for level in levels])
show("Share of slow requests: weighted, and in the full log",
     (good.loc[good["latency_ms"] > shop_data.SLOW_MS, "weight"].sum() / good["weight"].sum(), (latency > shop_data.SLOW_MS).mean()))
show("Rows: full log, 1% sample, tail sample", (len(full), len(sample), len(traces), len(traces) / len(full)))


# --- Whole users

crashes = full[full["error"] == "coupon_crash"]
show("Coupon errors in the full log: rows, users, rows per user", (len(crashes), crashes["user_id"].nunique(),
     len(crashes) / crashes["user_id"].nunique()))
show("Users behind the three rows of the 1% sample", sample.loc[sample["error"] == "coupon_crash", "user_id"].nunique())
per_user = full.groupby("user_id").size()
show("Requests per user in the full log, median and mean", (per_user.median(), per_user.mean()))
show("Chance that a user with 3 failed requests is whole in a 1% sample of requests", RATE ** 3)


def keeps(user_id):
    return zlib.crc32(str(user_id).encode()) % 100 == 0


by_user = full[full["user_id"].map(keeps)]
show("The sample by user: rows, users, share of all users", (len(by_user), by_user["user_id"].nunique(),
     by_user["user_id"].nunique() / full["user_id"].nunique()))
hit = by_user[by_user["error"] == "coupon_crash"]
show("Its users with a coupon error, and their rows", (hit["user_id"].nunique(), len(hit)))
users_seen = hit["user_id"].nunique()
show("Users scaled up, with the Poisson interval",
     (users_seen / RATE, stats.chi2.ppf(0.025, 2 * users_seen) / 2 / RATE, stats.chi2.ppf(0.975, 2 * users_seen + 2) / 2 / RATE))
story = by_user[by_user["user_id"] == hit["user_id"].iloc[0]]
story = story[(story["time"] >= hit["time"].min() - pd.Timedelta(minutes=5)) & (story["time"] <= hit["time"].max() + pd.Timedelta(minutes=5))]
show("One user's ten minutes", story)


# --- The chart

fig, ax = plt.subplots(figsize=(8, 4.2))
bins = np.arange(-0.5, 20.5, 1)
for true_count, color in [(65, MUTED), (313, SERIES[0]), (875, SERIES[1])]:
    kept = rng.binomial(true_count, RATE, 20_000)
    ax.hist(kept, bins=bins, weights=np.full(len(kept), 1 / len(kept)), histtype="step", linewidth=2, color=color,
            label=f"{true_count} errors in the full log")
ax.axvline(seen, color=HIGHLIGHT, linestyle="--", linewidth=1.5)
ax.annotate("the sample had 3", (seen, 0.5), xytext=(6, 0), textcoords="offset points", color=HIGHLIGHT)
ax.set_xlabel("Rows of the error in a 1% sample")
ax.set_ylabel("Share of 20,000 samples")
ax.set_xticks(range(0, 20, 2))
ax.legend(frameon=False)
save_for_book(fig, "sampling-three-rows", IMAGES_DIR)
