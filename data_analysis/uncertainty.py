"""The code of the chapter "How sure are you?" (#uncertainty), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/uncertainty.py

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


# --- Two samples of one week ----------------------------------------------------------------

requests = shop_data.load_requests()
week = requests["latency_ms"].to_numpy()
N = len(week) // 20  # The notebook loads 1 request in 20

show("len(week), N", (len(week), N))


def summary(values):
    return {"mean": np.mean(values), "median": np.median(values),
            "p95": np.percentile(values, 95), "p99": np.percentile(values, 99)}


rng = np.random.default_rng(5)
first = rng.choice(week, size=N)
second = rng.choice(week, size=N)
two = pd.DataFrame({"first sample": summary(first), "second sample": summary(second), "the whole week": summary(week)})
two["second / first"] = two["second sample"] / two["first sample"]
show("Two samples and the week", two.round(2))

# --- The same statistic on 1,000 samples -----------------------------------------------------

rows = []
for _ in range(1000):
    sample = rng.choice(week, size=N)
    rows.append(summary(sample))
samples = pd.DataFrame(rows)

spread = pd.DataFrame({"the whole week": summary(week), "lowest 2.5%": samples.quantile(0.025),
                       "highest 2.5%": samples.quantile(0.975)})
spread["width / week"] = (spread["highest 2.5%"] - spread["lowest 2.5%"]) / spread["the whole week"]
show("Where 95% of the 1,000 samples fell", spread.round(2))
show("Pairs of samples whose p95 differ by more than 5%",
     f"{(np.abs(samples['p95'].to_numpy()[:500] / samples['p95'].to_numpy()[500:] - 1) > 0.05).mean():.1%}")
show("Pairs of samples whose mean differ by more than 10%",
     f"{(np.abs(samples['mean'].to_numpy()[:500] / samples['mean'].to_numpy()[500:] - 1) > 0.10).mean():.1%}")

fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.2))
for ax, name in zip(axes, ["mean", "median", "p99"]):
    ax.hist(samples[name], bins=30)
    ax.axvline(summary(week)[name], color=HIGHLIGHT, linewidth=1.5)
    ax.set_title(f"{name} (ms)", fontsize=12)
    ax.set_yticks([])
    ax.grid(False)
fig.tight_layout()
save_for_book(fig, "uncertainty-sampling-distributions", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Standard deviation and standard error -----------------------------------------------------

show("Standard deviation of the week's latencies", round(week.std(), 1))
show("Standard deviation of the 1,000 sample means", round(samples["mean"].std(), 1))
show("week.std() / np.sqrt(N)", round(week.std() / np.sqrt(N), 1))

rows = []
for n in [100, 400, 1600, 6400]:
    means = []
    for _ in range(1000):
        means.append(rng.choice(week, size=n).mean())
    rows.append({"n": n, "sd of 1,000 sample means": np.std(means), "sd / sqrt(n)": week.std() / np.sqrt(n)})
show("The standard error by sample size", pd.DataFrame(rows).set_index("n").round(1))

# --- Why n - 1 --------------------------------------------------------------------------------

hits = requests.loc[requests["cache_hit"], "latency_ms"].to_numpy()
true_variance = hits.var()
by_n, by_n_minus_1 = [], []
for _ in range(20_000):
    sample = rng.choice(hits, size=5)
    squares = ((sample - sample.mean()) ** 2).sum()
    by_n.append(squares / 5)
    by_n_minus_1.append(squares / 4)
show("Variance of all cache hits", round(true_variance, 1))
show("Mean of 20,000 sample variances, divided by n and by n - 1", (round(np.mean(by_n), 1), round(np.mean(by_n_minus_1), 1)))
show("The first as a share of the truth", f"{np.mean(by_n) / true_variance:.1%}")
around_truth = []
for _ in range(20_000):
    sample = rng.choice(hits, size=5)
    around_truth.append(((sample - hits.mean()) ** 2).sum() / 5)
show("The same with distances from the true mean, divided by n", round(np.mean(around_truth), 1))

# --- The central limit theorem -----------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.2))
rows = []
for ax, n in zip(axes, [5, 50, N]):
    means = np.array([rng.choice(week, size=n).mean() for _ in range(5000)])
    se = week.std() / np.sqrt(n)
    rows.append({"n": n, "above mean + 2 se": f"{(means > week.mean() + 2 * se).mean():.1%}",
                 "below mean - 2 se": f"{(means < week.mean() - 2 * se).mean():.1%}",
                 "median of the sample means": round(np.median(means), 1)})
    ax.hist(means, bins=np.linspace(0, np.percentile(means, 99.5), 40))
    ax.axvline(week.mean(), color=HIGHLIGHT, linewidth=1.5)
    ax.set_title(f"Means of {n:,} requests", fontsize=12)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel("ms")
fig.tight_layout()
save_for_book(fig, "uncertainty-sample-means-by-size", images_dir=IMAGES_DIR)
plt.close(fig)
show("How bell-shaped the sample means are (a bell has 2.3% on each side)", pd.DataFrame(rows).set_index("n"))
show("The week's mean", round(week.mean(), 1))

# --- The bootstrap -----------------------------------------------------------------------------

boot = []
for _ in range(10_000):
    resample = rng.choice(first, size=len(first))
    boot.append(summary(resample))
boot = pd.DataFrame(boot)

intervals = pd.DataFrame({"first sample": summary(first), "from": boot.quantile(0.025), "to": boot.quantile(0.975),
                          "the whole week": summary(week)})
show("Bootstrap intervals from the first sample", intervals.round(1))
show("Standard error of the mean: bootstrap, and sd / sqrt(n) from the sample",
     (round(boot["mean"].std(), 1), round(first.std(ddof=1) / np.sqrt(N), 1)))
show("Standard deviation of the first sample and of the week", (round(first.std(ddof=1), 1), round(week.std(), 1)))
show("Requests slower than 5 s in the first sample, and expected in a sample of this size",
     ((first > 5000).sum(), round(N * (week > 5000).mean(), 1)))
show("Distinct rows in one resample, as a share", f"{len(np.unique(rng.choice(N, size=N))) / N:.1%}")

boot_2 = pd.DataFrame([summary(rng.choice(second, size=len(second))) for _ in range(10_000)])
show("Bootstrap interval of the p95, second sample", (round(boot_2["p95"].quantile(0.025), 1), round(boot_2["p95"].quantile(0.975), 1)))
show("Bootstrap interval of the mean, second sample", (round(boot_2["mean"].quantile(0.025), 1), round(boot_2["mean"].quantile(0.975), 1)))

# --- What the 95% is a property of ----------------------------------------------------------


def bootstrap_interval(sample, statistic, rng, rounds=1000):
    """A 95% percentile interval. All resamples at once: one row of `resamples` is one resample."""
    resamples = rng.choice(sample, size=(rounds, len(sample)))
    return np.percentile(statistic(resamples), [2.5, 97.5])


def mean_of_rows(resamples):
    return resamples.mean(axis=1)


truth = week.mean()
hit, t_hit, both, first_100 = 0, 0, 0, []
for i in range(1000):
    sample = rng.choice(week, size=N)
    low, high = bootstrap_interval(sample, mean_of_rows, rng)
    t_low, t_high = stats.t.interval(0.95, df=N - 1, loc=sample.mean(), scale=stats.sem(sample))
    if low <= truth <= high:
        hit += 1
    if t_low <= truth <= t_high:
        t_hit += 1
    if low <= truth <= high and t_low <= truth <= t_high:
        both += 1
    if i < 100:
        first_100.append((low, high))
show("Intervals for the mean that contain the week's mean, of 1,000", hit)
show("t intervals on the same 1,000 samples that contain it", t_hit)
show("Samples caught only by the bootstrap interval, only by the t interval", (hit - both, t_hit - both))
below = sum(1 for low, high in first_100 if high < truth)
above = sum(1 for low, high in first_100 if low > truth)
show("Of the first 100: intervals entirely below the truth, entirely above it", (below, above))
widths = sorted((high - low, not (low <= truth <= high)) for low, high in first_100)
show("Misses among the 10, 20 and 30 shortest of the first 100 intervals",
     (sum(m for _, m in widths[:10]), sum(m for _, m in widths[:20]), sum(m for _, m in widths[:30])))
show("Requests of the week between 176.4 ms and 244.5 ms", (((week > 176.4) & (week < 244.5)).sum(), f"{((week > 176.4) & (week < 244.5)).mean():.1%}"))

fig, ax = plt.subplots(figsize=(7.6, 4.0))
for i, (low, high) in enumerate(first_100):
    missed = not (low <= truth <= high)
    ax.plot([i, i], [low, high], color=HIGHLIGHT if missed else SERIES[0], linewidth=1.6)
ax.axhline(truth, color=MUTED, linewidth=1)
ax.set_title("100 samples, 100 intervals for the mean")
ax.set_xlabel("Sample")
ax.set_ylabel("ms")
ax.set_xticks([])
save_for_book(fig, "uncertainty-100-intervals", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Where the bootstrap fails -----------------------------------------------------------------

statistics = {
    "mean": mean_of_rows,
    "median": lambda r: np.median(r, axis=1),
    "p95": lambda r: np.percentile(r, 95, axis=1),
    "p99": lambda r: np.percentile(r, 99, axis=1),
    "p99.9": lambda r: np.percentile(r, 99.9, axis=1),
    "maximum": lambda r: r.max(axis=1),
}
truths = {"mean": week.mean(), "median": np.median(week), "p95": np.percentile(week, 95),
          "p99": np.percentile(week, 99), "p99.9": np.percentile(week, 99.9), "maximum": week.max()}
coverage = {}
for n in [20, 100, N]:
    hits_by_statistic = {name: 0 for name in statistics}
    for _ in range(1000):
        sample = rng.choice(week, size=n)
        resamples = rng.choice(sample, size=(1000, n))
        for name, statistic in statistics.items():
            low, high = np.percentile(statistic(resamples), [2.5, 97.5])
            if low <= truths[name] <= high:
                hits_by_statistic[name] += 1
    coverage[f"n = {n:,}"] = hits_by_statistic
show("Of 1,000 bootstrap intervals, how many contain the week's value", pd.DataFrame(coverage))
show("Chance that a sample of N rows contains the week's slowest request", f"{1 - (1 - 1 / len(week)) ** N:.1%}")
show("Rows of a sample of N above the week's p99.9", round(N * 0.001, 1))

# --- Rows are not independent ---------------------------------------------------------------

show("Requests, accounts", (len(requests), requests["user"].nunique()))
per_user = requests.groupby("user").agg(requests=("latency_ms", "size"), hits=("cache_hit", "sum"),
                                        total_ms=("latency_ms", "sum"))
top = per_user.sort_values("requests", ascending=False).head(5)
show("The five busiest accounts", top.assign(hit_share=(top["hits"] / top["requests"]).round(3)))
show("Their share of the requests", f"{top['requests'].sum() / len(requests):.1%}")
show("Hit share of the week", f"{requests['cache_hit'].mean():.1%}")

hit_flags = requests["cache_hit"].to_numpy()
by_rows = []
for _ in range(2000):
    resample = rng.choice(hit_flags, size=len(hit_flags))
    by_rows.append(resample.mean())

user_requests = per_user["requests"].to_numpy()
user_hits = per_user["hits"].to_numpy()
user_ms = per_user["total_ms"].to_numpy()
by_accounts, mean_by_accounts = [], []
for _ in range(2000):
    chosen = rng.integers(0, len(per_user), size=len(per_user))
    by_accounts.append(user_hits[chosen].sum() / user_requests[chosen].sum())
    mean_by_accounts.append(user_ms[chosen].sum() / user_requests[chosen].sum())
mean_by_rows = bootstrap_interval(week, mean_of_rows, rng, rounds=2000)

show("Hit share, 95% interval, resampling requests", [f"{x:.1%}" for x in np.percentile(by_rows, [2.5, 97.5])])
show("Hit share, 95% interval, resampling accounts", [f"{x:.1%}" for x in np.percentile(by_accounts, [2.5, 97.5])])
show("Mean latency, 95% interval, resampling requests", mean_by_rows.round(1))
show("Mean latency, 95% interval, resampling accounts", np.percentile(mean_by_accounts, [2.5, 97.5]).round(1))
show("Width of the hit-share interval, accounts / requests",
     round(np.ptp(np.percentile(by_accounts, [2.5, 97.5])) / np.ptp(np.percentile(by_rows, [2.5, 97.5])), 1))

fig, ax = plt.subplots(figsize=(7.6, 3.4))
bins = np.linspace(min(by_accounts), max(by_accounts), 60)
ax.hist(by_accounts, bins=bins, color=SERIES[1], alpha=0.85, label="resampling accounts")
ax.hist(by_rows, bins=bins, color=SERIES[0], alpha=0.85, label="resampling requests")
ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.set_title("The week's hit share in 2,000 resamples")
ax.set_yticks([])
ax.grid(False)
ax.legend(frameon=False)
save_for_book(fig, "uncertainty-requests-or-accounts", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Shares of small counts --------------------------------------------------------------------

clicks = np.array([1] + [0] * 75)
shares = []
for _ in range(10_000):
    shares.append(rng.choice(clicks, size=len(clicks)).mean())
show("Bootstrap interval for 1 subscriber of 76 clicks", [f"{x:.1%}" for x in np.percentile(shares, [2.5, 97.5])])
show("Resamples with no subscriber at all", f"{(np.array(shares) == 0).mean():.1%}")


def wilson(successes, n, z=1.96):
    share = successes / n
    center = (share + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(share * (1 - share) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return center - half, center + half


show("Wilson interval for 1 of 76", [f"{x:.1%}" for x in wilson(1, 76)])
show("The same from SciPy", stats.binomtest(1, 76).proportion_ci(method="wilson"))
show("Wilson interval for 2 of 2", [f"{x:.1%}" for x in wilson(2, 2)])
show("Wilson interval for 10 of 76", [f"{x:.1%}" for x in wilson(10, 76)])
show("Wilson interval for 7,624 of 57,575", [f"{x:.2%}" for x in wilson(7624, 57575)])

# Which interval keeps its promise when the true rate is 2% and there are 76 clicks
TRUE_RATE = 0.02
kept = {"bootstrap": 0, "share +- 1.96 se": 0, "wilson": 0, "experiments with no subscriber": 0}
for _ in range(10_000):
    successes = rng.binomial(76, TRUE_RATE)
    share = successes / 76
    kept["experiments with no subscriber"] += successes == 0
    se = np.sqrt(share * (1 - share) / 76)
    if share - 1.96 * se <= TRUE_RATE <= share + 1.96 * se:
        kept["share +- 1.96 se"] += 1
    low, high = wilson(successes, 76)
    if low <= TRUE_RATE <= high:
        kept["wilson"] += 1
    resampled = rng.binomial(76, share, size=1000) / 76   # The bootstrap of 76 zeros and ones
    low, high = np.percentile(resampled, [2.5, 97.5])
    if low <= TRUE_RATE <= high:
        kept["bootstrap"] += 1
show("Of 10,000 experiments with a true rate of 2%, intervals that contain 2%", kept)
show("Experiments with no subscriber at all", f"{(1 - TRUE_RATE) ** 76:.1%}")

# --- The shortcuts -------------------------------------------------------------------------------

show("t interval for the mean of the first sample",
     np.round(stats.t.interval(0.95, df=N - 1, loc=first.mean(), scale=stats.sem(first)), 1))
show("mean +- 1.96 standard errors", (round(first.mean() - 1.96 * stats.sem(first), 1), round(first.mean() + 1.96 * stats.sem(first), 1)))
result = stats.bootstrap((first,), np.mean, n_resamples=10_000, method="percentile", rng=rng)
show("scipy.stats.bootstrap, percentile", np.round([result.confidence_interval.low, result.confidence_interval.high], 1))
result = stats.bootstrap((first,), np.mean, n_resamples=10_000, rng=rng)
show("scipy.stats.bootstrap, default (BCa)", np.round([result.confidence_interval.low, result.confidence_interval.high], 1))

# --- The report ------------------------------------------------------------------------------------

show("The two samples' p95 intervals", (intervals.loc["p95", ["from", "to"]].round(1).tolist(),
                                       [round(boot_2["p95"].quantile(0.025), 1), round(boot_2["p95"].quantile(0.975), 1)]))

# --- The week, drawn again ---------------------------------------------------------------------
# The shop is generated, so the week can be drawn again with new luck. A separate generator
# keeps every earlier number of the chapter as it was.

fresh_hits, fresh_means = [], []
for seed in range(1000, 1040):
    week = shop_data.requests_world(seed).requests
    fresh_hits.append(week["cache_hit"].mean())
    fresh_means.append(week["latency_ms"].mean())
show("40 fresh weeks: middle 95% of the hit share, and of the mean latency",
     (np.percentile(fresh_hits, [2.5, 97.5]).round(3), np.percentile(fresh_means, [2.5, 97.5]).round(1)))
show("40 fresh weeks: smallest and largest hit share", (round(min(fresh_hits), 3), round(max(fresh_hits), 3)))

# Why the weeks differ: every script gets a new pace in every week. With the pace fixed, the weeks agree.
import dataclasses
steady = dataclasses.replace(shop_data.Checkout(), script_interval=(2.5, 2.5))
steady_hits, script_share = [], []
for seed in range(1000, 1040):
    steady_hits.append(shop_data.requests_world(seed, steady).requests["cache_hit"].mean())
    script_share.append(shop_data.requests_world(seed).truth["script"].mean())
show("40 fresh weeks: smallest and largest share of requests sent by scripts", (round(min(script_share), 3), round(max(script_share), 3)))
show("40 fresh weeks with every script at one request per 2.5 minutes: middle 95% of the hit share",
     np.percentile(steady_hits, [2.5, 97.5]).round(3))

scripted = per_user.sort_values("requests", ascending=False).index[:5]
fixed, others = per_user.loc[scripted], per_user.drop(scripted)
other_requests, other_hits, other_ms = (others[c].to_numpy() for c in ["requests", "hits", "total_ms"])
fresh_rng = np.random.default_rng(7)
hits_fixed, means_fixed = [], []
for _ in range(2000):
    chosen = fresh_rng.integers(0, len(others), size=len(others))
    total = fixed["requests"].sum() + other_requests[chosen].sum()
    hits_fixed.append((fixed["hits"].sum() + other_hits[chosen].sum()) / total)
    means_fixed.append((fixed["total_ms"].sum() + other_ms[chosen].sum()) / total)
show("The five scripted accounts kept, the other accounts resampled: hit share and mean latency",
     (np.percentile(hits_fixed, [2.5, 97.5]).round(3), np.percentile(means_fixed, [2.5, 97.5]).round(1)))
show("Number of other accounts", len(others))
