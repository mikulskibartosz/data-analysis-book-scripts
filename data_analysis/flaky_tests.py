"""The code of the chapter "It passed 20 times. Is it fixed?" (#flaky-tests), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/flaky_tests.py

It prints every number and table of the chapter and writes its chart to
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


# --- The data

runs = shop_data.load_test_runs()
show("First rows", runs.head(3))
summary = runs.groupby("phase", sort=False)["passed"].agg(runs="size", failed=lambda passed: (~passed).sum())
summary["failure rate"] = summary["failed"] / summary["runs"]
show("Runs and failures by phase", summary)
old = runs[runs["phase"] == "before the fix"]
old_rate = 1 - old["passed"].mean()
show("Old failure rate with its Wilson interval",
     (old_rate, stats.binomtest(int((~old["passed"]).sum()), len(old)).proportion_ci(method="wilson")))
weeks = 6                                            # The history before the fix covers six weeks
show("Old runs per week and failures per week", (len(old) / weeks, (~old["passed"]).sum() / weeks))


# --- Twenty green runs of a test that isn't fixed

rng = np.random.default_rng(91)
GREEN = 20
all_green = 0
for attempt in range(100_000):
    failures = 0
    for run in range(GREEN):
        if rng.random() < old_rate:
            failures += 1
    if failures == 0:
        all_green += 1
show("Share of 100,000 attempts in which the unfixed test passed 20 times", all_green / 100_000)
show("(1 - 0.1) ** 20", (1 - old_rate) ** GREEN)
show("stats.binom.pmf(0, 20, 0.1)", stats.binom.pmf(0, GREEN, old_rate))


# --- Which failure rates fit 20 green runs?

rows = []
for rate in [0.30, 0.20, 0.15, 0.139, 0.10, 0.05, 0.02, 0.01, 0.001]:
    rows.append({"failure rate": rate, "20 green runs": (1 - rate) ** GREEN})
show("How often a test with this failure rate passes 20 times", pd.DataFrame(rows).round(4))
show("The rate at which 20 green runs happen 5% of the time, and 3 / 20", (1 - 0.05 ** (1 / GREEN), 3 / GREEN))
show("The same with 2.5%", 1 - 0.025 ** (1 / GREEN))


# --- How many green runs does it take?

def runs_needed(rate, risk=0.05):
    """The fewest green runs in a row that a test with this failure rate reaches less than `risk` of the time."""
    needed, chance = 0, 1.0
    while chance >= risk:
        needed += 1
        chance *= 1 - rate
    return needed


table = pd.DataFrame([{"failure rate to rule out": rate, "green runs needed": runs_needed(rate),
                       "3 / rate": 3 / rate} for rate in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001]])
show("Green runs needed", table)
needed = runs_needed(old_rate)
show("Runs to rule out the old rate; a half-fixed test passes them this often; a test at 2%",
     (needed, (1 - old_rate / 2) ** needed, (1 - 0.02) ** needed))
show("Twenty runs: a test at 5% and a test at 2% pass them this often", ((1 - 0.05) ** GREEN, (1 - 0.02) ** GREEN))
show("Days of CI that 149 and 299 runs take at the old pace", (149 / (len(old) / weeks) * 7, 299 / (len(old) / weeks) * 7))


# --- The failure rate after 20 green runs, as a distribution

kept = []
for draw in range(200_000):
    rate = rng.random()                              # The prior: any failure rate is as likely as any other
    if (rng.random(GREEN) >= rate).all():            # 20 runs of a test with that rate
        kept.append(rate)
kept = np.array(kept)
show("Draws kept, of 200,000", len(kept))
show("Kept rates: median, 95th percentile, share under 1%, share under the old rate",
     (np.median(kept), np.percentile(kept, 95), (kept < 0.01).mean(), (kept < old_rate).mean()))
posterior = stats.beta(1, 1 + GREEN)
show("Beta(1, 21): median, 95th percentile, share under 1%, share under the old rate",
     (posterior.median(), posterior.ppf(0.95), posterior.cdf(0.01), posterior.cdf(old_rate)))

kept_history = []
for draw in range(200_000):
    rate = rng.random() * old_rate                   # A prior from the history: the fix didn't make the test worse
    if (rng.random(GREEN) >= rate).all():
        kept_history.append(rate)
kept_history = np.array(kept_history)
show("Prior between 0 and the old rate: kept, median, 95th percentile, share under 1%",
     (len(kept_history), np.median(kept_history), np.percentile(kept_history, 95), (kept_history < 0.01).mean()))


# --- What retries hide

ATTEMPTS = 3
red = 0
for build in range(1_000_000):
    if (rng.random(ATTEMPTS) < old_rate).all():      # Red only if every attempt fails
        red += 1
show("Red builds of a 10% test with three attempts, per 1,000,000, and the formula", (red, old_rate ** ATTEMPTS))
show("Red builds per week before and after the retries", ((~old["passed"]).sum() / weeks, len(old) / weeks * old_rate ** ATTEMPTS))
show("Weeks between two red builds with retries", 1 / (len(old) / weeks * old_rate ** ATTEMPTS))
show("A bug that fails 10%, 30%, 50%, 90% of the runs: red builds with three attempts",
     {rate: round(rate ** ATTEMPTS, 4) for rate in [0.1, 0.3, 0.5, 0.9]})


# --- The suite

TESTS, RATE = 500, 0.001
red = 0
for build in range(20_000):
    if (rng.random(TESTS) < RATE).any():
        red += 1
show("Share of red builds: 500 tests that each fail 1 run in 1,000, and the formula", (red / 20_000, 1 - (1 - RATE) ** TESTS))
show("Red builds for other suites", pd.DataFrame(
    [{"tests": tests, "failure rate per test": rate, "red builds": 1 - (1 - rate) ** tests}
     for tests, rate in [(500, 0.001), (500, 0.0001), (2000, 0.001), (2000, 0.0001), (50, 0.001)]]).round(4))
show("Rate per test for 5% red builds with 500 tests, and green runs needed to show it",
     (1 - 0.95 ** (1 / TESTS), runs_needed(1 - 0.95 ** (1 / TESTS))))


# --- The chart

fig, ax = plt.subplots(figsize=(8, 4.2))
n = np.arange(0, 301)
for rate, color in [(0.10, HIGHLIGHT), (0.05, SERIES[1]), (0.02, SERIES[0]), (0.01, MUTED)]:
    ax.plot(n, (1 - rate) ** n, color=color, linewidth=2, label=f"fails {rate:.0%} of the runs")
ax.axhline(0.05, color=MUTED, linestyle="--", linewidth=1)
ax.annotate("5%", (300, 0.05), xytext=(-4, 4), textcoords="offset points", ha="right", color=MUTED)
ax.axvline(GREEN, color=MUTED, linestyle=":", linewidth=1)
ax.annotate("20 runs", (GREEN, 0.92), xytext=(5, 0), textcoords="offset points", color=MUTED)
ax.set_xlabel("Runs in a row")
ax.set_ylabel("Chance that all of them are green")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
ax.legend(frameon=False)
save_for_book(fig, "flaky-tests-green-runs", IMAGES_DIR)
