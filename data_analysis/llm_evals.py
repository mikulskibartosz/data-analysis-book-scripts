"""The code of the chapter "Is the new prompt better?" (#llm-evals), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/llm_evals.py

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


rng = np.random.default_rng(101)

# --- One run of the eval set

results = shop_data.load_eval_run()
show("First rows", results.head(3))
show("Rows, examples, articles", (len(results), results["example"].nunique(), results["article"].nunique()))
scores = results.groupby("prompt", sort=False)["passed"].agg(passed="sum", examples="size")
scores["score"] = scores["passed"] / scores["examples"]
show("Scores", scores)
for prompt, row in scores.iterrows():
    show(f"Wilson interval, {prompt}", stats.binomtest(int(row["passed"]), int(row["examples"])).proportion_ci(method="wilson"))


# --- The difference of two unpaired scores (the wrong way, for comparison)

wide = results.pivot(index="example", columns="prompt", values="passed")
old, new = wide["old"].to_numpy(), wide["new"].to_numpy()
differences = np.empty(10_000)
for i in range(10_000):
    differences[i] = rng.choice(new, len(new)).mean() - rng.choice(old, len(old)).mean()   # Two separate draws
show("Bootstrap of the difference, examples drawn separately for each prompt", np.percentile(differences, [2.5, 97.5]))


# --- Paired: the same examples

show("Both prompts on the same example", pd.crosstab(wide["old"], wide["new"]))
new_only, old_only = int((new & ~old).sum()), int((~new & old).sum())
show("Examples that only the new prompt passed, only the old one, and all disagreements", (new_only, old_only, new_only + old_only))
paired = np.empty(10_000)
for i in range(10_000):
    drawn = rng.integers(0, len(wide), len(wide))                  # The same examples for both prompts
    paired[i] = new[drawn].mean() - old[drawn].mean()
show("Paired bootstrap of the difference", np.percentile(paired, [2.5, 97.5]))
show("Share of paired resamples in which the new prompt isn't ahead", (paired <= 0).mean())

flips = 0
for i in range(100_000):
    heads = (rng.random(new_only + old_only) < 0.5).sum()           # Each disagreement goes to a prompt by coin
    if abs(heads - (new_only + old_only) / 2) >= abs(new_only - (new_only + old_only) / 2):
        flips += 1
show("Coin flips: share of 100,000 with a split at least as uneven", flips / 100_000)
show("stats.binomtest(new_only, new_only + old_only, 0.5).pvalue", stats.binomtest(new_only, new_only + old_only, 0.5).pvalue)


# --- The same prompt, run again

runs = shop_data.load_eval_runs()
by_run = runs.groupby(["prompt", "run"], sort=False)["passed"].sum().unstack("run")
show("Passed examples by prompt and run", by_run)
show("Runs in which the new prompt is ahead, level, behind",
     ((by_run.loc["new"] > by_run.loc["old"]).sum(), (by_run.loc["new"] == by_run.loc["old"]).sum(),
      (by_run.loc["new"] < by_run.loc["old"]).sum()))
old_runs = runs[runs["prompt"] == "old"].pivot(index="example", columns="run", values="passed")
show("Examples on which the old prompt disagrees with itself, run 1 against run 2", (old_runs[1] != old_runs[2]).sum())
pairs = [(a, b) for a in old_runs.columns for b in old_runs.columns if a < b]
show("The same for all ten pairs of runs", [int((old_runs[a] != old_runs[b]).sum()) for a, b in pairs])
show("Examples that the old prompt passed in some runs and failed in others", ((old_runs.sum(axis=1) > 0) & (old_runs.sum(axis=1) < 5)).sum())
show("Passes of the old prompt per example, in five runs", old_runs.sum(axis=1).value_counts().sort_index())

rate = runs.groupby(["example", "article", "prompt"])["passed"].mean().unstack("prompt").reset_index()
rate["difference"] = rate["new"] - rate["old"]
show("Mean score over five runs", (rate["old"].mean(), rate["new"].mean(), rate["difference"].mean()))
by_example = np.empty(10_000)
for i in range(10_000):
    by_example[i] = rng.choice(rate["difference"].to_numpy(), len(rate)).mean()
show("Bootstrap over examples of the five-run difference", np.percentile(by_example, [2.5, 97.5]))


# --- Ten articles

per_article = rate.groupby("article")[["old", "new", "difference"]].mean()
show("Scores by article", per_article.round(2))
show("Standard deviation of the articles' old scores, and what 5 independent questions would give",
     (per_article["old"].std(), np.sqrt(rate["old"].mean() * (1 - rate["old"].mean()) / 5)))
articles = per_article.index.to_numpy()
groups = {article: rate.loc[rate["article"] == article, ["old", "difference"]].to_numpy() for article in articles}
by_article_score, by_article = np.empty(10_000), np.empty(10_000)
for i in range(10_000):
    drawn = np.concatenate([groups[article] for article in rng.choice(articles, len(articles))])
    by_article_score[i], by_article[i] = drawn[:, 0].mean(), drawn[:, 1].mean()
by_example_score = np.empty(10_000)
for i in range(10_000):
    by_example_score[i] = rng.choice(rate["old"].to_numpy(), len(rate)).mean()
show("Old prompt's five-run score: bootstrap over examples, over articles",
     (np.percentile(by_example_score, [2.5, 97.5]), np.percentile(by_article_score, [2.5, 97.5])))
show("Difference: bootstrap over articles", np.percentile(by_article, [2.5, 97.5]))


# --- How many examples for a gain of 5 points?

DISAGREE = (new_only + old_only) / len(wide)          # Share of examples on which the two prompts disagree
GAIN = 0.05


def power(examples, disagree, gain, tests=2_000):
    """The share of eval sets of this size in which the test on the disagreements finds a true gain."""
    p_new_only, p_old_only = (disagree + gain) / 2, (disagree - gain) / 2
    found = 0
    for test in range(tests):
        kind = rng.random(examples)                   # Every example: new only, old only, or agreement
        wins = (kind < p_new_only).sum()
        losses = ((kind >= p_new_only) & (kind < p_new_only + p_old_only)).sum()
        if wins > losses and stats.binomtest(int(wins), int(wins + losses), 0.5).pvalue < 0.05:
            found += 1
    return found / tests


show("Assumed shares: disagree, new only, old only", (DISAGREE, (DISAGREE + GAIN) / 2, (DISAGREE - GAIN) / 2))
sizes = [50, 100, 200, 400, 700, 1000, 1500]
power_table = pd.DataFrame({"examples": sizes,
                            "disagree on 26%": [power(examples, DISAGREE, GAIN) for examples in sizes],
                            "disagree on 13%": [power(examples, DISAGREE / 2, GAIN) for examples in sizes]})
show("Share of tests that find a true gain of 5 points", power_table)


# --- The probability that the new prompt is better

kept = []
for draw in range(200_000):
    share = rng.random()                                            # Prior: any share of the disagreements for the new prompt
    if (rng.random(new_only + old_only) < share).sum() == new_only:
        kept.append(share)
kept = np.array(kept)
show("Draws kept, and the share of them over 0.5", (len(kept), (kept > 0.5).mean()))
posterior = stats.beta(1 + new_only, 1 + old_only)
show("Beta posterior: P(share > 0.5), and its 95% interval", (posterior.sf(0.5), posterior.ppf([0.025, 0.975])))
gain = (2 * kept - 1) * DISAGREE
show("The gain in points that the kept draws imply: median and 95% interval", (np.median(gain), np.percentile(gain, [2.5, 97.5])))
show("Probability that the gain is over five points, and that the new prompt is worse by more than two", ((gain > 0.05).mean(), (gain < -0.02).mean()))


# --- Charts

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(1, 6)
ax.plot(x, by_run.loc["old"] / 50, marker="o", color=MUTED, linewidth=2, label="old prompt")
ax.plot(x, by_run.loc["new"] / 50, marker="o", color=SERIES[0], linewidth=2, label="new prompt")
ax.set_xticks(x)
ax.set_xlabel("Run")
ax.set_ylabel("Score on the 50 examples")
ax.set_ylim(0.7, 0.95)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
ax.legend(frameon=False)
save_for_book(fig, "llm-evals-five-runs", IMAGES_DIR)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(power_table["examples"], power_table["disagree on 26%"], marker="o", color=SERIES[0], linewidth=2,
        label="the prompts disagree on 26% of the examples")
ax.plot(power_table["examples"], power_table["disagree on 13%"], marker="o", color=SERIES[1], linewidth=2,
        label="on 13%")
ax.axhline(0.8, color=MUTED, linestyle="--", linewidth=1)
ax.set_xlabel("Examples in the eval set")
ax.set_ylabel("Tests that find a gain of 5 points")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
ax.legend(frameon=False, loc="lower right")
save_for_book(fig, "llm-evals-power", IMAGES_DIR)
