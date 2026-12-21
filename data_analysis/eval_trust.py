"""The code of the chapter "Can we trust the score?" (#eval-trust), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/eval_trust.py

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


def wilson(passed, total):
    return stats.binomtest(int(passed), int(total)).proportion_ci(method="wilson")


rng = np.random.default_rng(111)

# --- The judge against people

graded = shop_data.load_judge_calibration()
show("First rows", graded.head(3))
table = pd.crosstab(graded["people"], graded["judge"])
show("People against the judge", table)
show("Agreement", (graded["people"] == graded["judge"]).mean())
show("Pass rate by people and by the judge", (graded["people"].mean(), graded["judge"].mean()))
show("Agreement of a judge that passes everything", graded["people"].mean())
good, bad = graded[graded["people"]], graded[~graded["people"]]
passes_good, passes_bad = good["judge"].mean(), bad["judge"].mean()
show("The judge passes a correct answer / a wrong answer", (passes_good, passes_bad))
show("Wilson intervals of the two rates", (wilson(good["judge"].sum(), len(good)), wilson(bad["judge"].sum(), len(bad))))


# --- What the judge does to a pass rate

def measured(true_rate, passes_good, passes_bad):
    return true_rate * passes_good + (1 - true_rate) * passes_bad


rows = []
for true_rate in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    answers = rng.random(100_000) < true_rate                                        # Correct or wrong
    verdict = np.where(answers, rng.random(100_000) < passes_good, rng.random(100_000) < passes_bad)
    rows.append({"true pass rate": true_rate, "the judge reports": verdict.mean(),
                 "formula": measured(true_rate, passes_good, passes_bad)})
show("True and measured pass rates", pd.DataFrame(rows).round(3))
show("A true gain of 5 points is measured as", 0.05 * (passes_good - passes_bad))
show("True rate at which the judge is right on average", passes_bad / (1 - passes_good + passes_bad))


# --- The two prompts, graded by the judge

judged = shop_data.load_judged_eval()
scores = judged.groupby("prompt", sort=False)["judge"].agg(passed="sum", examples="size")
scores["judge's score"] = scores["passed"] / scores["examples"]
scores["corrected"] = (scores["judge's score"] - passes_bad) / (passes_good - passes_bad)
show("Scores by the judge, and corrected", scores.round(3))
show("Difference: judge, corrected", (scores["judge's score"].diff().iloc[-1], scores["corrected"].diff().iloc[-1]))

wide = judged.pivot(index="example", columns="prompt", values="judge")
old, new = wide["old"].to_numpy(), wide["new"].to_numpy()
people, judge = graded["people"].to_numpy(), graded["judge"].to_numpy()
raw, corrected, corrected_old, corrected_new = np.empty(10_000), np.empty(10_000), np.empty(10_000), np.empty(10_000)
for i in range(10_000):
    drawn = rng.integers(0, len(wide), len(wide))                  # Resample the eval set
    again = rng.integers(0, len(graded), len(graded))              # ...and the answers that calibrated the judge
    good_rate = judge[again][people[again]].mean()
    bad_rate = judge[again][~people[again]].mean()
    raw[i] = new[drawn].mean() - old[drawn].mean()
    corrected[i] = raw[i] / (good_rate - bad_rate)
    corrected_old[i] = (old[drawn].mean() - bad_rate) / (good_rate - bad_rate)
    corrected_new[i] = (new[drawn].mean() - bad_rate) / (good_rate - bad_rate)
show("Interval of the judge's difference", np.percentile(raw, [2.5, 97.5]))
show("Interval of the corrected difference", np.percentile(corrected, [2.5, 97.5]))
show("Interval of the old prompt's corrected score", np.percentile(corrected_old, [2.5, 97.5]))
show("Interval of the new prompt's corrected score", np.percentile(corrected_new, [2.5, 97.5]))
show("Interval of the new prompt's corrected score minus 70%, with the real questions resampled too",
     np.percentile(corrected_new - rng.binomial(200, 0.70, 10_000) / 200, [2.5, 97.5]))
only_eval, only_judge = np.empty(10_000), np.empty(10_000)
for i in range(10_000):
    drawn = rng.integers(0, len(wide), len(wide))
    again = rng.integers(0, len(graded), len(graded))
    only_eval[i] = (old[drawn].mean() - passes_bad) / (passes_good - passes_bad)          # The judge's rates held fixed
    good_rate, bad_rate = judge[again][people[again]].mean(), judge[again][~people[again]].mean()
    only_judge[i] = (old.mean() - bad_rate) / (good_rate - bad_rate)                      # The eval set held fixed
show("Old prompt's corrected score: interval when only the eval set is resampled", np.percentile(only_eval, [2.5, 97.5]))
show("...and when only the 200 graded answers are resampled", np.percentile(only_judge, [2.5, 97.5]))
show("Variances: both, eval set only, graded answers only", (corrected_old.var(), only_eval.var(), only_judge.var()))
show("Wilson interval of the old prompt's judged score", wilson(scores.loc["old", "passed"], 400))
truth = shop_data.load_judged_eval_truth().groupby("prompt", sort=False)["correct"].mean()
show("What people would have graded (the generator's truth)", (truth, truth.diff().iloc[-1]))


# --- Twenty variants on one eval set

variants = shop_data.load_prompt_variants()
variants["eval score"] = variants["eval set"] / 400
variants["fresh score"] = variants["fresh examples"] / 400
show("The twenty variants", variants)
best = variants.loc[variants["eval set"].idxmax()]
show("The best variant", best)
show("Mean, lowest and highest eval score", (variants["eval score"].mean(), variants["eval score"].min(), variants["eval score"].max()))
show("Mean fresh score of all variants", variants["fresh score"].mean())
show("Old prompt's judged score on the eval set", scores.loc["old", "judge's score"])

TRUE_RATE = 0.79
winners, winners_again = np.empty(10_000), np.empty(10_000)
for i in range(10_000):
    eval_scores = rng.binomial(400, TRUE_RATE, 20) / 400            # Twenty variants, all equally good
    fresh_scores = rng.binomial(400, TRUE_RATE, 20) / 400           # The same 20 on fresh examples
    winner = eval_scores.argmax()
    winners[i], winners_again[i] = eval_scores[winner], fresh_scores[winner]
show("Twenty equal variants: the winner's mean score on the eval set, on fresh examples", (winners.mean(), winners_again.mean()))
show("Share of rounds in which the winner beats the true rate by 3 points or more", (winners >= TRUE_RATE + 0.03).mean())
show("The winner's advantage by number of variants", pd.DataFrame(
    [{"variants": count, "winner's score minus the true rate": (rng.binomial(400, TRUE_RATE, (10_000, count)) / 400).max(axis=1).mean() - TRUE_RATE}
     for count in [1, 2, 5, 10, 20, 50]]).round(4))
show("The same with 50 examples and 20 variants", (rng.binomial(50, TRUE_RATE, (10_000, 20)) / 50).max(axis=1).mean() - TRUE_RATE)


# --- Questions that customers asked

real = shop_data.load_real_questions()
show("Real questions: passed, total, rate, Wilson interval", (real["passed"].sum(), len(real), real["passed"].mean(),
     wilson(real["passed"].sum(), len(real))))
show("The new prompt's score on the eval set by the judge, with its Wilson interval",
     (scores.loc["new", "judge's score"], wilson(scores.loc["new", "passed"], 400)))
show("The author's test: Wilson interval of 0 of 40", wilson(0, 40))


# --- The chart

fig, ax = plt.subplots(figsize=(8, 4.0))
ax.hist(winners, bins=np.arange(0.77, 0.90, 0.0025) - 0.00125, color=SERIES[0], alpha=0.85, label="the winner on the eval set",
        weights=np.full(len(winners), 1 / len(winners)))
ax.hist(winners_again, bins=np.arange(0.70, 0.90, 0.0025) - 0.00125, color=MUTED, alpha=0.6, label="the same variant on fresh examples",
        weights=np.full(len(winners), 1 / len(winners)))
ax.set_ylim(0, 0.15)
ax.axvline(TRUE_RATE, color=HIGHLIGHT, linestyle="--", linewidth=1.5)
ax.annotate("every variant's true rate", (TRUE_RATE, 0.085), xytext=(-6, 0), textcoords="offset points",
            ha="right", color=HIGHLIGHT)
ax.set_xlabel("Score on 400 examples")
ax.set_ylabel("Share of 10,000 rounds")
ax.set_xticks(np.arange(0.72, 0.89, 0.02))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
ax.legend(frameon=False, loc="upper left", ncols=2)
save_for_book(fig, "eval-trust-winner", IMAGES_DIR)
