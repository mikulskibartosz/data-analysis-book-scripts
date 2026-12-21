"""The code of the chapter "Did the deploy cause it?" (#causation), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/causation.py

It prints every number and table of the chapter and writes its charts to
images/books/data-analysis. Where the book shows a bare expression and its result, the
way a notebook would, the expression is here as the second argument of `show()`.
"""
import matplotlib.dates as mdates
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


# --- "Roll it back" ---------------------------------------------------------------------------

requests = shop_data.load_requests()
DEPLOY = pd.Timestamp("2026-11-03 14:00")
NEWSLETTER = pd.Timestamp("2026-11-03 16:00")
DAY = pd.Timedelta("24h")

before = requests[(requests["time"] >= DEPLOY - DAY) & (requests["time"] < DEPLOY)]
after = requests[(requests["time"] >= DEPLOY) & (requests["time"] < DEPLOY + DAY)]
show("Requests and mean latency, 24 hours before and after the deploy",
     (len(before), round(before["latency_ms"].mean(), 1), len(after), round(after["latency_ms"].mean(), 1)))
real_change = after["latency_ms"].mean() / before["latency_ms"].mean() - 1
show("The change", f"{real_change:.1%}")
show("Welch's t-test on the two days", stats.ttest_ind(after["latency_ms"], before["latency_ms"], equal_var=False).pvalue)

requests["hour"] = requests["time"].dt.floor("h")
hourly = requests.groupby("hour").agg(requests=("latency_ms", "size"), mean_latency=("latency_ms", "mean"),
                                      hit_ratio=("cache_hit", "mean"))
hourly = hourly.reindex(pd.date_range("2026-11-02", periods=7 * 24, freq="h"))
show("Hours of the week, hours with requests", (len(hourly), int(hourly["requests"].notna().sum())))


def six_hour_means(column, frame=requests):
    return frame.groupby(frame["time"].dt.floor("6h"))[column].mean()


fig, ax = plt.subplots(figsize=(7.6, 3.6))
blocks = six_hour_means("latency_ms")
blocks = blocks[blocks.index < pd.Timestamp("2026-11-05")]
ax.step(blocks.index, blocks.to_numpy(), where="post")
ax.axvline(DEPLOY, color=HIGHLIGHT, linewidth=1.5)
ax.annotate("the deploy", xy=(DEPLOY, ax.get_ylim()[1]), xytext=(-5, -4), textcoords="offset points", color=HIGHLIGHT, va="top", ha="right")
ax.set_title("Mean latency of the checkout API, six hours at a time")
ax.set_ylabel("ms")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
ax.xaxis.set_major_locator(mdates.DayLocator())
save_for_book(fig, "causation-latency-around-the-deploy", images_dir=IMAGES_DIR)
plt.close(fig)
show("Mean latency in six-hour blocks, Monday to Wednesday", blocks.round(1))

# --- A week in which the deploy does nothing ------------------------------------------------


def quiet_week(rng):
    """The mean latency of every hour of a made-up week in which nothing changes."""
    hours = np.arange(7 * 24)
    time_of_day = 1 + 0.15 * np.sin(2 * np.pi * (hours % 24 + 3) / 24)    # Slowest at 3 AM
    kind_of_day = rng.normal(1, 0.08, size=7)[hours // 24]                # Some days are worse
    noise = rng.normal(1, 0.10, size=len(hours))                          # No hour repeats exactly
    return 200 * time_of_day * kind_of_day * noise


def change_at(latency, hour, window):
    """The mean of the `window` hours from `hour` on, relative to the `window` hours before it."""
    return latency[hour:hour + window].mean() / latency[hour - window:hour].mean() - 1


rng = np.random.default_rng(7)
WEEKS = 10_000
changes = {24: [], 6: []}
for _ in range(WEEKS):
    latency = quiet_week(rng)
    deploy_hour = rng.integers(24, 6 * 24)       # a full day on each side
    for window in changes:
        changes[window].append(change_at(latency, deploy_hour, window))
changes = {window: np.array(values) for window, values in changes.items()}

for window, values in changes.items():
    show(f"Made-up weeks, {window} hours on each side: share with a rise of 10% or more, a rise as large as the real one, a fall of 10% or more",
         (f"{(values >= 0.10).mean():.1%}", f"{(values >= real_change).mean():.1%}", f"{(values <= -0.10).mean():.1%}"))
    show(f"  the middle 95% of the changes", np.percentile(values, [2.5, 97.5]).round(3))

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
for ax, (window, values) in zip(axes, changes.items()):
    ax.hist(100 * values, bins=60)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_title(f"{window} hours before and after", fontsize=11)
    ax.set_xlabel("Change in mean latency (%)")
    ax.set_yticks([])
    ax.grid(False)
fig.suptitle("10,000 deploys that do nothing")
save_for_book(fig, "causation-deploys-that-do-nothing", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Innocent hours of the real week ------------------------------------------------------------

times = requests["time"].to_numpy()
latencies = requests["latency_ms"].to_numpy()


def real_change_at(moment, window=DAY):
    """The same comparison on the log: the mean of the requests after `moment` against those before it."""
    is_before = (times >= moment - window) & (times < moment)
    is_after = (times >= moment) & (times < moment + window)
    return latencies[is_after].mean() / latencies[is_before].mean() - 1


moments = pd.date_range("2026-11-03 00:00", "2026-11-08 00:00", freq="h")
placebo = pd.Series([real_change_at(moment) for moment in moments], index=moments)
show("Moments tried", len(placebo))
show("The deploy's own change", f"{placebo[DEPLOY]:.1%}")
show("Moments with a rise at least as large as the deploy's", int((placebo >= placebo[DEPLOY]).sum()))
show("Moments with a rise of 10% or more, a fall of 10% or more", (int((placebo >= 0.10).sum()), int((placebo <= -0.10).sum())))
show("The largest rise and the largest fall", (placebo.idxmax(), f"{placebo.max():.1%}", placebo.idxmin(), f"{placebo.min():.1%}"))
quiet = placebo[(placebo.index < "2026-11-05 21:00")]
show("Before the incident can enter a window (up to Thursday 9 PM): moments, rises as large as the deploy's, the largest",
     (len(quiet), int((quiet >= placebo[DEPLOY]).sum()), quiet.idxmax(), f"{quiet.max():.1%}"))
tuesday = placebo["2026-11-03 08:00":"2026-11-04 08:00"]
show("Change by moment, Tuesday 8 AM to Wednesday 8 AM", (100 * tuesday).round(1))

fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.plot(placebo.index, 100 * placebo.to_numpy())
ax.axhline(0, color=MUTED, linewidth=1)
ax.plot([DEPLOY], [100 * placebo[DEPLOY]], "o", color=HIGHLIGHT)
ax.annotate("the deploy", xy=(DEPLOY, 100 * placebo[DEPLOY]), xytext=(0, -18), textcoords="offset points", color=HIGHLIGHT, ha="center")
ax.set_title("The day after against the day before, for every hour of the week")
ax.set_ylabel("Change in mean latency (%)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
ax.xaxis.set_major_locator(mdates.DayLocator())
save_for_book(fig, "causation-every-hour-as-a-deploy", images_dir=IMAGES_DIR)
plt.close(fig)

# --- What else changed ---------------------------------------------------------------------------


def describe(frame):
    hits, misses = frame[frame["cache_hit"]], frame[~frame["cache_hit"]]
    return {"requests": len(frame), "mean": frame["latency_ms"].mean(), "hit ratio": frame["cache_hit"].mean(),
            "mean of hits": hits["latency_ms"].mean(), "mean of misses": misses["latency_ms"].mean(),
            "median of hits": hits["latency_ms"].median(), "median of misses": misses["latency_ms"].median()}


split = pd.DataFrame({"day before": describe(before), "day after": describe(after)})
show("Before and after, split by cache hit", split.round(3))
show("Misses: change of the mean and of the median",
     (f"{split.loc['mean of misses', 'day after'] / split.loc['mean of misses', 'day before'] - 1:.1%}",
      f"{split.loc['median of misses', 'day after'] / split.loc['median of misses', 'day before'] - 1:.1%}"))


def mixed(hit_ratio, mean_of_hits, mean_of_misses):
    return hit_ratio * mean_of_hits + (1 - hit_ratio) * mean_of_misses


b, a = split["day before"], split["day after"]
show("The mean rebuilt from its parts: before, after",
     (round(mixed(b["hit ratio"], b["mean of hits"], b["mean of misses"]), 1), round(mixed(a["hit ratio"], a["mean of hits"], a["mean of misses"]), 1)))
same_mix = mixed(b["hit ratio"], a["mean of hits"], a["mean of misses"])
same_speed = mixed(a["hit ratio"], b["mean of hits"], b["mean of misses"])
show("After, with the hit ratio of the day before", (round(same_mix, 1), f"{same_mix / b['mean'] - 1:.1%}"))
show("Before, with the hit ratio of the day after", (round(same_speed, 1), f"{same_speed / b['mean'] - 1:.1%}"))

show("Permutation-free check of the misses, Mann-Whitney and Welch",
     (stats.mannwhitneyu(after.loc[~after["cache_hit"], "latency_ms"], before.loc[~before["cache_hit"], "latency_ms"]).pvalue,
      stats.ttest_ind(after.loc[~after["cache_hit"], "latency_ms"], before.loc[~before["cache_hit"], "latency_ms"], equal_var=False).pvalue))

# The two hours between the deploy and the newsletter, against the same two hours on Monday.
gap_hours = requests[(requests["time"] >= DEPLOY) & (requests["time"] < NEWSLETTER)]
monday_hours = requests[(requests["time"] >= DEPLOY - DAY) & (requests["time"] < NEWSLETTER - DAY)]
show("Tuesday 2 PM to 4 PM against Monday 2 PM to 4 PM", pd.DataFrame({"Monday": describe(monday_hours), "Tuesday": describe(gap_hours)}).round(3))

two_hours = requests.groupby(requests["time"].dt.floor("2h")).agg(requests=("latency_ms", "size"), hit_ratio=("cache_hit", "mean"))
show("Requests and hit ratio in two-hour blocks, Tuesday", two_hours["2026-11-03 08:00":"2026-11-04 06:00"].round(3))
evening = requests[(requests["time"] >= NEWSLETTER) & (requests["time"] < NEWSLETTER + pd.Timedelta("6h"))]
monday_evening = requests[(requests["time"] >= NEWSLETTER - DAY) & (requests["time"] < NEWSLETTER - DAY + pd.Timedelta("6h"))]
show("Six hours from 4 PM: requests and hit ratio on Monday and on Tuesday",
     (len(monday_evening), round(monday_evening["cache_hit"].mean(), 3), len(evening), round(evening["cache_hit"].mean(), 3)))

fig, ax = plt.subplots(figsize=(7.6, 3.6))
ratio = two_hours["hit_ratio"]
ratio = ratio[(ratio.index >= "2026-11-02") & (ratio.index < "2026-11-05")]
ax.step(ratio.index, 100 * ratio.to_numpy(), where="post")
for moment, label, side in [(DEPLOY, "the deploy", "right"), (NEWSLETTER, "the newsletter", "left")]:
    ax.axvline(moment, color=HIGHLIGHT, linewidth=1.5)
    ax.annotate(label, xy=(moment, ax.get_ylim()[0]), xytext=(-5 if side == "right" else 5, 6), textcoords="offset points",
                color=HIGHLIGHT, ha=side)
ax.set_title("Share of requests answered from the cache, two hours at a time")
ax.set_ylabel("%")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
ax.xaxis.set_major_locator(mdates.DayLocator())
save_for_book(fig, "causation-hit-ratio-around-the-deploy", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Correlation -----------------------------------------------------------------------------------

busy = hourly.dropna()
busy = busy[busy["requests"] >= 30]
show("Hours with at least 30 requests", len(busy))
x = busy["hit_ratio"].to_numpy()
y = busy["mean_latency"].to_numpy()


def pearson(x, y):
    """The mean product of the two columns, each measured in standard deviations from its mean."""
    total = 0.0
    for a, b in zip(x, y):
        total += (a - x.mean()) / x.std() * (b - y.mean()) / y.std()
    return total / len(x)


def ranks(values):
    return stats.rankdata(values)


show("pearson(hit ratio, mean latency), by loop and by scipy", (round(pearson(x, y), 3), stats.pearsonr(x, y)))
show("Its 95% interval from scipy", stats.pearsonr(x, y).confidence_interval())
show("spearman: pearson of the ranks, and scipy", (round(pearson(ranks(x), ranks(y)), 3), stats.spearmanr(x, y)))

incident_hour = busy["mean_latency"].idxmax()
show("The slowest hour", (incident_hour, busy.loc[incident_hour].round(3).to_dict()))
calm = busy.drop(index=incident_hour)
show("Without it: pearson and spearman", (round(stats.pearsonr(calm["hit_ratio"], calm["mean_latency"]).statistic, 3),
                                          round(stats.spearmanr(calm["hit_ratio"], calm["mean_latency"]).statistic, 3)))
show("Requests against mean latency: pearson, spearman, and pearson without the slowest hour",
     (round(stats.pearsonr(busy["requests"], y).statistic, 3), round(stats.spearmanr(busy["requests"], y).statistic, 3),
      round(stats.pearsonr(calm["requests"], calm["mean_latency"]).statistic, 3)))
show("Requests against hit ratio: pearson, spearman",
     (round(stats.pearsonr(busy["requests"], x).statistic, 3), round(stats.spearmanr(busy["requests"], x).statistic, 3)))

rng = np.random.default_rng(8)
boot = []
for _ in range(5000):
    rows = rng.integers(0, len(busy), size=len(busy))
    boot.append(stats.spearmanr(x[rows], y[rows]).statistic)
show("Bootstrap interval for spearman(hit ratio, mean latency)", np.percentile(boot, [2.5, 97.5]).round(3))

after_deploy = (busy.index >= DEPLOY).astype(float)
show("Correlation of 'after the deploy' with mean latency, hours of Monday to Wednesday",
     stats.pearsonr(after_deploy[busy.index < "2026-11-05"], y[busy.index < "2026-11-05"]))

fig, ax = plt.subplots(figsize=(7.6, 3.8))
ax.scatter(100 * calm["hit_ratio"], calm["mean_latency"], s=14)
ax.scatter([100 * busy.loc[incident_hour, "hit_ratio"]], [busy.loc[incident_hour, "mean_latency"]], s=24, color=HIGHLIGHT)
ax.annotate("Friday, 9 PM", xy=(100 * busy.loc[incident_hour, "hit_ratio"], busy.loc[incident_hour, "mean_latency"]),
            xytext=(8, -3), textcoords="offset points", color=HIGHLIGHT)
ax.set_title("Every hour of the week: hit ratio against mean latency")
ax.set_xlabel("Requests answered from the cache (%)")
ax.set_ylabel("Mean latency (ms)")
save_for_book(fig, "causation-hit-ratio-against-latency", images_dir=IMAGES_DIR)
plt.close(fig)

# --- The fix on the worst day -------------------------------------------------------------------

rng = np.random.default_rng(9)
fixes, better, change = 0, 0, []
for _ in range(WEEKS):
    days = quiet_week(rng).reshape(7, 24).mean(axis=1)
    for today in range(2, 6):                      # Wednesday to Saturday
        if days[today] > days[:today].max():       # The worst day so far gets the "fix"
            fixes += 1
            change.append(days[today + 1] / days[today] - 1)
            if days[today + 1] < days[today]:
                better += 1
show("Made-up weeks: fixes applied on the worst day so far", fixes)
show("Share of them followed by a better day", f"{better / fixes:.1%}")
show("The mean and the median change from that day to the next, over all fixes", (f"{np.mean(change):.1%}", f"{np.median(change):.1%}"))

daily = requests.groupby(requests["time"].dt.day_name(), sort=False)["latency_ms"].mean()
show("Mean latency by day in the real week", daily.round(1))

# --- Checks behind single sentences ---------------------------------------------------------

others = placebo.drop(index=DEPLOY)
show("Other moments with a rise at least as large as the deploy's: all, and up to Thursday 9 PM",
     (int((others >= placebo[DEPLOY]).sum()), int((others[others.index < "2026-11-05 21:00"] >= placebo[DEPLOY]).sum())))
show("Which of the quiet ones", list(quiet[quiet >= placebo[DEPLOY]].index.strftime("%a %H:%M")))
show("Moments with a change of 10% or more in either direction, of all", (int((placebo.abs() >= 0.10).sum()), len(placebo)))
show("The change at the newsletter's hour and at Tuesday 8 AM", (f"{placebo[NEWSLETTER]:.1%}", f"{placebo['2026-11-03 08:00']:.1%}"))
show("Made-up weeks: the 1st and 99th percentile of the changes, 24 hours and 6 hours",
     (np.percentile(changes[24], [1, 99]).round(3), np.percentile(changes[6], [1, 99]).round(3)))
band = calm.assign(decile=pd.cut(calm["hit_ratio"], [0, 0.5, 0.6, 0.7, 0.8, 1.0]))
show("Mean latency of the hours by hit ratio, without the slowest hour", band.groupby("decile", observed=True)["mean_latency"].agg(["size", "min", "mean", "max"]).round(0))
show("Range of the hit ratio over the hours", (round(busy["hit_ratio"].min(), 3), round(busy["hit_ratio"].max(), 3)))
show("Hit ratio on Wednesday and Tuesday", requests.groupby(requests["time"].dt.day_name(), sort=False)["cache_hit"].mean().round(3))

# --- Intervals for the split -------------------------------------------------------------------


def measures(frame):
    hits, misses = frame[frame["cache_hit"]], frame[~frame["cache_hit"]]
    return np.array([frame["latency_ms"].mean(), 100 * frame["cache_hit"].mean(), hits["latency_ms"].mean(),
                     misses["latency_ms"].mean(), hits["latency_ms"].median(), misses["latency_ms"].median()])


NAMES = ["mean", "hit ratio (points)", "mean of hits", "mean of misses", "median of hits", "median of misses"]


def change_intervals(first, second, rng, rounds=2000):
    """95% intervals for measures(second) - measures(first).

    An account can have requests in both periods, so each round draws accounts once, with
    replacement, and takes the requests of every drawn account in both periods along."""
    both = pd.concat([first.assign(period=0), second.assign(period=1)])
    groups = [group for _, group in both.groupby("user")]
    draws = []
    for _ in range(rounds):
        picked = rng.integers(0, len(groups), size=len(groups))
        resample = pd.concat([groups[i] for i in picked])
        draws.append(measures(resample[resample["period"] == 1]) - measures(resample[resample["period"] == 0]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame({"change": measures(second) - measures(first), "from": low, "to": high}, index=NAMES)


rng = np.random.default_rng(10)
both_days = pd.concat([before, after])
show("Accounts in the day before, in the day after, in either, in both",
     (before["user"].nunique(), after["user"].nunique(), both_days["user"].nunique(),
      len(set(before["user"]) & set(after["user"]))))
top = both_days["user"].value_counts().head(5)
show("Share of the two days' requests sent by the five busiest accounts", f"{top.sum() / len(both_days):.1%}")
show("Day after minus day before, 95% intervals", change_intervals(before, after, rng).round(1))
show("Tuesday 2 PM to 4 PM minus Monday 2 PM to 4 PM", change_intervals(monday_hours, gap_hours, rng).round(1))
show("Accounts in the two two-hour windows", (monday_hours["user"].nunique(), gap_hours["user"].nunique()))
show("Six hours from 4 PM, Tuesday minus Monday", change_intervals(monday_evening, evening, rng).round(1))
