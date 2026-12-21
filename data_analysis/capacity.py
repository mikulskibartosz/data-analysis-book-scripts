"""The code of the chapter "How much traffic can we handle?" (#capacity), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/capacity.py

It prints every number and table of the chapter and writes its charts to
images/books/data-analysis. Where the book shows a bare expression and its result, the
way a notebook would, the expression is here as the second argument of `show()`.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

import shop_data
from chart_style import HIGHLIGHT, MUTED, SERIES, save_for_book

IMAGES_DIR = "images/books/data-analysis"
PROMISE_MS = 500


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


def p99(values):
    return np.percentile(values, 99)


def by_step(requests):
    """One row per load step: requests, the share that failed, and the latency of the successful requests."""
    succeeded = requests[requests["status"] == 200].groupby("step")["latency_ms"]
    return pd.DataFrame({"requests": requests.groupby("step").size(),
                         "failed": requests.groupby("step")["status"].apply(lambda status: (status != 200).mean()),
                         "median": succeeded.median(), "p99": succeeded.apply(p99)})


# --- The test

test = shop_data.load_capacity_test()
show("The capacity test: rows", len(test))
show("The capacity test: first rows", test.head(3))
show("The capacity test by step", by_step(test).round({"failed": 3, "median": 1, "p99": 1}))

# --- The freezes: seconds in which the API answered nothing

answered_in = (test["sent"] + test["latency_ms"] / 1000).astype(int)
answers = test.groupby(answered_in).size().reindex(range(1800), fill_value=0)
silent = set(answers[answers == 0].index)
freezes = [second for second in sorted(silent) if second - 1 not in silent]
show("Silent seconds", sorted(silent))
show("Freezes start at second", freezes)

succeeded = test[test["status"] == 200]
sent_in = test["sent"].astype(int)
median_by_second = succeeded.groupby(succeeded["sent"].astype(int))["latency_ms"].median()
median_by_second = median_by_second.reindex(range(1800), fill_value=np.inf)     # A second without any success

damaged, rows = set(), []
for start in freezes:
    damaged.add(start - 1)                      # The freeze began somewhere in the second before
    second = start
    while median_by_second[second] > 100:       # Walk on until a second looks normal again
        damaged.add(second)
        second += 1
    window = test[(sent_in >= start - 1) & (sent_in < second)]
    rows.append({"freeze": start, "load": test.loc[sent_in == start, "step"].iloc[0], "seconds": second - (start - 1),
                 "requests": len(window), "over_500_ms": (window["latency_ms"] > PROMISE_MS).sum(),
                 "failed": (window["status"] != 200).sum()})
freeze_table = pd.DataFrame(rows).set_index("freeze")
show("The freezes and what they cost", freeze_table)

# --- The steady seconds of every step

WARM_UP = 10
steady = test[~sent_in.isin(damaged) & (test["sent"] >= WARM_UP)]
steady_table = by_step(steady)
steady_table.insert(1, "seconds", steady.groupby("step")["sent"].apply(lambda sent: sent.astype(int).nunique()))
show("Steady seconds by step", steady_table.round({"failed": 3, "median": 1, "p99": 1}))

steady_ok = steady[steady["status"] == 200]
done = (steady_ok["sent"] + steady_ok["latency_ms"] / 1000).astype(int)
last = steady_ok[steady_ok["step"] == 375]
show("Step 375: successful responses per second, second minute on",
     last.groupby(done[last.index]).size().loc[1690:1795].mean())

even = shop_data.load_capacity_test_evenly_spaced()
even_ok = even[(even["status"] == 200) & ~even["sent"].astype(int).isin(damaged)]
show("Evenly spaced requests: p99 of the steady seconds at 300, 350 and 360",
     even_ok.groupby("step")["latency_ms"].apply(p99).loc[[300, 350, 360]].round(1))

# --- The straight line through the first steps

below = steady_table[steady_table["failed"] == 0]
loads, p99s = below.index.to_numpy(float), below["p99"].to_numpy()
show("Steps without failures", loads)
first = loads <= 300
line_slope, line_base = np.polyfit(loads[first], p99s[first], 1)
show("Straight line through the steps up to 300: slope (ms per request per second), intercept", (line_slope, line_base))
show("The line's p99 at 375 and at 1,000 requests per second", (line_base + line_slope * 375, line_base + line_slope * 1000))
show("The line reaches 500 ms at", (PROMISE_MS - line_base) / line_slope)


# --- A curve with a limit

def fit_curve(loads, p99s):
    """The limit, the base, and the weight of the queue that fit the steps best."""
    best = None
    for limit in np.arange(loads.max() + 1, 1000):
        closeness = 1 / (limit - loads)
        weight, base = np.polyfit(closeness, p99s, 1)
        error = ((base + weight * closeness - p99s) ** 2).sum()
        if best is None or error < best[0]:
            best = (error, limit, base, weight)
    return best[1:]


def promise_load(limit, base, weight):
    """The load at which the curve reaches the promise."""
    return limit - weight / (PROMISE_MS - base)


limit, base, weight = fit_curve(loads, p99s)
show("Fitted limit, base, weight", (limit, base, weight))
fitted = pd.DataFrame({"p99": p99s, "curve": base + weight / (limit - loads)}, index=below.index)
show("The steps and the curve", fitted.round(1))
show("Load at which the curve reaches 500 ms", promise_load(limit, base, weight))
show("Load at which the curve reaches 200 ms", limit - weight / (200 - base))


# --- The shortcut

def curve(load, limit, base, weight):
    return base + weight / (limit - load)


estimate, covariance = curve_fit(curve, loads, p99s, p0=(limit, base, weight),
                                 bounds=([loads.max() + 0.5, 0, 0], [1000, 1000, 1e6]))
show("curve_fit: limit, base, weight", estimate)
show("curve_fit: standard errors", np.sqrt(np.diag(covariance)))
spread = stats.t.ppf(0.975, len(loads) - 3) * np.sqrt(covariance[0, 0])       # Nine points, three unknowns
show("curve_fit: the multiplier of the standard error", stats.t.ppf(0.975, len(loads) - 3))
show("curve_fit: interval of the limit", (estimate[0] - spread, estimate[0] + spread))

# --- The interval: resample the seconds of every step and fit again

rng = np.random.default_rng(73)
seconds_of = {step: [group.to_numpy() for _, group in rows.groupby(rows["sent"].astype(int))["latency_ms"]]
              for step, rows in steady_ok.groupby("step") if step in below.index}

ROUNDS = 1000
resampled_p99s = np.empty((ROUNDS, len(loads)))
for i in range(ROUNDS):
    for j, step in enumerate(below.index):
        seconds = seconds_of[step]
        chosen = rng.integers(0, len(seconds), size=len(seconds))
        resampled_p99s[i, j] = p99(np.concatenate([seconds[second] for second in chosen]))

show("Resampled p99 by step: 2.5% and 97.5%",
     pd.DataFrame(np.percentile(resampled_p99s, [2.5, 97.5], axis=0).T, index=below.index, columns=["low", "high"]).round(1))


def refit(last_load):
    """Fit every resampled test, cut off after the step at `last_load`."""
    kept = loads <= last_load
    fits = np.array([fit_curve(loads[kept], row[kept]) for row in resampled_p99s])
    return fits[:, 0], np.array([promise_load(*fit) for fit in fits])


limits, promise_loads = refit(360)
show("Limit: 95% interval", np.percentile(limits, [2.5, 97.5]))
show("Load at the promise: 95% interval", np.percentile(promise_loads, [2.5, 97.5]))

# --- Near the limit, a queue lasts longer than a second: resample blocks of 10 s

block_rng = np.random.default_rng(74)
rows = []
for step in [300, 350, 360]:
    in_step = steady_ok[steady_ok["step"] == step]
    slow = (in_step["latency_ms"] > 200).groupby(in_step["sent"].astype(int)).mean()
    blocks = [group.to_numpy() for _, group in in_step.groupby((in_step["sent"] // 10).astype(int))["latency_ms"]]
    by_blocks = np.empty(ROUNDS)
    for i in range(ROUNDS):
        chosen = block_rng.integers(0, len(blocks), size=len(blocks))
        by_blocks[i] = p99(np.concatenate([blocks[block] for block in chosen]))
    j = list(below.index).index(step)
    rows.append({"step": step, "p99": p99s[j], "slow share, this second against the next": slow.autocorr(1),
                 "seconds: low": np.percentile(resampled_p99s[:, j], 2.5),
                 "seconds: high": np.percentile(resampled_p99s[:, j], 97.5),
                 "blocks: low": np.percentile(by_blocks, 2.5), "blocks: high": np.percentile(by_blocks, 97.5)})
show("The p99 of three steps: resampled seconds against resampled blocks of 10 s",
     pd.DataFrame(rows).set_index("step").round(2))

at_360 = steady_ok[steady_ok["step"] == 360]
show("Step 360: p99 of each of its three minutes",
     at_360.groupby((at_360["sent"] // 60).astype(int))["latency_ms"].apply(p99).round(0))

# --- Tests that stopped early

rows = []
for last_load in [250, 300, 325, 340, 350, 360]:
    kept = loads <= last_load
    fit = fit_curve(loads[kept], p99s[kept])
    _, answers_at = refit(last_load)
    rows.append({"last step": last_load, "limit": fit[0], "load at the promise": promise_load(*fit),
                 "low": np.percentile(answers_at, 2.5), "high": np.percentile(answers_at, 97.5)})
stopped = pd.DataFrame(rows).set_index("last step")
show("The same fit on tests that stopped early", stopped.round(0))

fig, ax = plt.subplots(figsize=(9, 5))
grid = np.linspace(100, limit - 1.5, 400)
ax.plot(grid, curve(grid, limit, base, weight), color=SERIES[0], label="Curve with a limit")
ax.plot([100, 400], [line_base + line_slope * 100, line_base + line_slope * 400], color=MUTED, linestyle="--",
        label="Straight line through the steps up to 300")
ax.scatter(loads, p99s, color=SERIES[0], zorder=3, label="p99 of a step's steady seconds")
ax.axhline(PROMISE_MS, color=HIGHLIGHT, linewidth=1)
ax.text(102, PROMISE_MS + 8, "The promise: 500 ms", color=HIGHLIGHT)
ax.axvline(limit, color=MUTED, linewidth=1, linestyle=":")
ax.text(limit + 2, 300, f"Fitted limit: {limit:.0f}", color=MUTED)
ax.set_ylim(100, 600)
ax.set_xlim(95, 400)
ax.set_xlabel("Requests per second")
ax.set_ylabel("p99 of the successful requests (ms)")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.72))
fig.tight_layout()
save_for_book(fig, "capacity-curve-and-line", images_dir=IMAGES_DIR)

# --- The Universal Scalability Law


def usl(n, alone=100.0, contention=0.03, coherency=0.0005):
    return alone * n / (1 + contention * (n - 1) + coherency * n * (n - 1))


rows = []
for n in [1, 2, 4, 8, 16, 32, 44, 64, 128]:
    rows.append({"servers": n, "no losses": 100 * n, "contention only": usl(n, coherency=0), "both": usl(n)})
show("Universal Scalability Law: requests per second", pd.DataFrame(rows).set_index("servers").round(0))
show("Its peak is at", np.sqrt((1 - 0.03) / 0.0005))

# --- A freeze under load


ROOM = 840      # 40 threads and 800 places in the queue. What doesn't fit is rejected


def recovery_seconds(load, limit, freeze=4.0, tick=0.1):
    """How long the API needs to work off what arrived during a freeze."""
    backlog, seconds = min(freeze * load, ROOM), 0.0
    while backlog > 0:
        backlog -= (limit - load) * tick      # Per tick, it finishes `limit` and gets `load` new ones
        seconds += tick
    return seconds


rows = []
for load in [100, 150, 200, 250, 300, 325, 340, 350]:
    recovery = recovery_seconds(load, limit)
    rows.append({"load": load, "waiting after the freeze": min(4 * load, ROOM), "rejected": max(4 * load - ROOM, 0),
                 "seconds to recover": recovery,
                 "slow seconds": 4 + recovery, "requests in them": load * (4 + recovery)})
recovery_table = pd.DataFrame(rows).set_index("load")
show("A 4 s freeze by load, computed", recovery_table.round(1))
show("Load at which 4 s of requests fill the queue of 800 and the 40 threads", 840 / 4)

# --- How often does it freeze?

HOURS = 0.5
plausible = []
for per_hour in np.arange(0.1, 40, 0.1):
    counts = rng.poisson(per_hour * HOURS, size=20_000)       # Half-hour tests of a world with this rate
    if (counts >= 3).mean() > 0.025 and (counts <= 3).mean() > 0.025:
        plausible.append(per_hour)
show("Freezes per hour that fit 3 in half an hour: lowest and highest", (min(plausible), max(plausible)))
show("The same from the chi-squared formula",
     (stats.chi2.ppf(0.025, 2 * 3) / 2 / HOURS, stats.chi2.ppf(0.975, 2 * 3 + 2) / 2 / HOURS))

rows = []
for per_hour in [1.2, 6, 17.5]:
    highest = 0
    for load in range(1, int(limit)):
        slow_share = per_hour * (4 + recovery_seconds(load, limit)) / 3600
        if slow_share <= 0.01:
            highest = load
    rows.append({"freezes per hour": per_hour, "slow share of an hour with no load": per_hour * 4 / 3600,
                 "highest load that keeps the promise": highest})
show("Share of hours with more than 6 freezes, at 6 per hour on average", 1 - stats.poisson.cdf(6, 6))
show("The promise over an hour, by freeze rate", pd.DataFrame(rows).set_index("freezes per hour").round(4))

fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, start in zip(axes, freezes):
    shown = median_by_second.loc[start - 5:start + 55] / 1000
    ax.plot(shown.index - (start - 1), shown, color=SERIES[0])
    ax.axhline(PROMISE_MS / 1000, color=HIGHLIGHT, linewidth=1)
    ax.set_title(f"At {freeze_table.loc[start, 'load']} requests per second", fontsize=12)
    ax.set_xlabel("Seconds since the freeze began")
axes[0].set_ylabel("Median latency by second (s)")
fig.tight_layout()
save_for_book(fig, "capacity-three-freezes", images_dir=IMAGES_DIR)

# --- The peak

traffic = shop_data.load_sale_traffic()
newsletters = shop_data.load_newsletters()
show("Traffic: rows and first rows", (len(traffic), traffic.head(3)))
show("Newsletters", newsletters)

traffic["per_second"] = traffic["requests"] / 60
show("Mean requests per second since the sale began", traffic["per_second"].mean())
busiest = traffic.loc[traffic["per_second"].idxmax()]
show("The busiest minute", busiest)
show("Busiest minute against the mean", busiest["per_second"] / traffic["per_second"].mean())
daily_peak = traffic.groupby(traffic["minute"].dt.date)["per_second"].max()
show("Busiest minute of every day", daily_peak.round(0))
show("Busiest minute of the days without a newsletter: lowest, median, highest",
     (lambda quiet: (quiet.min(), quiet.median(), quiet.max()))(
         daily_peak[~pd.to_datetime(daily_peak.index).isin(newsletters["sent_at"].dt.normalize())]))

newsletter_days = set(newsletters["sent_at"].dt.date)
weekend = traffic["minute"].dt.dayofweek >= 5
ten_to_eleven = traffic["minute"].dt.hour == 10
ordinary = ~traffic["minute"].dt.date.isin(newsletter_days)
usual = {False: traffic.loc[ten_to_eleven & ordinary & ~weekend, "per_second"].mean(),
         True: traffic.loc[ten_to_eleven & ordinary & weekend, "per_second"].mean()}
show("Usual requests per second from 10:00 to 11:00: weekdays, weekends", (usual[False], usual[True]))

rows = []
for sent_at, share in zip(newsletters["sent_at"], newsletters["share_of_list"]):
    hour_after = traffic[(traffic["minute"] >= sent_at) & (traffic["minute"] < sent_at + pd.Timedelta(hours=1))]
    peak = hour_after["per_second"].max()
    extra = peak - usual[sent_at.dayofweek >= 5]
    rows.append({"sent_at": sent_at, "share_of_list": share, "peak": peak,
                 "minutes_to_peak": int((hour_after.loc[hour_after["per_second"].idxmax(), "minute"] - sent_at).total_seconds() / 60),
                 "extra": extra, "extra_for_the_whole_list": extra / share,
                 "saturday": usual[True] + extra / share})
peaks = pd.DataFrame(rows).set_index("sent_at")
show("The newsletters' peaks and what they say about Saturday", peaks.round({"peak": 1, "extra": 1, "extra_for_the_whole_list": 1, "saturday": 1}))
show("Saturday's peak: lowest and highest of the three", (peaks["saturday"].min(), peaks["saturday"].max()))
MEASURED = 350          # The highest step that kept the promise with room to spare
show("The measured 350 against Saturday's peak: lowest and highest ratio",
     (MEASURED / peaks["saturday"].max(), MEASURED / peaks["saturday"].min()))
show("The measured 350 against the mean of the sale", MEASURED / traffic["per_second"].mean())
show("Saturday's highest forecast against the mean of the sale", peaks["saturday"].max() / traffic["per_second"].mean())
worst = peaks["saturday"].max()
show("A freeze at Saturday's highest forecast: seconds to recover, requests in the slow seconds",
     (recovery_seconds(worst, limit), worst * (4 + recovery_seconds(worst, limit))))
halves = usual[True] + peaks["extra_for_the_whole_list"] / 2
show("Saturday's peak if the newsletter goes out in two halves: lowest and highest", (halves.min(), halves.max()))
show("A freeze at the highest of those: seconds to recover, requests in the slow seconds, requests waiting",
     (recovery_seconds(halves.max(), limit), halves.max() * (4 + recovery_seconds(halves.max(), limit)), 4 * halves.max()))
show("Twice the mean of the sale", 2 * traffic["per_second"].mean())
show("Minutes above twice the mean, and their share", ((traffic["per_second"] > 2 * traffic["per_second"].mean()).sum(),
                                                       (traffic["per_second"] > 2 * traffic["per_second"].mean()).mean()))

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(traffic["minute"], traffic["per_second"], color=SERIES[0], linewidth=0.6)
ax.axhline(MEASURED, color=HIGHLIGHT, linewidth=1)
ax.text(traffic["minute"].iloc[0], MEASURED + 6, f"Measured to keep the promise: {MEASURED} requests per second", color=HIGHLIGHT)
ax.axhspan(peaks["saturday"].min(), peaks["saturday"].max(), color=MUTED, alpha=0.25)
ax.text(traffic["minute"].iloc[0], peaks["saturday"].max() + 6, "Saturday's peak, from the three newsletters", color=MUTED)
ax.axhline(traffic["per_second"].mean(), color=MUTED, linewidth=1, linestyle="--")
ax.set_ylim(0, MEASURED + 40)
ax.set_ylabel("Requests to the API per second, by minute")
ax.set_xlabel("Days of the sale")
fig.autofmt_xdate()
fig.tight_layout()
save_for_book(fig, "capacity-sale-traffic", images_dir=IMAGES_DIR)
