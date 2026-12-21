"""The code of the chapter "How slow is the checkout?" (#distributions), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/distributions.py

It prints every number and table of the chapter and writes its charts to
images/books/data-analysis. Where the book shows a bare expression and its result, the
way a notebook would, the expression is here as the second argument of `show()`.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import shop_data
from chart_style import HIGHLIGHT, MUTED, SERIES, save_for_book

IMAGES_DIR = "images/books/data-analysis"


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


def ms(value, _=None):
    """An axis label for a latency: 50 ms, 1 s, 30 s."""
    return f"{value:,.0f} ms" if value < 1000 else f"{value / 1000:g} s"


# --- The number on the slide ------------------------------------------------------------

requests = shop_data.load_requests()
latency = requests["latency_ms"]

show("requests.head()", requests.head())
show("len(requests)", len(requests))
show("latency.mean()", latency.mean())

mean = latency.mean()
near = ((latency > 0.8 * mean) & (latency < 1.2 * mean)).sum()
show("Requests within 20% of the mean", (near, f"{near / len(latency):.1%}"))
show("Requests faster than the mean", ((latency < mean).sum(), f"{(latency < mean).mean():.1%}"))

# --- The histogram -------------------------------------------------------------------------

WIDTH = 500  # Milliseconds per bin
counts = [0] * 70
for value in latency:
    counts[int(value // WIDTH)] += 1

show("The first six bins, 500 ms each", counts[:6])
show("Share of the requests in the first bin", f"{counts[0] / len(latency):.1%}")
show("Bins with fewer than ten requests", sum(1 for c in counts if c < 10))

# The same with bins that grow by a constant factor
edges = np.logspace(1, np.log10(40_000), 60)
log_counts, _ = np.histogram(latency, bins=edges)
show("Slowest and fastest request", (latency.min(), latency.max()))

fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(7.6, 3.6))
left_ax.bar(np.arange(70) * WIDTH, counts, width=WIDTH, align="edge")
left_ax.set_title("Bins of 500 ms")
left_ax.set_xlabel("Latency")
left_ax.xaxis.set_major_formatter(ms)
left_ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
right_ax.bar(edges[:-1], log_counts, width=np.diff(edges), align="edge")
right_ax.set_xscale("log")
right_ax.set_title("Bins on a log axis")
right_ax.set_xlabel("Latency")
right_ax.set_xticks([10, 100, 1000, 10_000])
right_ax.xaxis.set_major_formatter(ms)
right_ax.axvline(mean, color=HIGHLIGHT, linewidth=1.5)
right_ax.annotate("the mean", xy=(mean, max(log_counts)), xytext=(4, -4), textcoords="offset points",
                  color=HIGHLIGHT, va="top")
fig.tight_layout()
save_for_book(fig, "distributions-histogram-linear-and-log", images_dir=IMAGES_DIR)
plt.close(fig)

# --- The ECDF ---------------------------------------------------------------------------------

for limit in [50, 100, 250, 1000, 5000]:
    at_most = 0
    for value in latency:
        if value <= limit:
            at_most += 1
    print(f"{at_most / len(latency):>6.1%} of the requests took {limit:,} ms or less")

# Every limit at once: sort, and the row number is the count
ordered = np.sort(latency)
share = np.arange(1, len(ordered) + 1) / len(ordered)
show("Share at or under 250 ms, from the sorted column", f"{share[np.searchsorted(ordered, 250, side='right') - 1]:.1%}")
show("Requests slower than 1 s", ((latency > 1000).sum(), f"{(latency > 1000).mean():.1%}"))

fig, ax = plt.subplots()
ax.plot(ordered, share)
ax.set_xscale("log")
ax.set_xticks([10, 100, 1000, 10_000])
ax.xaxis.set_major_formatter(ms)
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.set_title("Share of requests that took this long or less")
ax.set_xlabel("Latency")
for q in [0.5, 0.95, 0.99]:
    x = np.percentile(latency, 100 * q)
    ax.plot([x], [q], "o", color=HIGHLIGHT)
    ax.annotate(f"{q:.0%}: {x:,.0f} ms", xy=(x, q), xytext=(12, -22 if q == 0.95 else -6),
                textcoords="offset points", color=HIGHLIGHT, va="center")
save_for_book(fig, "distributions-ecdf", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Two populations in one column ---------------------------------------------------------

show("Cache hits and misses", requests.groupby("cache_hit")["latency_ms"].agg(
    requests="size", mean="mean", median="median", minimum="min", maximum="max").round(1))
hits = latency[requests["cache_hit"]]
misses = latency[~requests["cache_hit"]]
show("Share of cache hits", f"{len(hits) / len(latency):.1%}")
show("Slowest hit, and misses that were faster than it", (hits.max(), (misses < hits.max()).sum()))
show("Fastest miss", misses.min())
show("Hits and misses within 20% of the overall mean",
     (((hits > 0.8 * mean) & (hits < 1.2 * mean)).sum(), ((misses > 0.8 * mean) & (misses < 1.2 * mean)).sum()))

what_if = 0.6 * hits.mean() + 0.4 * misses.mean()
show("The mean if 60% of the requests were hits and no request changed its speed", round(what_if, 1))
show("Each bin of the log histogram is wider than the one before it by", f"{edges[1] / edges[0] - 1:.0%}")

fig, ax = plt.subplots()
ax.hist(hits, bins=edges, color=SERIES[0], alpha=0.85, label="cache hit")
ax.hist(misses, bins=edges, color=SERIES[1], alpha=0.85, label="cache miss")
ax.set_xscale("log")
ax.set_xticks([10, 100, 1000, 10_000])
ax.xaxis.set_major_formatter(ms)
ax.set_title("The same histogram, split by the cache")
ax.set_xlabel("Latency")
ax.legend(frameon=False)
save_for_book(fig, "distributions-hits-and-misses", images_dir=IMAGES_DIR)
plt.close(fig)

# --- Percentiles -----------------------------------------------------------------------------


def percentile(values, q):
    """The smallest value that at least q% of the values don't exceed."""
    ordered = sorted(values)
    rank = int(np.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


rows = []
for q in [50, 90, 95, 99, 99.9]:
    rows.append({"percentile": f"p{q:g}", "loop": percentile(latency, q),
                 "np.percentile": round(np.percentile(latency, q), 1),
                 "requests above": int((latency > percentile(latency, q)).sum())})
show("Percentiles of the week", pd.DataFrame(rows).set_index("percentile"))

# How many requests stand behind an hourly p99
per_hour = requests.groupby(["host", requests["time"].dt.floor("h")]).size()
show("Requests per host and hour (median)", per_hour.groupby("host").median())
show("Hours of checkout-4 with fewer than 100 requests", ((per_hour["checkout-4"] < 100).sum(), len(per_hour["checkout-4"])))

rng = np.random.default_rng(2)
values = latency.to_numpy()
p99_of_200 = []
for _ in range(1000):
    sample = rng.choice(values, size=200, replace=False)
    p99_of_200.append(percentile(sample, 99))
show("p99 of 200 random requests, 1,000 times: 5th percentile, median, 95th percentile, maximum",
     (np.percentile(p99_of_200, 5), np.median(p99_of_200), np.percentile(p99_of_200, 95), max(p99_of_200)))
show("The week's p99", percentile(latency, 99))

# --- Spread ---------------------------------------------------------------------------------

sd = latency.std()
show("Mean and standard deviation", (round(mean, 1), round(sd, 1)))
show("Mean minus and plus three standard deviations", (round(mean - 3 * sd), round(mean + 3 * sd)))
show("mean - 3 * sd, mean + 3 * sd", (round(mean - 3 * sd, 2), round(mean + 3 * sd, 2)))
show("sd / mean", round(sd / mean, 2))
squares = (latency - mean) ** 2
show("Requests of 15 s or more, and their share of the squared distances",
     ((latency >= 15_000).sum(), f"{squares[latency >= 15_000].sum() / squares.sum():.1%}"))
show("Requests above mean + 3 sd", ((latency > mean + 3 * sd).sum(), f"{(latency > mean + 3 * sd).mean():.2%}"))
show("Requests a bell curve would put there", round(len(latency) * 0.00135))
show("Requests within one sd of the mean", f"{((latency > mean - sd) & (latency < mean + sd)).mean():.1%}")


def spread(values):
    p25, p50, p75 = np.percentile(values, [25, 50, 75])
    return {"mean": np.mean(values), "sd": np.std(values, ddof=1), "median": p50, "p25": p25, "p75": p75,
            "IQR": p75 - p25, "MAD": np.median(np.abs(values - p50))}


show("Spread of the whole column, the hits and the misses",
     pd.DataFrame({"all": spread(latency), "hits": spread(hits), "misses": spread(misses)}).round(1))
hit_mean, hit_sd = hits.mean(), hits.std()
show("Hits beyond three sd of the hits' mean",
     (((hits > hit_mean + 3 * hit_sd) | (hits < hit_mean - 3 * hit_sd)).sum(),
      f"{((hits > hit_mean + 3 * hit_sd) | (hits < hit_mean - 3 * hit_sd)).mean():.2%}"))

# --- The mean and the maximum keep moving --------------------------------------------------

BATCH = 500
rng = np.random.default_rng(3)
shuffled = rng.permutation(values)

running = []
for end in list(range(BATCH, len(shuffled), BATCH)) + [len(shuffled)]:
    seen = shuffled[:end]
    running.append({"requests": end, "mean": seen.mean(), "median": np.median(seen), "max": seen.max()})
running = pd.DataFrame(running).set_index("requests")
show("One shuffle, every 4,000 requests", running[running.index % 4000 == 0].round(1))
show("Range of the running mean after the first 5,000 requests",
     (running.loc[5000:, "mean"].min().round(1), running.loc[5000:, "mean"].max().round(1)))
show("Range of the running median after the first 5,000 requests",
     (running.loc[5000:, "median"].min(), running.loc[5000:, "median"].max()))

slowest_1_percent = np.sort(values)[-229:]
show("Share of the total time taken by the slowest 229 requests (1%)", f"{slowest_1_percent.sum() / values.sum():.1%}")

# Five shuffles for the chart
fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4))
ends = np.array(list(range(BATCH, len(values), BATCH)) + [len(values)])
at_2000 = {"mean": [], "median": [], "max": []}
for shuffle in range(5):
    order = rng.permutation(values) if shuffle else shuffled
    lines = {"mean": [order[:end].mean() for end in ends],
             "median": [np.median(order[:end]) for end in ends],
             "max": [order[:end].max() / 1000 for end in ends]}
    for ax, name in zip(axes, lines):
        ax.plot(ends, lines[name], color=SERIES[shuffle], linewidth=1.4)
        at_2000[name].append(lines[name][2000 // BATCH - 1])
for ax, title in zip(axes, ["Mean (ms)", "Median (ms)", "Maximum (s)"]):
    ax.set_title(title, fontsize=12)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 10_000, 20_000])
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
axes[1].set_xlabel("Requests seen so far")
fig.tight_layout()
save_for_book(fig, "distributions-running-mean-median-max", images_dir=IMAGES_DIR)
plt.close(fig)
show("Five shuffles after 2,000 requests", pd.DataFrame(at_2000).round(1))
show("Lowest and highest running mean in the chart", (round(min(l.get_ydata().min() for l in axes[0].lines), 1),
                                                      round(max(l.get_ydata().max() for l in axes[0].lines), 1)))
show("Maximum after the first batch, per shuffle (s)", [round(l.get_ydata()[0], 1) for l in axes[2].lines])

# --- The outlier is the incident ------------------------------------------------------------

slowest = requests.sort_values("latency_ms", ascending=False).head(50)
show("The 50 slowest requests by hour", slowest["time"].dt.floor("h").value_counts().head(5))
show("The slowest request outside that hour", slowest[slowest["time"].dt.floor("h") != pd.Timestamp("2026-11-06 21:00")]["latency_ms"].max())
friday = requests[(requests["time"] >= "2026-11-06 21:00") & (requests["time"] < "2026-11-06 22:00")]
show("Friday from 21:00 to 22:00, by ten minutes", friday.groupby(friday["time"].dt.floor("10min")).agg(
    requests=("latency_ms", "size"), median=("latency_ms", "median"), slower_than_5_s=("latency_ms", lambda x: (x > 5000).sum()),
    status_504=("status", lambda x: (x == 504).sum())))
window = (requests["time"] >= "2026-11-06 21:10") & (requests["time"] < "2026-11-06 21:40")
show("Requests and misses from 21:10 to 21:40", (window.sum(), (window & ~requests["cache_hit"]).sum()))
show("Slower than 5 s among those misses", (latency[window & ~requests["cache_hit"]] > 5000).sum())
show("The week's mean with and without those misses",
     (round(latency.mean(), 1), round(latency[~(window & ~requests["cache_hit"])].mean(), 1)))
show("Share of the week's total time taken by those misses",
     f"{latency[window & ~requests['cache_hit']].sum() / latency.sum():.1%}")
show("504s in the week and in the window", ((requests["status"] == 504).sum(), (requests.loc[window, "status"] == 504).sum()))
show("Share of 504s in the week", f"{(requests['status'] == 504).mean():.2%}")
show("Statuses", requests["status"].value_counts())
outside = latency[(latency > mean + 3 * sd) & ~window]
show("Requests above mean + 3 sd outside the window: count, fastest, slowest", (len(outside), outside.min(), outside.max()))
show("Days on which they happened", requests.loc[outside.index, "time"].dt.day_name().value_counts())
show("Cache hits in the window", (window & requests["cache_hit"]).sum())

# --- When the mean is the right number ---------------------------------------------------

total_ms = latency.sum()
show("Total time spent answering, in minutes", round(total_ms / 60_000, 1))
show("Mean times the number of requests, in minutes", round(mean * len(latency) / 60_000, 1))
show("latency.sum() / 60_000, mean * len(latency) / 60_000, latency.median() * len(latency) / 60_000",
     (round(latency.sum() / 60_000, 2), round(mean * len(latency) / 60_000, 2),
      round(latency.median() * len(latency) / 60_000, 2)))
show("Median times the number of requests, in minutes", round(latency.median() * len(latency) / 60_000, 1))

# --- Means of means, percentiles of percentiles ------------------------------------------

by_host = requests.groupby("host")["latency_ms"].agg(
    requests="size", mean="mean", p99=lambda x: np.percentile(x, 99))
show("By host", by_host.round(1))

total, weighted = 0, 0.0
for host, row in by_host.iterrows():
    total += row["requests"]
    weighted += row["requests"] * row["mean"]
show("Mean of the four means", round(by_host["mean"].mean(), 1))
show("Weighted mean of the four means", round(weighted / total, 1))
show("Mean of all requests", round(mean, 1))
show("Mean of the four p99s", round(by_host["p99"].mean(), 1))
show("Weighted mean of the four p99s", round((by_host["p99"] * by_host["requests"]).sum() / by_host["requests"].sum(), 1))
show("p99 of all requests", round(np.percentile(latency, 99), 1))
show("Share of the requests and of the vote of checkout-4", (f"{by_host.loc['checkout-4', 'requests'] / total:.1%}", "25%"))

hourly = requests.groupby(requests["time"].dt.floor("h"))["latency_ms"].agg(
    requests="size", p99=lambda x: np.percentile(x, 99), median="median")
show("Hours in the week", len(hourly))
show("Mean of the hourly p99s", round(hourly["p99"].mean(), 1))
show("Median of the hourly p99s", round(hourly["p99"].median(), 1))
show("Mean of the hourly medians", round(hourly["median"].mean(), 1))

# Percentiles from buckets, the way a metrics system stores latencies
BUCKETS = [5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10_000, np.inf]  # Upper bounds, ms
in_bucket = [0] * len(BUCKETS)
for value in latency:
    for i, upper in enumerate(BUCKETS):
        if value <= upper:
            in_bucket[i] += 1
            break
show("Requests per bucket", dict(zip(BUCKETS, in_bucket)))


def bucket_percentile(q, buckets=BUCKETS, counts=in_bucket):
    """Finds the bucket that holds the percentile and draws a straight line through it."""
    target = q / 100 * sum(counts)
    seen = 0
    for i, count in enumerate(counts):
        if seen + count >= target:
            lower = buckets[i - 1] if i else 0
            return lower + (buckets[i] - lower) * (target - seen) / count
        seen += count


show("Median and p99 from the buckets", (round(bucket_percentile(50), 1), round(bucket_percentile(99), 1)))
show("The bucket p99 against the real one", f"{bucket_percentile(99) / np.percentile(latency, 99) - 1:+.0%}")
show("Requests between 1,000 ms and 2,500 ms: all, and those under 1,750 ms",
     (((latency > 1000) & (latency <= 2500)).sum(), ((latency > 1000) & (latency <= 1750)).sum()))
show("Median and p99 from the rows", (np.percentile(latency, 50), round(np.percentile(latency, 99), 1)))

# --- Fan-out --------------------------------------------------------------------------------

rng = np.random.default_rng(4)
p99 = np.percentile(latency, 99)
PAGES, CALLS = 10_000, 20
slow_pages = 0
for _ in range(PAGES):
    calls = rng.choice(values, size=CALLS)
    if calls.max() > p99:
        slow_pages += 1
show("Pages of 20 calls that met a call slower than the p99", f"{slow_pages / PAGES:.1%}")
show("1 - 0.99 ** 20", f"{1 - 0.99 ** 20:.1%}")
show("1 - 0.99 ** 5", f"{1 - 0.99 ** 5:.1%}")

# --- Checks behind single sentences --------------------------------------------------------

busiest = requests["user"].value_counts().head(5)
show("The five accounts with the most requests, and their share", (busiest.to_dict(), f"{busiest.sum() / len(requests):.1%}"))
show("The sixth account", requests["user"].value_counts().iloc[5])
others = latency[~requests["user"].isin(busiest.index)]
rate = (others > p99).mean()
show("Requests of everybody else beyond the p99", ((others > p99).sum(), len(others), f"{rate:.2%}"))
show("Checkouts of five such requests that meet one", f"{1 - (1 - rate) ** 5:.1%}")
show("Cache hits among the five accounts and among everybody else",
     (f"{requests.loc[requests['user'].isin(busiest.index), 'cache_hit'].mean():.1%}",
      f"{requests.loc[~requests['user'].isin(busiest.index), 'cache_hit'].mean():.1%}"))
show("Plain mean of 92.5, 37 and 0.3", round(np.mean([92.5, 37, 0.3]), 2))

# --- Who sent the requests? -----------------------------------------------------------------

per_account = requests.groupby("user").size().sort_values(ascending=False)
show("Accounts, the median number of requests per account, and the six largest counts",
     (len(per_account), per_account.median(), per_account.head(6).to_list()))

scripted = per_account.index[:5]
is_script = requests["user"].isin(scripted)
show("Requests of the five accounts and their share", (is_script.sum(), f"{is_script.mean():.1%}"))

first_script = requests.loc[requests["user"] == scripted[0], "time"]
show("The largest account: first and last time of day, weekdays, median minutes between requests",
     (first_script.dt.time.min(), first_script.dt.time.max(), first_script.dt.day_name().unique().tolist(),
      round(first_script.diff().dt.total_seconds().median() / 60, 1)))

rows = []
for name, part in [("all requests", requests), ("the five accounts", requests[is_script]),
                   ("everybody else", requests[~is_script])]:
    part_latency = part["latency_ms"]
    rows.append({"requests": name, "count": len(part), "hit_share": round(part["cache_hit"].mean(), 3),
                 "median": round(part_latency.median(), 1), "p95": round(np.percentile(part_latency, 95), 1),
                 "over_1_s": (part_latency > 1000).sum(), "share_over_1_s": round((part_latency > 1000).mean(), 3)})
show("With and without the five accounts", pd.DataFrame(rows).to_markdown(index=False))

# --- The heavy tail without the incident ---------------------------------------------------

in_incident = ((requests["time"] >= "2026-11-06 21:10") & (requests["time"] < "2026-11-06 21:40")
               & (latency > 5000))
calm = latency[~in_incident]


def share_of_slowest_percent(column):
    ordered = np.sort(column.to_numpy())
    count = round(len(ordered) * 0.01)
    return ordered[-count:].sum() / ordered.sum()


show("Incident requests, and the standard deviation with and without them",
     (in_incident.sum(), round(latency.std(), 1), round(calm.std(), 1)))
show("Share of the total time in the slowest 1%, with and without them",
     (f"{share_of_slowest_percent(latency):.1%}", f"{share_of_slowest_percent(calm):.1%}"))
