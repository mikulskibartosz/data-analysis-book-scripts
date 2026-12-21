"""The code of the chapter "What did the load test measure?" (#load-tests), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/load_tests.py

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


def p99(values):
    return np.percentile(values, 99)


def by_step(requests):
    """One row per load step: requests, the share that failed, the median, and the 99th percentile."""
    table = requests.groupby("step").agg(requests=("latency_ms", "size"), median=("latency_ms", "median"),
                                         p99=("latency_ms", p99), slowest=("latency_ms", "max"))
    table.insert(1, "failed", requests.groupby("step")["status"].apply(lambda status: (status != 200).mean()))
    return table


# --- The report's number --------------------------------------------------------------------

report = shop_data.load_load_test_report()
show("report.head()", report.head(3))
show("Rows, users, seconds", (len(report), report["user"].nunique(), report["sent"].max()))
show("The report's test by step", by_step(report).round({"failed": 3, "median": 1, "p99": 1}))
last_step = report[report["step"] == 500]
show("p99 of the last step, and of the whole test", (p99(last_step["latency_ms"]), p99(report["latency_ms"])))
show("Status codes", report["status"].value_counts())

# --- What was sent ----------------------------------------------------------------------------

per_second = last_step.groupby(last_step["sent"].astype(int)).size().reindex(range(240, 300), fill_value=0)
show("Requests sent in each second from 268 to 279", per_second.loc[268:279].to_frame("sent").T)
show("Sent in the last step, planned, missing", (len(last_step), 500 * 60, 500 * 60 - len(last_step)))
show("Requests of the last step that took more than a second", (last_step["latency_ms"] > 1000).sum())
slow = last_step[last_step["latency_ms"] > 1000]
show("Those requests: users, first and last send time, shortest and longest latency",
     (slow["user"].nunique(), slow["sent"].min(), slow["sent"].max(), slow["latency_ms"].min(), slow["latency_ms"].max()))
show("Share of the last step's requests that took more than a second", (last_step["latency_ms"] > 1000).mean())
one_user = report[(report["user"] == 7) & (report["sent"] > 271) & (report["sent"] < 277.5)]
show("User 7 around second 272", one_user)

# --- The requests that were never sent ------------------------------------------------------

open_loop = shop_data.load_load_test()
show("open_loop.head()", open_loop.head(3))
open_last = open_loop[open_loop["step"] == 500]
open_per_second = open_last.groupby(open_last["sent"].astype(int)).size()
show("Fixed schedule: requests sent in each second from 268 to 279", open_per_second.loc[268:279].to_frame("sent").T)
show("Fixed schedule, last step: requests, p99, requests over a second, their share",
     (len(open_last), p99(open_last["latency_ms"]), (open_last["latency_ms"] > 1000).sum(), (open_last["latency_ms"] > 1000).mean()))
show("Fixed schedule, last step: median and p99 without the seconds 272 to 281",
     (open_last.loc[(open_last["sent"] < 272) | (open_last["sent"] >= 281), "latency_ms"].median(),
      p99(open_last.loc[(open_last["sent"] < 272) | (open_last["sent"] >= 281), "latency_ms"])))
after = open_last[(open_last["sent"] >= 276)]
show("Fixed schedule: the first second after 276 in which the median is back under 100 ms",
     int(after.groupby(after["sent"].astype(int))["latency_ms"].median().lt(100).idxmax()))

# The correction: give every virtual user the requests it should have sent while it was waiting
INTERVAL = 100 / 500                       # 100 users, 500 requests per second: one request per user every 0.2 s
filled = []
for user, own in last_step.groupby("user"):
    for sent, latency in zip(own["sent"].to_numpy(), own["latency_ms"].to_numpy()):
        filled.append(latency)
        answered = sent + latency / 1000
        due = sent + INTERVAL
        while due < answered:                              # A request that was due before the answer came
            filled.append(1000 * (answered - due))         # It would have waited from its due time
            due += INTERVAL
filled = np.array(filled)
show("Corrected log: rows, rows added, p99", (len(filled), len(filled) - len(last_step), p99(filled)))
show("Corrected log: requests over a second, their share", ((filled > 1000).sum(), (filled > 1000).mean()))

for name, table in [("closed", last_step), ("open", open_last)]:
    show(f"Requests sent in seconds 265 to 284, {name}", ((table["sent"] >= 265) & (table["sent"] < 285)).sum())
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
window = (265, 285)
for ax, (name, table) in zip(axes, [("Waits for each response", last_step), ("Sends on a fixed schedule", open_last)]):
    shown = table[(table["sent"] >= window[0]) & (table["sent"] < window[1])]
    answered, failed = shown[shown["status"] == 200], shown[shown["status"] != 200]
    ax.scatter(answered["sent"], answered["latency_ms"] / 1000, s=3, color=SERIES[0], label="Answered")
    ax.scatter(failed["sent"], failed["latency_ms"] / 1000, s=3, color=SERIES[1], label="Rejected (503)")
    ax.axvspan(272, 276, color=MUTED, alpha=0.15)
    ax.set_title(f"{name}: {len(shown):,} requests in these 20 seconds", fontsize=12)
    ax.set_ylabel("Latency (s)")
axes[1].legend(markerscale=4)
axes[-1].set_xlabel("Second of the test at which the request was sent")
fig.tight_layout()
save_for_book(fig, "load-tests-two-generators", images_dir=IMAGES_DIR)

# --- Steps ------------------------------------------------------------------------------------

show("Fixed schedule: the test by step", by_step(open_loop).round({"failed": 3, "median": 1, "p99": 1}))
show("Fixed schedule: p99 of the whole test", p99(open_loop["latency_ms"]))
first = open_loop[open_loop["step"] == 100]
show("First step: p99 of the first 10 seconds, of the other 50, requests in each",
     (p99(first.loc[first["sent"] < 10, "latency_ms"]), p99(first.loc[first["sent"] >= 10, "latency_ms"]),
      (first["sent"] < 10).sum(), (first["sent"] >= 10).sum()))
show("First step: median of the first 2 seconds and of the rest",
     (first.loc[first["sent"] < 2, "latency_ms"].median(), first.loc[first["sent"] >= 2, "latency_ms"].median()))

# An interval for a p99: resample whole seconds, because the requests of one second share its fate
rng = np.random.default_rng(71)
rows = []
for step in [100, 300, 500]:
    in_step = open_loop[open_loop["step"] == step]
    seconds = [group["latency_ms"].to_numpy() for _, group in in_step.groupby(in_step["sent"].astype(int))]
    by_requests, by_seconds = np.empty(2000), np.empty(2000)
    values = in_step["latency_ms"].to_numpy()
    for i in range(2000):
        by_requests[i] = p99(rng.choice(values, size=len(values)))
        chosen = rng.integers(0, len(seconds), size=len(seconds))
        by_seconds[i] = p99(np.concatenate([seconds[second] for second in chosen]))
    rows.append({"step": step, "requests": len(values), "over the p99": int(len(values) * 0.01), "p99": p99(values),
                 "requests: low": np.percentile(by_requests, 2.5), "requests: high": np.percentile(by_requests, 97.5),
                 "seconds: low": np.percentile(by_seconds, 2.5), "seconds: high": np.percentile(by_seconds, 97.5)})
show("p99 with two intervals: resampling requests, resampling seconds", pd.DataFrame(rows).set_index("step").round(1))

# --- Errors are data --------------------------------------------------------------------------

show("Fixed schedule, last step: status codes", open_last["status"].value_counts())
rejected = open_last[open_last["status"] == 503]
show("The 503s: first and last send time, shortest and longest latency",
     (rejected["sent"].min(), rejected["sent"].max(), rejected["latency_ms"].min(), rejected["latency_ms"].max()))

real = shop_data.load_load_test_real_dependency()
real_by_step = by_step(real)[["requests", "failed"]].join(by_step(real[real["status"] == 200])[["median", "p99", "slowest"]])
show("Against the provider's test environment: the test by step, latency of the successful requests",
     real_by_step.round({"failed": 3, "median": 1, "p99": 1}))
succeeded = open_last[open_last["status"] == 200]
show("Fixed schedule, last step: p99 of the successful requests", p99(succeeded["latency_ms"]))
real_last, real_400 = real[real["step"] == 500], real[real["step"] == 400]
last_two = by_step(real).loc[[400, 500], ["requests", "failed", "median"]]
last_two["p25"] = [np.percentile(real_400["latency_ms"], 25), np.percentile(real_last["latency_ms"], 25)]
show("The last two steps, with the 25th percentile of all rows", last_two.round({"failed": 3, "median": 1, "p25": 1}))
show("Last step: status codes", real_last["status"].value_counts())
show("Last step: latency of the 503s (median), of the 200s (median)",
     (real_last.loc[real_last["status"] == 503, "latency_ms"].median(), real_last.loc[real_last["status"] == 200, "latency_ms"].median()))
show("Mean latency of all rows at 400 and at 500 per second", (real_400["latency_ms"].mean(), real_last["latency_ms"].mean()))
show("25th percentile of all rows at 400 and at 500 per second",
     (np.percentile(real_400["latency_ms"], 25), np.percentile(real_last["latency_ms"], 25)))
steady = real[real["sent"] % 60 >= 30]                           # The second half of every step
show("Share of 503s in the second half of every step", steady.groupby("step")["status"].apply(lambda s: (s == 503).mean()).round(3))

# --- The mock ---------------------------------------------------------------------------------

answered = (real["sent"] + real["latency_ms"] / 1000).astype(int)
good = real[real["status"] == 200].groupby(answered[real["status"] == 200]).size()
show("Successful responses per second, second half of each step: mean",
     pd.Series({step: good.loc[60 * i + 30: 60 * i + 59].mean() for i, step in enumerate([100, 200, 300, 400, 500])}).round(1))
mock_answered = (open_loop["sent"] + open_loop["latency_ms"] / 1000).astype(int)
mock_good = open_loop[open_loop["status"] == 200].groupby(mock_answered[open_loop["status"] == 200]).size()
show("The same with the mock",
     pd.Series({step: mock_good.loc[60 * i + 30: 60 * i + 59].mean() for i, step in enumerate([100, 200, 300, 400, 500])}).round(1))
show("Median latency by step: mock and provider",
     pd.DataFrame({"mock": open_loop.groupby("step")["latency_ms"].median(), "provider": real.groupby("step")["latency_ms"].median()}).round(1))

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for name, table, color in [("Mocked provider", open_loop, SERIES[0]), ("Provider's test environment", real, SERIES[1])]:
    ok = table[table["status"] == 200]
    second = ok["sent"].astype(int)
    axes[0].plot(ok.groupby(second)["latency_ms"].median() / 1000, color=color, label=name)
    done = (ok["sent"] + ok["latency_ms"] / 1000).astype(int)
    axes[1].plot(ok.groupby(done).size().reindex(range(300), fill_value=0), color=color, label=name)
axes[0].set_ylabel("Median latency of the 200s (s)")
axes[0].set_yscale("log")
axes[0].legend()
axes[1].set_ylabel("Successful responses per second")
axes[1].set_xlabel("Second of the test")
fig.tight_layout()
save_for_book(fig, "load-tests-mock-and-provider", images_dir=IMAGES_DIR)
