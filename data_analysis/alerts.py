"""The code of the chapter "Should this page someone?" (#alerts), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/alerts.py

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


# --- The data

metrics = shop_data.load_api_metrics()
incidents = shop_data.load_incident_log()
repairs = shop_data.load_repairs()
show("Metrics: rows and first rows", (len(metrics), metrics.head(3)))
show("The incident log", incidents)
show("The controller's repairs", repairs)

metrics["error_rate"] = metrics["errors"] / metrics["requests"]
metrics["last_week"] = metrics["requests"].shift(7 * 24 * 60)        # The same minute, seven days earlier
month = metrics[metrics["minute"] >= "2026-11-23"].reset_index(drop=True)
show("Minutes replayed, and days", (len(month), len(month) / 1440))
show("Requests, errors and the error rate of the three weeks",
     (month["requests"].sum(), month["errors"].sum(), month["errors"].sum() / month["requests"].sum()))


# --- Replaying a rule

def replay(bad, wait=1):
    """The minutes at which a rule pages: `bad` has just been true for `wait` minutes in a row."""
    pages, run = [], 0
    for i, is_bad in enumerate(bad):
        run = run + 1 if is_bad else 0
        if run == wait:
            pages.append(month["minute"][i])
    return pages


def cause(page):
    """What was going on when the page went out."""
    for incident in incidents.itertuples():
        if incident.start <= page < incident.end:
            return incident.what
    for repair in repairs.itertuples():
        if repair.repaired_at - pd.Timedelta(minutes=3) <= page <= repair.repaired_at + pd.Timedelta(minutes=1):
            return "repaired by itself"
    return "nothing"


def score(pages):
    """Pages by cause, and the minutes until the first page of every incident."""
    causes = pd.Series([cause(page) for page in pages], dtype=object)
    row = {"pages": len(pages), "per week": len(pages) / 3,
           "incident": (~causes.isin(["nothing", "repaired by itself"])).sum(),
           "repaired by itself": (causes == "repaired by itself").sum(), "nothing": (causes == "nothing").sum()}
    for incident in incidents.itertuples():
        first = [page for page in pages if incident.start <= page < incident.end]
        row[incident.what] = (first[0] - incident.start).total_seconds() / 60 + 1 if first else np.nan
    return row


# --- The rule that woke the engineer: more than 1% errors in a minute

over = (month["error_rate"] > 0.01).to_numpy()
pages = replay(over)
show("Error rate over 1% in one minute", score(pages))
at_night = pd.Series([page.date() for page in pages if page.hour < 6 and cause(page) == "nothing"]).value_counts()
show("Pages for nothing: all, and those between midnight and 6 AM",
     (sum(cause(page) == "nothing" for page in pages), sum(cause(page) == "nothing" and page.hour < 6 for page in pages)))
show("Pages for nothing between midnight and 6 AM: nights with any, median per night, most in one night",
     (len(at_night), at_night.median(), at_night.max()))

quiet = pd.Series([cause(minute) == "nothing" for minute in month["minute"]])
show("Quiet minutes, and the share of them over 1%", (quiet.sum(), over[quiet].mean()))
show("That share times the minutes of a day", over[quiet].mean() * 1440)
show("A rule that is wrong 1% of the time, every minute, per day", 0.01 * 1440)
hours = month["minute"].dt.hour
by_part = pd.DataFrame({
    "requests per minute": [month.loc[quiet & (hours < 6), "requests"].median(),
                            month.loc[quiet & (hours >= 18), "requests"].median()],
    "errors per minute": [month.loc[quiet & (hours < 6), "errors"].mean(), month.loc[quiet & (hours >= 18), "errors"].mean()],
    "share of minutes over 1%": [over[quiet & (hours < 6)].mean(), over[quiet & (hours >= 18)].mean()],
}, index=["midnight to 6 AM", "6 PM to midnight"])
show("Quiet minutes by part of the day", by_part.round(4))
show("Errors that put a night minute over 1%", np.floor(0.01 * month.loc[quiet & (hours < 6), "requests"].median()) + 1)
show("Share of the pages that had an incident behind them", score(pages)["incident"] / len(pages))

fig, ax = plt.subplots(figsize=(9, 4.5))
shown = month[(month["minute"] >= "2026-12-04 00:00") & (month["minute"] < "2026-12-04 06:00")]
ax.scatter(shown["minute"], 100 * shown["error_rate"], s=6, color=SERIES[0])
ax.axhline(1, color=HIGHLIGHT, linewidth=1)
ax.set_yscale("symlog", linthresh=2)
ax.set_ylim(-0.15, 70)
ax.set_yticks([0, 1, 2, 10, 50])
ax.set_yticklabels(["0%", "1%", "2%", "10%", "50%"])
ax.set_ylabel("Failed requests in the minute")
ax.set_xlabel("December 4, midnight to 6 AM")
fig.autofmt_xdate()
fig.tight_layout()
save_for_book(fig, "alerts-one-night", images_dir=IMAGES_DIR)
show("The night of December 4: minutes over 1% outside the incident",
     ((shown["error_rate"] > 0.01) & ~shown["minute"].between("2026-12-04 03:10", "2026-12-04 03:39")).sum())

# --- Waiting for the second bad minute

rows = []
for wait in [1, 2, 3, 5, 10]:
    rows.append({"minutes in a row": wait, **score(replay(over, wait))})
waiting = pd.DataFrame(rows).set_index("minutes in a row").drop(columns="traffic drop")
show("Error rate over 1%, by the minutes it has to last", waiting.round(1))
show("The most repairs in any six hours",
     max(((repairs["repaired_at"] > at - pd.Timedelta(hours=6)) & (repairs["repaired_at"] <= at)).sum()
         for at in repairs["repaired_at"]))

# --- Traffic: compare with the same minute last week

floor = (month["requests"] < 1000).to_numpy()
show("Fewer than 1,000 requests in a minute", score(replay(floor, 3)))
show("Nights (of 21) with a page from that rule",
     len({page.date() for page in replay(floor, 3)}))

month["ratio"] = month["requests"] / month["last_week"]
month["difference"] = (month["requests"] - month["last_week"]) / 60       # Requests per second
show("Requests per second at 4 AM and at 8:30 PM, median",
     (month.loc[(hours == 4), "requests"].median() / 60,
      month.loc[(hours == 20) & (month["minute"].dt.minute == 30), "requests"].median() / 60))
show("20 requests per second fewer than last week, for 3 minutes", score(replay((month["difference"] < -20).to_numpy(), 3)))
show("Share of the minutes in which last week's load was under 20 requests per second", (month["last_week"] / 60 < 20).mean())
show("The difference during the traffic drop, median",
     month.loc[month["minute"].between("2026-12-02 11:30", "2026-12-02 11:54"), "difference"].median())
show("30% fewer than last week, for 3 minutes", score(replay((month["ratio"] < 0.7).to_numpy(), 3)))

# --- Where to put the threshold: three sigma, and the median with the MAD

log_ratio = np.log(month["ratio"])
mean, sigma = log_ratio.mean(), log_ratio.std()
show("Log ratio: mean and standard deviation", (mean, sigma))
show("Share of the minutes more than three sigma from the mean (0.27% under a bell curve)",
     ((log_ratio - mean).abs() > 3 * sigma).mean())
sigma_threshold = np.exp(mean - 3 * sigma)
show("Three-sigma threshold for the ratio", sigma_threshold)

median = log_ratio.median()
mad = (log_ratio - median).abs().median()
show("Log ratio: median, MAD, and MAD times 1.4826", (median, mad, 1.4826 * mad))
mad_threshold = np.exp(median - 3 * 1.4826 * mad)
show("Median-and-MAD threshold for the ratio", mad_threshold)

sigma_pages = replay((month["ratio"] < sigma_threshold).to_numpy(), 3)
mad_pages = replay((month["ratio"] < mad_threshold).to_numpy(), 3)
show("Ratio under the three-sigma threshold, for 3 minutes", score(sigma_pages))
show("Its pages", [str(page) for page in sigma_pages])
show("Ratio under the median-and-MAD threshold, for 3 minutes", score(mad_pages))
show("Its pages", [str(page) for page in mad_pages])
show("The ratio during the traffic drop, median",
     month.loc[month["minute"].between("2026-12-02 11:30", "2026-12-02 11:54"), "ratio"].median())

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
shown = month[(month["minute"] >= "2026-12-02 09:00") & (month["minute"] < "2026-12-02 14:00")]
axes[0].plot(shown["minute"], shown["last_week"] / 60, color=MUTED, label="The same minute last week")
axes[0].plot(shown["minute"], shown["requests"] / 60, color=SERIES[0], label="December 2")
axes[0].set_ylabel("Requests per second")
axes[0].legend()
axes[1].plot(shown["minute"], shown["ratio"], color=SERIES[0])
axes[1].axhline(mad_threshold, color=HIGHLIGHT, linewidth=1)
axes[1].text(shown["minute"].iloc[0], mad_threshold - 0.06, f"Median and MAD: {mad_threshold:.2f}", color=HIGHLIGHT)
axes[1].axhline(sigma_threshold, color=MUTED, linewidth=1, linestyle="--")
axes[1].text(shown["minute"].iloc[0], sigma_threshold - 0.06, f"Three sigma: {sigma_threshold:.2f}", color=MUTED)
axes[1].set_ylabel("This week divided by last week")
axes[1].set_ylim(0.4, 1.3)
fig.autofmt_xdate()
fig.tight_layout()
save_for_book(fig, "alerts-traffic-drop", images_dir=IMAGES_DIR)

# --- What the users lost

usual = month.loc[quiet, "errors"].sum() / month.loc[quiet, "requests"].sum()
show("Error rate of the quiet minutes", usual)
broken = pd.Series(False, index=month.index)
for repair in repairs.itertuples():
    broken |= month["minute"].between(repair.repaired_at - pd.Timedelta(minutes=repair.minutes_broken),
                                      repair.repaired_at - pd.Timedelta(minutes=1))
rows = []
for what, during in [(incident.what, month[(month["minute"] >= incident.start) & (month["minute"] < incident.end)])
                     for incident in incidents.itertuples()] + [("10 repaired routing rules", month[broken])]:
    rows.append({"what": what, "minutes": len(during), "failed requests": during["errors"].sum(),
                 "error rate": during["errors"].sum() / during["requests"].sum(),
                 "more than usual": during["errors"].sum() - usual * during["requests"].sum()})
lost = pd.DataFrame(rows).set_index("what")
show("Failed requests by cause", lost.round({"error rate": 4, "more than usual": 0}))
show("Failed requests of the quiet minutes", month.loc[quiet, "errors"].sum())
BUDGET = 0.005
show("A budget of 0.5% of the three weeks' requests", BUDGET * month["requests"].sum())
show("Share of that budget by cause", (lost["failed requests"] / (BUDGET * month["requests"].sum())).round(3))
show("Burn rate by cause, and the days in which that rate spends a budget of 30 days",
     pd.DataFrame({"burn rate": lost["error rate"] / BUDGET, "days": 30 * BUDGET / lost["error rate"]}).round(1))
show("200 metrics with one false page a month each, per day", 200 / 30)

# --- The rules side by side

rules = {
    "errors over 1%, one minute": replay(over, 1),
    "errors over 1%, three minutes": replay(over, 3),
    "errors over 1%, five minutes": replay(over, 5),
    "under 1,000 requests, three minutes": replay(floor, 3),
    "30% under last week, three minutes": replay((month["ratio"] < 0.7).to_numpy(), 3),
    "under the MAD threshold, three minutes": mad_pages,
}
show("The rules side by side", pd.DataFrame({name: score(pages) for name, pages in rules.items()}).T.round(1))
