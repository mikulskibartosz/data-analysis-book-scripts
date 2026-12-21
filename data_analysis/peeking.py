"""The code of the chapter "Can we stop early?" (#peeking), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/peeking.py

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
NEVER = 999          # The "day of the first order" of a customer who didn't order


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


def lift_and_p(ordered, in_b):
    """The relative lift of group B and the p-value of the chi-square test, customers as rows."""
    a, b = ordered[~in_b], ordered[in_b]
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    return b.mean() / a.mean() - 1, stats.chi2_contingency(table, correction=False).pvalue


def by_customer(sessions, start):
    """One row per customer: the day they first came and the day of their first order (days count from 1)."""
    day = (sessions["time"].dt.normalize() - pd.Timestamp(start)).dt.days + 1
    sessions = sessions.assign(day=day)
    table = sessions.groupby("user").agg(first_seen=("day", "min"))
    table["first_order"] = sessions[sessions["converted"]].groupby("user")["day"].min()
    table["first_order"] = table["first_order"].fillna(NEVER).astype(int)
    return table


def daily_looks(first_seen, first_order, in_b, days):
    """The lift and the p-value at the end of every day, from the customers seen so far."""
    lifts, p_values = np.empty(days), np.empty(days)
    for day in range(1, days + 1):
        seen = first_seen <= day
        ordered = first_order[seen] <= day
        lifts[day - 1], p_values[day - 1] = lift_and_p(ordered, in_b[seen])
    return lifts, p_values


# --- The test, day by day -----------------------------------------------------------------------

test = shop_data.load_experiment()
customers = by_customer(test, "2026-11-12")
customers["variant"] = test.groupby("user")["variant"].first()
show("customers.head()", customers.head())
first_seen = customers["first_seen"].to_numpy()
first_order = customers["first_order"].to_numpy()
in_b = (customers["variant"] == "B").to_numpy()

lifts, p_values = daily_looks(first_seen, first_order, in_b, 14)
days = pd.DataFrame({"day": range(1, 15), "customers": [(first_seen <= d).sum() for d in range(1, 15)],
                     "lift": lifts.round(3), "p": p_values.round(4)}).set_index("day")
show("The test at the end of every day", days)
show("Days with p < 0.05", list(days.index[days["p"] < 0.05]))

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(days.index, 100 * days["lift"], color=SERIES[0], marker="o")
axes[0].axhline(0, color=MUTED, linewidth=1)
axes[0].set_ylabel("Lift so far (%)")
axes[1].plot(days.index, days["p"], color=SERIES[0], marker="o")
axes[1].axhline(0.05, color=HIGHLIGHT, linewidth=1.5, linestyle=":")
axes[1].set_yscale("log")
axes[1].set_ylabel("p-value so far (log scale)")
axes[1].set_xlabel("Day of the test")
axes[1].set_xticks(range(1, 15))
save_for_book(fig, "peeking-the-test-day-by-day", images_dir=IMAGES_DIR)

# --- Peeking at a test where nothing changed --------------------------------------------------

history = shop_data.load_checkout_history()
past = by_customer(history[history["time"] >= "2026-10-26"], "2026-10-26")       # The last two weeks
past_seen, past_order = past["first_seen"].to_numpy(), past["first_order"].to_numpy()
show("Customers of the last two weeks of the history", len(past))

rng = np.random.default_rng(31)
ROUNDS = 2000
stopped_early = 0
significant_at_the_end = 0
smallest_p = np.empty(ROUNDS)
first_win_day, first_win_lift = [], []
for i in range(ROUNDS):
    fake_b = rng.random(len(past)) < 0.5                  # Both groups get the same page
    lifts, p_values = daily_looks(past_seen, past_order, fake_b, 14)
    smallest_p[i] = p_values.min()
    if p_values.min() < 0.05:                             # Somebody looked every day and stopped
        stopped_early += 1
        day = int(np.argmax(p_values < 0.05))
        first_win_day.append(day + 1)
        first_win_lift.append(abs(lifts[day]))
    if p_values[-1] < 0.05:                               # Somebody looked once, on the last day
        significant_at_the_end += 1

show("Two weeks, nothing changed: a winner on some day, a winner on the last day",
     (stopped_early / ROUNDS, significant_at_the_end / ROUNDS))
show("Day of the first 'win': median, share in the first three days, share in the first week",
     (np.median(first_win_day), np.mean(np.array(first_win_day) <= 3), np.mean(np.array(first_win_day) <= 7)))
show("Size of the 'lift' on the day of the first win: median and largest", (np.median(first_win_lift), np.max(first_win_lift)))

# Looks by number: how the false wins grow with the number of looks (every day, every second day, ...)
long_past = by_customer(history, "2026-09-14")                                      # All eight weeks
long_seen, long_order = long_past["first_seen"].to_numpy(), long_past["first_order"].to_numpy()
rng = np.random.default_rng(32)
LONG_ROUNDS = 1000
long_p = np.empty((LONG_ROUNDS, 56))
for i in range(LONG_ROUNDS):
    fake_b = rng.random(len(long_past)) < 0.5
    long_p[i] = daily_looks(long_seen, long_order, fake_b, 56)[1]
show("Eight weeks, nothing changed: a winner on some day, a winner on the last day",
     ((long_p.min(axis=1) < 0.05).mean(), (long_p[:, -1] < 0.05).mean()))
weekly = long_p[:, 6::7]
two_weekly = long_p[:, 13::14]
show("Eight weeks, a look at the end of every week (8 looks)", (weekly.min(axis=1) < 0.05).mean())
show("Eight weeks, a look every two weeks (4 looks)", (two_weekly.min(axis=1) < 0.05).mean())

# --- Paying for the looks -----------------------------------------------------------------------

daily_threshold = np.percentile(smallest_p, 5)
show("Two weeks, 14 looks: the threshold that keeps the false wins at 5%", daily_threshold)
show("Check: false wins with that threshold", (smallest_p < daily_threshold).mean())
show("The real test: days below that threshold", list(days.index[days["p"] < daily_threshold]))
show("The real test: the smallest p and its day", (days["p"].min(), int(days["p"].idxmin())))

show("Eight weeks, 56 looks: the threshold", np.percentile(long_p.min(axis=1), 5))
show("Bonferroni for 4 and for 14 looks", (0.05 / 4, 0.05 / 14))

# The eight-week test counts orders per customer (the plan from "Did the new checkout win?"),
# so its looks compare the mean number of orders with Welch's t-test.
long_user = pd.factorize(history["user"], sort=True)[0]                 # The row of long_past per session
long_day = ((history["time"].dt.normalize() - pd.Timestamp("2026-09-14")).dt.days + 1).to_numpy()
long_converted = history["converted"].to_numpy()


def orders_so_far(kept):
    """One row per customer, one column per day: the number of orders up to the end of that day."""
    cell = long_user[kept] * 56 + long_day[kept] - 1
    return np.bincount(cell, minlength=len(long_past) * 56).reshape(len(long_past), 56).cumsum(axis=1)


def order_looks(orders, first_seen, in_b, days):
    """The lift of the orders per customer and the p-value of Welch's t-test at the end of each given day.
    `orders` has one row per customer and one column per day: the number of orders up to the end of that day."""
    lifts, p_values = np.empty(len(days)), np.empty(len(days))
    for i, day in enumerate(days):
        seen = first_seen <= day
        a, b = orders[seen & ~in_b, day - 1], orders[seen & in_b, day - 1]
        lifts[i] = b.mean() / a.mean() - 1
        p_values[i] = stats.ttest_ind(b, a, equal_var=False).pvalue
    return lifts, p_values


rng = np.random.default_rng(38)
history_orders = orders_so_far(long_converted)
orders_p = np.empty((LONG_ROUNDS * 2, 56))
for i in range(len(orders_p)):
    fake_b = rng.random(len(long_past)) < 0.5
    orders_p[i] = order_looks(history_orders, long_seen, fake_b, range(1, 57))[1]
show("Orders per customer, eight weeks, nothing changed: a winner on some day, on some week's end, at one of four looks, on the last day",
     ((orders_p.min(axis=1) < 0.05).mean(), (orders_p[:, 6::7].min(axis=1) < 0.05).mean(),
      (orders_p[:, 13::14].min(axis=1) < 0.05).mean(), (orders_p[:, -1] < 0.05).mean()))
four_looks_threshold = np.percentile(orders_p[:, 13::14].min(axis=1), 5)
show("Orders per customer, 4 looks: the threshold that keeps the false wins at 5%", four_looks_threshold)
show("The same threshold from the share of customers who order", np.percentile(two_weekly.min(axis=1), 5))

# What the four looks buy when the page is better: the page that is worth acting on, from
# "The same page in a longer test" (7.7% more orders per session). Group B keeps the orders
# of the history, and in group A each order is taken away with a probability of 0.077 / 1.077.
EFFECT = 0.077
LOOK_DAYS = [14, 28, 42, 56]


def four_looks(threshold, rng, rounds=4000):
    """Run the eight-week test `rounds` times. Per test: the week it stopped (0: never), the lift at the stop."""
    weeks, lift_at_stop, final_lift, final_p = [], [], [], []
    for i in range(rounds):
        fake_b = rng.random(len(long_past)) < 0.5
        taken_away = ~fake_b[long_user] & long_converted & (rng.random(len(long_user)) < EFFECT / (1 + EFFECT))
        lifts, p_values = order_looks(orders_so_far(long_converted & ~taken_away), long_seen, fake_b, LOOK_DAYS)
        below = np.flatnonzero((p_values < threshold) & (lifts > 0))
        weeks.append(2 * (below[0] + 1) if len(below) else 0)
        lift_at_stop.append(lifts[below[0]] if len(below) else np.nan)
        final_lift.append(lifts[-1])
        final_p.append(p_values[-1])
    return np.array(weeks), np.array(lift_at_stop), np.array(final_lift), np.array(final_p)


rng = np.random.default_rng(33)
stop_week, stop_lift, final_lift, final_p = four_looks(four_looks_threshold, rng)
show("The page worth acting on, one look after eight weeks: share of tests that find it", (final_p < 0.05).mean())
show("The same, four looks with the stricter threshold: share of tests that find it", (stop_week > 0).mean())
show("Stopped after 2, 4, 6, 8 weeks (share of all tests)", [(stop_week == w).mean() for w in (2, 4, 6, 8)])
show("Average length of the test in weeks (8 when it never stops)", np.where(stop_week > 0, stop_week, 8).mean())
show("Measured lift at the stop, by week of the stop", [(w, np.nanmean(stop_lift[stop_week == w])) for w in (2, 4, 6, 8)])
show("Measured lift after eight weeks, all tests", final_lift.mean())

# The price of one named segment: the main test at half the threshold
rng = np.random.default_rng(33)
half = four_looks_threshold / 2
half_week = four_looks(half, rng)[0]
show("Four looks at half the threshold: the threshold, share of tests that find the page, average weeks",
     (half, (half_week > 0).mean(), np.where(half_week > 0, half_week, 8).mean()))
show("Four looks at half the threshold, nothing changed: false alarms", (orders_p[:, 13::14].min(axis=1) < half).mean())

# --- A stop for harm ------------------------------------------------------------------------------

day_of_session = (test["time"].dt.normalize() - pd.Timestamp("2026-11-12")).dt.days + 1
first_failure = test[test["payment_failed"]].assign(day=day_of_session).groupby("user")["day"].min()
customers["first_failure"] = first_failure
first_failure = customers["first_failure"].fillna(NEVER).astype(int).to_numpy()
rows = []
for day in range(1, 15):
    seen = first_seen <= day
    failed = first_failure[seen] <= day
    a_failed, b_failed = failed[~in_b[seen]], failed[in_b[seen]]
    p = stats.chi2_contingency([[a_failed.sum(), len(a_failed) - a_failed.sum()],
                                [b_failed.sum(), len(b_failed) - b_failed.sum()]], correction=False).pvalue
    rows.append({"day": day, "share A": a_failed.mean(), "share B": b_failed.mean(), "p": p})
failures_by_day = pd.DataFrame(rows).set_index("day")
show("Customers with a failed payment so far, by day", failures_by_day.round(5))
show("First day with p < 0.008 and B worse",
     int(failures_by_day[(failures_by_day["p"] < 0.008) & (failures_by_day["share B"] > failures_by_day["share A"])].index.min()))

# --- The winner's curse -------------------------------------------------------------------------

rng = np.random.default_rng(35)
past_ordered = past_order < NEVER
rate = past_ordered.mean()
measured, won = np.empty(ROUNDS), np.zeros(ROUNDS, dtype=bool)
for i in range(ROUNDS):
    fake_b = rng.random(len(past)) < 0.5
    extra = fake_b & ~past_ordered & (rng.random(len(past)) < 0.05 * rate / (1 - rate))
    measured[i], p = lift_and_p(past_ordered | extra, fake_b)
    won[i] = (p < 0.05) and (measured[i] > 0)
show("Two-week tests of a real lift of 5%: share that win, average measured lift of all, of the winners, of the others",
     (won.mean(), measured.mean(), measured[won].mean(), measured[~won].mean()))
show("Smallest measured lift among the winners", measured[won].min())

fig, ax = plt.subplots(figsize=(9, 4.2))
bins = np.arange(-8, 20.5, 0.75)
ax.hist(100 * measured[~won], bins=bins, color=MUTED, label="Not significant")
ax.hist(100 * measured[won], bins=bins, color=SERIES[0], label="Significant")
ax.axvline(5, color=HIGHLIGHT, linewidth=2)
ax.set_xlabel("Measured lift (%) in 2,000 two-week tests of a real lift of 5%")
ax.set_ylabel("Tests")
ax.legend()
save_for_book(fig, "peeking-winners-curse", images_dir=IMAGES_DIR)
