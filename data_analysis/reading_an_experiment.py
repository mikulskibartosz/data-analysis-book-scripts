"""The code of the chapter "Did the new checkout win?" (#reading-an-experiment), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/reading_an_experiment.py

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


# --- The dashboard ------------------------------------------------------------------------------

test = shop_data.load_experiment()
show("test.head()", test.head())
show("Sessions, customers, first and last session", (len(test), test["user"].nunique(), test["time"].min(), test["time"].max()))

dashboard = test.groupby("variant").agg(sessions=("converted", "size"), orders=("converted", "sum"),
                                        conversion=("converted", "mean"))
show("The dashboard: sessions", dashboard.round(3))
session_table = [[row.orders, row.sessions - row.orders] for row in dashboard.itertuples()]
show("Chi-square on sessions, p", stats.chi2_contingency(session_table, correction=False).pvalue)
show("Session conversion, relative lift", dashboard.loc["B", "conversion"] / dashboard.loc["A", "conversion"] - 1)

# --- One row per customer -----------------------------------------------------------------------

customers = test.groupby("user").agg(variant=("variant", "first"), sessions=("converted", "size"),
                                     orders=("converted", "sum"), ordered=("converted", "max"),
                                     revenue=("order_value", "sum"),
                                     payment_failed=("payment_failed", "max"))
show("customers.head()", customers.head())
show("Variants per customer (must be 1)", test.groupby("user")["variant"].nunique().max())
by_variant = customers.groupby("variant").agg(customers=("ordered", "size"), ordered=("ordered", "sum"),
                                              share_ordering=("ordered", "mean"))
show("Per customer", by_variant.round(4))
show("Ratio check, p", stats.chisquare(by_variant["customers"].to_numpy()).pvalue)
show("Customers with more than one session", f"{(customers['sessions'] > 1).mean():.1%}")

in_b = (customers["variant"] == "B").to_numpy()
ordered = customers["ordered"].to_numpy()
revenue = customers["revenue"].to_numpy()


def lift(values, in_b):
    """The relative lift of group B: its mean divided by the mean of group A, minus 1."""
    return values[in_b].mean() / values[~in_b].mean() - 1


show("Difference in percentage points", 100 * (ordered[in_b].mean() - ordered[~in_b].mean()))
show("Relative lift of the share ordering", lift(ordered, in_b))
show("Relative lift of revenue per customer", lift(revenue, in_b))
show("Revenue per customer", customers.groupby("variant")["revenue"].agg(["mean", "median", "max", "sum"]).round(2))

# --- A split that does nothing ----------------------------------------------------------------

rng = np.random.default_rng(21)
ROUNDS = 10_000
shuffled_order_lifts = np.empty(ROUNDS)
shuffled_revenue_lifts = np.empty(ROUNDS)
for i in range(ROUNDS):
    fake_b = rng.permutation(in_b)                 # Every customer keeps their orders, the label moves
    shuffled_order_lifts[i] = lift(ordered, fake_b)
    shuffled_revenue_lifts[i] = lift(revenue, fake_b)

show("Shuffled lifts of the share ordering, middle 95%", np.percentile(shuffled_order_lifts, [2.5, 97.5]))
show("Shuffled lifts of revenue, middle 95%", np.percentile(shuffled_revenue_lifts, [2.5, 97.5]))
show("Shuffles with an order lift at least as large (both directions), count and p",
     (int((np.abs(shuffled_order_lifts) >= abs(lift(ordered, in_b))).sum()),
      ((np.abs(shuffled_order_lifts) >= abs(lift(ordered, in_b))).sum() + 1) / (ROUNDS + 1)))
show("Shuffles with a revenue lift at least as large (both directions), count and p",
     (int((np.abs(shuffled_revenue_lifts) >= abs(lift(revenue, in_b))).sum()),
      ((np.abs(shuffled_revenue_lifts) >= abs(lift(revenue, in_b))).sum() + 1) / (ROUNDS + 1)))
show("Shuffles with an order lift of 5% or more upward", (shuffled_order_lifts >= 0.05).mean())
show("Shuffles with a revenue lift of 5% or more in either direction", (np.abs(shuffled_revenue_lifts) >= 0.05).mean())

show("Shuffled order lifts, min and max (%)", (100 * shuffled_order_lifts.min(), 100 * shuffled_order_lifts.max()))
show("Shuffled revenue lifts, min and max (%)", (100 * shuffled_revenue_lifts.min(), 100 * shuffled_revenue_lifts.max()))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, lifts, real, name in [(axes[0], shuffled_order_lifts, lift(ordered, in_b), "Share of customers who order"),
                              (axes[1], shuffled_revenue_lifts, lift(revenue, in_b), "Revenue per customer")]:
    ax.hist(100 * lifts, bins=np.arange(-36, 37, 1), color=MUTED)
    ax.axvline(100 * real, color=HIGHLIGHT, linewidth=2)
    ax.set_title(name)
    ax.set_xlabel("Lift of the group labeled B (%)")
    ax.set_xlim(-36, 36)
axes[0].set_ylabel("Shuffles")
save_for_book(fig, "reading-an-experiment-shuffled-lifts", images_dir=IMAGES_DIR)

# --- The interval of the lift -----------------------------------------------------------------


def bootstrap_lifts(values_a, values_b, rng, rounds=10_000):
    """Resample the customers of each group and compute the difference and the lift every time."""
    differences, lifts = np.empty(rounds), np.empty(rounds)
    for i in range(rounds):
        a = values_a[rng.integers(0, len(values_a), len(values_a))]
        b = values_b[rng.integers(0, len(values_b), len(values_b))]
        differences[i] = b.mean() - a.mean()
        lifts[i] = b.mean() / a.mean() - 1
    return differences, lifts


rng = np.random.default_rng(22)
differences, lifts = bootstrap_lifts(ordered[~in_b], ordered[in_b], rng)
show("Share ordering: interval of the difference in points", 100 * np.percentile(differences, [2.5, 97.5]))
show("Share ordering: interval of the lift", np.percentile(lifts, [2.5, 97.5]))
show("Share of resamples with a lift above 0, above 5%, above 8.1%", ((lifts > 0).mean(), (lifts > 0.05).mean(), (lifts > 0.081).mean()))

# The shortcuts
table = [[row.ordered, row.customers - row.ordered] for row in by_variant.itertuples()]
show("Chi-square on customers, p", stats.chi2_contingency(table, correction=False).pvalue)
rate_a, rate_b = by_variant["share_ordering"]
n_a, n_b = by_variant["customers"]
standard_error = np.sqrt(rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b)
show("Formula interval of the difference in points", (100 * (rate_b - rate_a - 1.96 * standard_error), 100 * (rate_b - rate_a + 1.96 * standard_error)))
show("Extra customers who order in two weeks at the measured lift, all customers on B",
     (rate_b - rate_a) * (n_a + n_b))

# Sessions again, with the customer as the unit of the resampling
sessions = customers["sessions"].to_numpy()
orders = customers["orders"].to_numpy()


session_lifts = np.empty(10_000)
for i in range(10_000):
    a = rng.integers(0, n_a, n_a)         # Draw customers of A, with all their sessions
    b = rng.integers(0, n_b, n_b)
    rate_a = orders[~in_b][a].sum() / sessions[~in_b][a].sum()
    rate_b = orders[in_b][b].sum() / sessions[in_b][b].sum()
    session_lifts[i] = rate_b / rate_a - 1
show("Session conversion lift, interval when customers are resampled", np.percentile(session_lifts, [2.5, 97.5]))
show("Share of customer resamples with a session lift at or below 0", (session_lifts <= 0).mean())

# The wrong way, for comparison: sessions resampled as if they were independent
side_rng = np.random.default_rng(24)
rows = test["converted"].to_numpy()
rows_a, rows_b = rows[(test["variant"] == "A").to_numpy()], rows[(test["variant"] == "B").to_numpy()]
row_lifts = np.empty(4000)
for i in range(4000):
    row_lifts[i] = (rows_b[side_rng.integers(0, len(rows_b), len(rows_b))].mean()
                    / rows_a[side_rng.integers(0, len(rows_a), len(rows_a))].mean() - 1)
show("Session conversion lift, interval when sessions are resampled", np.percentile(row_lifts, [2.5, 97.5]))
show("Sessions per customer by variant", customers.groupby("variant")["sessions"].mean())

# --- Revenue ------------------------------------------------------------------------------------

show("Customers with revenue 0", f"{(revenue == 0).mean():.1%}")
top = np.sort(revenue)[::-1]
show("Share of the revenue from the top 1% of customers (count, share)", (len(top) // 100, top[:len(top) // 100].sum() / top.sum()))
show("The five largest customers", customers.nlargest(5, "revenue")[["variant", "sessions", "orders", "revenue"]])
show("Top 1% by variant", customers.nlargest(len(top) // 100, "revenue")["variant"].value_counts())
differences, lifts = bootstrap_lifts(revenue[~in_b], revenue[in_b], rng)
show("Revenue per customer: interval of the difference in EUR", np.percentile(differences, [2.5, 97.5]))
show("Revenue per customer: interval of the lift", np.percentile(lifts, [2.5, 97.5]))
show("Difference in EUR per customer and for all customers of the two weeks, with interval",
     (revenue[in_b].mean() - revenue[~in_b].mean(), (revenue[in_b].mean() - revenue[~in_b].mean()) * len(revenue),
      np.percentile(differences, [2.5, 97.5]) * len(revenue)))
show("Orders per customer who ordered", customers[customers["ordered"]].groupby("variant")["orders"].mean())
welch = stats.ttest_ind(revenue[in_b], revenue[~in_b], equal_var=False)
show("Welch p and its interval of the difference", (welch.pvalue, welch.confidence_interval()))
show("Mann-Whitney p on revenue", stats.mannwhitneyu(revenue[in_b], revenue[~in_b]).pvalue)
cut = top[len(top) // 100]
without = revenue < cut
show("Lift of revenue without the top 1%", lift(revenue[without], in_b[without]))
buyers = customers[customers["ordered"]]
show("Revenue per customer who ordered", buyers.groupby("variant")["revenue"].agg(["mean", "median"]).round(2))
order_rows = test[test["converted"]]
show("Value of one order", order_rows.groupby("variant")["order_value"].agg(["size", "mean", "median"]).round(2))

side_rng = np.random.default_rng(25)
group_a, group_b = customers[~in_b], customers[in_b]
per_buyer, per_order = np.empty(10_000), np.empty(10_000)
for i in range(10_000):
    a = group_a.iloc[side_rng.integers(0, len(group_a), len(group_a))]
    b = group_b.iloc[side_rng.integers(0, len(group_b), len(group_b))]
    per_buyer[i] = b["orders"].sum() / b["ordered"].sum() - a["orders"].sum() / a["ordered"].sum()
    per_order[i] = b["revenue"].sum() / b["orders"].sum() - a["revenue"].sum() / a["orders"].sum()
show("Orders per customer who ordered, B minus A, interval", np.percentile(per_buyer, [2.5, 97.5]))
show("Value of one order, B minus A, interval (EUR)", np.percentile(per_order, [2.5, 97.5]))

fig, ax = plt.subplots(figsize=(9, 4.2))
paying = revenue[revenue > 0]
ax.hist(paying, bins=np.logspace(0.5, 3.7, 50), color=MUTED)
ax.set_xscale("log")
ax.set_xlabel("Revenue of a customer in the two weeks (EUR, log scale), customers with an order")
ax.set_ylabel("Customers")
ax.axvline(cut, color=HIGHLIGHT, linewidth=2)
save_for_book(fig, "reading-an-experiment-revenue-per-customer", images_dir=IMAGES_DIR)
show("Cut of the top 1% (EUR)", cut)

# --- The guardrail ------------------------------------------------------------------------------

failed = customers["payment_failed"].to_numpy()
guard = customers.groupby("variant").agg(customers=("payment_failed", "size"), with_failure=("payment_failed", "sum"),
                                         share=("payment_failed", "mean"))
show("Customers with a failed payment", guard.round(4))
show("Sessions with a failed payment", test.groupby("variant")["payment_failed"].agg(["sum", "mean"]).round(4))
differences, lifts = bootstrap_lifts(failed[~in_b], failed[in_b], rng)
show("Failed payments: interval of the difference in points", 100 * np.percentile(differences, [2.5, 97.5]))
show("Failed payments: lift and its interval", (lift(failed, in_b), np.percentile(lifts, [2.5, 97.5])))
table = [[row.with_failure, row.customers - row.with_failure] for row in guard.itertuples()]
show("Chi-square on failed payments, p", stats.chi2_contingency(table, correction=False).pvalue)
gave_up = test[test["payment_failed"]].groupby("variant")["converted"].agg(["size", "mean"])
show("Sessions with a failed payment: share that still ended in an order", gave_up.round(3))

# --- Week one and week two ----------------------------------------------------------------------

WEEK_TWO = pd.Timestamp("2026-11-19")
rows = []
for name, part in [("week 1", test[test["time"] < WEEK_TWO]), ("week 2", test[test["time"] >= WEEK_TWO])]:
    week = part.groupby("user").agg(variant=("variant", "first"), ordered=("converted", "max"))
    week_b = (week["variant"] == "B").to_numpy()
    week_ordered = week["ordered"].to_numpy()
    _, lifts = bootstrap_lifts(week_ordered[~week_b], week_ordered[week_b], rng)
    low, high = np.percentile(lifts, [2.5, 97.5])
    rows.append({"week": name, "customers A": (~week_b).sum(), "customers B": week_b.sum(),
                 "share A": week_ordered[~week_b].mean(), "share B": week_ordered[week_b].mean(),
                 "lift": lift(week_ordered, week_b), "low": low, "high": high})
weeks = pd.DataFrame(rows).set_index("week")
show("The lift by week", weeks.round(3))

# Is the fall from week 1 to week 2 more than noise? Resample customers and recompute both weeks.
test = test.assign(week_two=test["time"] >= WEEK_TWO)
per_week = test.groupby(["user", "week_two"])["converted"].max().unstack()      # NaN: not seen that week
per_week["variant"] = customers["variant"]
frame_a, frame_b = per_week[per_week["variant"] == "A"], per_week[per_week["variant"] == "B"]
a1, a2 = frame_a[False].to_numpy(dtype=float), frame_a[True].to_numpy(dtype=float)
b1, b2 = frame_b[False].to_numpy(dtype=float), frame_b[True].to_numpy(dtype=float)
falls = np.empty(10_000)
for i in range(10_000):
    a = rng.integers(0, len(a1), len(a1))
    b = rng.integers(0, len(b1), len(b1))
    first = np.nanmean(b1[b]) / np.nanmean(a1[a]) - 1
    second = np.nanmean(b2[b]) / np.nanmean(a2[a]) - 1
    falls[i] = first - second
show("Week 1 lift minus week 2 lift, in points of lift: value and interval",
     (100 * (weeks.loc["week 1", "lift"] - weeks.loc["week 2", "lift"]), 100 * np.percentile(falls, [2.5, 97.5])))

# The same weeks with a novelty effect that I add: 10% of B's customers who came in week 1
# and left without an order now order. Week 2 stays as it was.
novelty_rng = np.random.default_rng(26)
came_and_left = b1 == 0
excited_b1 = b1.copy()
excited_b1[came_and_left & (novelty_rng.random(len(b1)) < 0.10)] = 1
show("Customers of B who came in week 1 and left, and how many of them now order",
     (int(came_and_left.sum()), int(((excited_b1 == 1) & came_and_left).sum())))
show("With added novelty: share of B in week 1, lift of week 1, lift of week 2",
     (np.nanmean(excited_b1), np.nanmean(excited_b1) / np.nanmean(a1) - 1, np.nanmean(b2) / np.nanmean(a2) - 1))
def week_lift(b, a):
    """The lift of one week. NaN marks a customer who didn't come that week and is left out."""
    return np.nanmean(b) / np.nanmean(a) - 1


show("As in the chapter: customers who came and left, customers changed, share of B before and after",
     (int(came_and_left.sum()), int((excited_b1 == 1).sum() - (b1 == 1).sum()), np.nanmean(b1), np.nanmean(excited_b1)))
show("As in the chapter: week one lift measured, week one lift changed, week two lift, fall in points",
     (week_lift(b1, a1), week_lift(excited_b1, a1), week_lift(b2, a2),
      100 * (week_lift(excited_b1, a1) - week_lift(b2, a2)), 100 * (week_lift(b1, a1) - week_lift(b2, a2))))
excited_falls = np.empty(10_000)
for i in range(10_000):
    a = novelty_rng.integers(0, len(a1), len(a1))
    b = novelty_rng.integers(0, len(b1), len(b1))
    first = np.nanmean(excited_b1[b]) / np.nanmean(a1[a]) - 1
    second = np.nanmean(b2[b]) / np.nanmean(a2[a]) - 1
    excited_falls[i] = first - second
show("With added novelty: fall in points of lift and its interval",
     (100 * (np.nanmean(excited_b1) / np.nanmean(a1) - np.nanmean(b2) / np.nanmean(a2)), 100 * np.percentile(excited_falls, [2.5, 97.5])))

# First session of a customer in the test against their later sessions
test = test.sort_values("time")
test["nth"] = test.groupby("user").cumcount()
for name, part in [("first session", test[test["nth"] == 0]), ("later sessions", test[test["nth"] > 0])]:
    rates = part.groupby("variant")["converted"].agg(["size", "mean"])
    show(f"Conversion of the {name}", (rates.round(3).to_dict(), rates.loc["B", "mean"] / rates.loc["A", "mean"] - 1))

daily = test.assign(day=test["time"].dt.normalize()).groupby(["day", "variant"])["converted"].mean().unstack()
show("Lift of the session conversion by day", (daily["B"] / daily["A"] - 1).round(3))

fig, ax = plt.subplots(figsize=(8, 4))
labels = ["Both weeks", "Week 1", "Week 2"]
whole_low, whole_high = np.percentile(bootstrap_lifts(ordered[~in_b], ordered[in_b], np.random.default_rng(22))[1], [2.5, 97.5])
values = [lift(ordered, in_b), weeks.loc["week 1", "lift"], weeks.loc["week 2", "lift"]]
lows = [whole_low, weeks.loc["week 1", "low"], weeks.loc["week 2", "low"]]
highs = [whole_high, weeks.loc["week 1", "high"], weeks.loc["week 2", "high"]]
for y, (value, low, high) in enumerate(zip(values, lows, highs)):
    ax.plot([100 * low, 100 * high], [y, y], color=SERIES[0], linewidth=3)
    ax.plot(100 * value, y, "o", color=SERIES[0], markersize=9)
ax.axvline(0, color=MUTED, linewidth=1)
ax.axvline(5, color=HIGHLIGHT, linewidth=1.5, linestyle=":")
ax.set_yticks(range(3), labels)
ax.invert_yaxis()
ax.set_xlabel("Lift of the share of customers who order (%), with 95% interval")
save_for_book(fig, "reading-an-experiment-lift-by-week", images_dir=IMAGES_DIR)

# --- Checks -------------------------------------------------------------------------------------

world = shop_data._handed_funnel()
show("Planted (not used by the chapter's decisions): lift, novelty, half-life, order factor, payment failure factor",
     (world.funnel.lift, world.funnel.novelty, world.funnel.novelty_half_life, world.funnel.order_factor, world.funnel.payment_failure_b))
