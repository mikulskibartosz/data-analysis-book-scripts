"""The code of the chapter "How long must the test run?" (#experiment-design), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/experiment_design.py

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


# --- "By Friday" --------------------------------------------------------------------------------

history = shop_data.load_checkout_history()
show("history.head()", history.head())
show("Sessions, customers, first and last day", (len(history), history["user"].nunique(), history["time"].min(), history["time"].max()))
END = pd.Timestamp("2026-11-09")     # The first day after the history


def customers_of(sessions):
    """One row per customer: did any of their checkout sessions end in an order?"""
    return sessions.groupby("user").agg(sessions=("converted", "size"), ordered=("converted", "max"),
                                        revenue=("order_value", "sum"))


def last_days(days):
    return history[history["time"] >= END - pd.Timedelta(days=days)]


two_weeks = customers_of(last_days(14))
show("The last two weeks: customers, customers who ordered, share", (len(two_weeks), int(two_weeks["ordered"].sum()), f"{two_weeks['ordered'].mean():.1%}"))
show("Sessions of the last two weeks and the share that ended in an order", (len(last_days(14)), f"{last_days(14)['converted'].mean():.1%}"))

# --- The planned test, run many times ---------------------------------------------------------


def planned_test(ordered, lift, rng):
    """Run the test once on customers from the history. Returns its p-value.

    `ordered` holds True or False per customer. The customers are dealt into two groups at
    random, and group B gets extra orders, so that its share of buyers is `lift` higher on average."""
    in_b = rng.random(len(ordered)) < 0.5
    a, b = ordered[~in_b], ordered[in_b].copy()
    rate = ordered.mean()
    extra = rng.random(len(b)) < lift * rate / (1 - rate)
    b = b | extra
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    return stats.chi2_contingency(table, correction=False).pvalue


rng = np.random.default_rng(11)
ordered = two_weeks["ordered"].to_numpy()
show("One planned test with a lift of 5%", round(planned_test(ordered, 0.05, rng), 3))

RUNS = 1000
found = 0
for _ in range(RUNS):
    if planned_test(ordered, 0.05, rng) < 0.05:
        found += 1
show("Two weeks, a lift of 5%: share of planned tests that find it", found / RUNS)

# Monday to Friday of the last week, then 1, 2, 4 and 8 whole weeks.
weekdays = history[(history["time"] >= END - pd.Timedelta(days=7)) & (history["time"] < END - pd.Timedelta(days=2))]
windows = {"Monday to Friday": customers_of(weekdays), "1 week": customers_of(last_days(7)), "2 weeks": two_weeks,
           "4 weeks": customers_of(last_days(28)), "8 weeks": customers_of(last_days(56))}
LIFTS = [0.02, 0.05, 0.10, 0.20]
power = {}
for name, table in windows.items():
    flags = table["ordered"].to_numpy()
    power[name] = {"customers": len(flags), "share ordering": round(flags.mean(), 3)}
    for lift in LIFTS:
        power[name][f"{lift:.0%}"] = np.mean([planned_test(flags, lift, rng) < 0.05 for _ in range(RUNS)])
power = pd.DataFrame(power).T
show("Share of planned tests that find the lift", power)

fig, ax = plt.subplots(figsize=(7.6, 3.8))
weeks_axis = [1, 2, 4, 8]
for lift, color in zip(LIFTS, [MUTED, SERIES[0], SERIES[1], SERIES[2]]):
    ax.plot(weeks_axis, [100 * power.loc[name, f"{lift:.0%}"] for name in ["1 week", "2 weeks", "4 weeks", "8 weeks"]],
            marker="o", color=color, label=f"a lift of {lift:.0%}")
ax.axhline(80, color=MUTED, linewidth=1, linestyle=":")
ax.set_xscale("log")
ax.set_xticks(weeks_axis, [str(w) for w in weeks_axis])
ax.set_xlabel("Weeks of customers in the test")
ax.set_ylabel("Tests that find the lift (%)")
ax.set_title("How often the planned test finds a real lift")
ax.legend(frameon=False)
save_for_book(fig, "experiment-design-power-by-weeks", images_dir=IMAGES_DIR)
plt.close(fig)

# --- What gets randomized ------------------------------------------------------------------------

recent = last_days(14)
per_customer = recent.groupby("user").size()
show("Sessions per customer in the last two weeks: mean, median, max, share with more than one",
     (round(per_customer.mean(), 2), per_customer.median(), per_customer.max(), f"{(per_customer > 1).mean():.1%}"))
user_codes, user_index = np.unique(recent["user"].to_numpy(), return_inverse=True)
session_converted = recent["converted"].to_numpy()
customer_ordered = np.zeros(len(user_codes), dtype=bool)
np.logical_or.at(customer_ordered, user_index, session_converted)


def two_group_p(flags, in_b):
    a, b = flags[~in_b], flags[in_b]
    return stats.chi2_contingency([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]], correction=False).pvalue


alarms = {"customers": 0, "sessions": 0}
AA_RUNS = 2000
for _ in range(AA_RUNS):
    customer_in_b = rng.random(len(user_codes)) < 0.5          # The customer is dealt once
    if two_group_p(customer_ordered, customer_in_b) < 0.05:
        alarms["customers"] += 1
    if two_group_p(session_converted, customer_in_b[user_index]) < 0.05:   # Every session counted as a row
        alarms["sessions"] += 1
show("A/A tests on the history: false alarms when customers are counted, when sessions are counted",
     {name: f"{count / AA_RUNS:.1%}" for name, count in alarms.items()})

# --- Whole weeks -----------------------------------------------------------------------------------

by_day = history.groupby(history["time"].dt.day_name(), sort=False).agg(sessions=("converted", "size"), orders=("converted", "sum"))
by_day["sessions per day"] = (by_day["sessions"] / 8).round(0)
by_day["share ending in an order"] = (by_day["orders"] / by_day["sessions"]).round(3)
show("Sessions by day of the week, eight weeks", by_day[["sessions per day", "share ending in an order"]])

last_week = last_days(7)
is_weekend = last_week["time"].dt.dayofweek >= 5
weekend_only = set(last_week.loc[is_weekend, "user"]) - set(last_week.loc[~is_weekend, "user"])
week_customers = customers_of(last_week)
show("Last week: customers, of whom seen only on the weekend",
     (len(week_customers), len(weekend_only), f"{len(weekend_only) / len(week_customers):.1%}"))
show("Share ordering: Monday to Friday customers, weekend-only customers, the whole week",
     (f"{customers_of(weekdays)['ordered'].mean():.1%}", f"{week_customers.loc[list(weekend_only), 'ordered'].mean():.1%}",
      f"{week_customers['ordered'].mean():.1%}"))
growth = pd.Series({f"{days // 7} weeks": history.loc[history["time"] >= END - pd.Timedelta(days=days), "user"].nunique()
                    for days in [7, 14, 21, 28, 42, 56]})
show("Distinct customers by length of the window", growth)

# --- The ratio check -------------------------------------------------------------------------------

launch = shop_data.load_first_launch()
show("launch.head()", launch.head())
show("First and last session of the first launch", (launch["time"].min(), launch["time"].max()))
launched = launch.groupby("user").agg(variant=("variant", "first"), ordered=("converted", "max"))
split = launched.groupby("variant").agg(customers=("ordered", "size"), ordered=("ordered", "sum"))
split["share ordering"] = (split["ordered"] / split["customers"]).round(3)
show("The first launch by variant", split)
show("B against A: relative lift, and the p-value of the difference",
     (f"{(split.loc['B', 'ordered'] / split.loc['B', 'customers']) / (split.loc['A', 'ordered'] / split.loc['A', 'customers']) - 1:.1%}",
      two_group_p(launched["ordered"].to_numpy(), (launched["variant"] == "B").to_numpy())))

n_a, n_b = int(split.loc["A", "customers"]), int(split.loc["B", "customers"])
total = n_a + n_b
rng = np.random.default_rng(12)
as_uneven = 0
gaps = []
for _ in range(100_000):
    heads = rng.binomial(total, 0.5)          # A fair coin for every customer
    gaps.append(abs(2 * heads - total))
    if abs(2 * heads - total) >= abs(n_a - n_b):
        as_uneven += 1
show("Customers, the gap between the groups", (total, n_a - n_b))
show("Fair splits of 100,000 with a gap at least as large", as_uneven)
show("The gap that 95% and 99.9% of fair splits stay within", (np.percentile(gaps, 95), np.percentile(gaps, 99.9)))
show("scipy.stats.chisquare", stats.chisquare([n_a, n_b]))
show("B's share of the customers", f"{n_b / total:.1%}")

# --- The shortcut ----------------------------------------------------------------------------------


def customers_per_group(rate, lift, alpha=0.05, power=0.80):
    """How many customers each group needs to find a relative `lift` on a base `rate`."""
    other = rate * (1 + lift)
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z ** 2 * (rate * (1 - rate) + other * (1 - other)) / (other - rate) ** 2


def smallest_lift(rate, per_group, alpha=0.05, power=0.80):
    """The relative lift that groups of `per_group` customers find with the given power (approximately)."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z * np.sqrt(2 * rate * (1 - rate) / per_group) / rate


rate = two_weeks["ordered"].mean()
show("z for alpha 0.05 and power 0.80", round(stats.norm.ppf(0.975) + stats.norm.ppf(0.80), 3))
show("Customers per group for lifts of 2%, 5%, 10%, 20% at the two-week rate",
     {f"{lift:.0%}": int(np.ceil(customers_per_group(rate, lift))) for lift in LIFTS})
show("The smallest lift for two weeks of customers (half of them per group)", f"{smallest_lift(rate, len(two_weeks) / 2):.1%}")
for name, table in windows.items():
    r = table["ordered"].mean()
    show(f"{name}: smallest lift found 80% of the time", f"{smallest_lift(r, len(table) / 2):.1%}")
show("Extra orders in two weeks from a lift of 5% on everybody, and their value at the mean order",
     (round(0.05 * two_weeks["ordered"].sum(), 0), round(history.loc[history["converted"], "order_value"].mean(), 2),
      round(0.05 * last_days(14)["converted"].sum(), 0)))

# --- The restart deals the customers again ---------------------------------------------------

first_variant = shop_data.load_first_launch().groupby("user")["variant"].first()
second_variant = shop_data.load_experiment().groupby("user")["variant"].first()
in_both = first_variant.index.intersection(second_variant.index)
show("Customers of the first launch, and those who came back in the restarted test",
     (len(first_variant), len(in_both)))
show("First launch (rows) against the restarted test (columns)",
     pd.crosstab(first_variant[in_both], second_variant[in_both]))

# --- The same page in a longer test ------------------------------------------------------------


def same_page(sessions, effect, rng):
    """One test of a page that makes every session `effect` more likely to end in an order.

    Group B keeps the orders of the history. In group A, each order is taken away with a
    probability of effect / (1 + effect), so B's sessions convert `effect` more often than A's.
    Returns the lift and the p-value of the share of customers who order, and the same two
    numbers for the orders per customer."""
    user = pd.factorize(sessions["user"])[0]                 # 0, 1, 2, ... per customer
    converted = sessions["converted"].to_numpy()
    in_b = rng.random(user.max() + 1) < 0.5
    taken_away = ~in_b[user] & converted & (rng.random(len(user)) < effect / (1 + effect))
    orders = np.bincount(user, weights=converted & ~taken_away, minlength=len(in_b))
    ordered = orders > 0
    a, b = ordered[~in_b], ordered[in_b]
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    return (b.mean() / a.mean() - 1, stats.chi2_contingency(table, correction=False).pvalue,
            orders[in_b].mean() / orders[~in_b].mean() - 1,
            stats.ttest_ind(orders[in_b], orders[~in_b], equal_var=False).pvalue)


rng = np.random.default_rng(15)
rows = []
for effect in [0.05, 0.077, 0.10]:
    runs = np.array([same_page(last_days(14), effect, rng) for _ in range(RUNS)])
    rows.append({"more orders per session": effect, "lift of the share, two weeks": runs[:, 0].mean()})
show("Two weeks: the lift of the share of customers who order, by the effect per session", pd.DataFrame(rows).round(3))

EFFECT = 0.077
rows = []
for name, days in [("2 weeks", 14), ("4 weeks", 28), ("8 weeks", 56)]:
    runs = np.array([same_page(last_days(days), EFFECT, rng) for _ in range(4 * RUNS)])
    rows.append({"test": name, "lift of the share": runs[:, 0].mean(), "found": (runs[:, 1] < 0.05).mean(),
                 "lift of orders per customer": runs[:, 2].mean(), "found ": (runs[:, 3] < 0.05).mean()})
show("The same page (7.7% more orders per session) in tests of three lengths", pd.DataFrame(rows).round(3))
nothing = np.array([same_page(last_days(56), 0.0, rng) for _ in range(4 * RUNS)])
show("Eight weeks, no effect: false alarms of the two tests", ((nothing[:, 1] < 0.05).mean(), (nothing[:, 3] < 0.05).mean()))
show("Orders per customer in two and in eight weeks",
     (customers_of(last_days(14))["sessions"].mean(), last_days(14)["converted"].sum() / len(two_weeks),
      history["converted"].sum() / history["user"].nunique()))
