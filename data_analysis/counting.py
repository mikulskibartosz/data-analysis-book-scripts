"""The code of the chapter "What are we counting?" (#counting), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/counting.py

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


# --- The number everyone reports ------------------------------------------------------

accounts = shop_data.load_accounts()
activity = shop_data.load_activity()

show("len(accounts)", len(accounts))
show("accounts.head()", accounts.head())
show("activity.head()", activity.head())
show("activity.shape", activity.shape)

# --- A shop in ten lines ------------------------------------------------------------------

rng = np.random.default_rng(1)

accounts_so_far = 0
still_buying = 0
history = []
for week in range(1, 157):
    signups = rng.poisson(450 - 2 * week)       # On average, fewer every week
    left = rng.binomial(still_buying, 0.03)     # 3% of the customers leave for good
    accounts_so_far += signups
    still_buying += signups - left
    history.append((week, signups, left, accounts_so_far, still_buying))

history = pd.DataFrame(history, columns=["week", "signups", "left", "accounts", "still_buying"])
show("The toy shop, every 26th week", history[history["week"] % 26 == 0].set_index("week"))
show("Weeks in which the toy shop's accounts fell", (history["accounts"].diff() < 0).sum())
show("The week with the most customers still buying",
     history.loc[history["still_buying"].idxmax(), ["week", "still_buying"]].to_dict())

# --- Totals and rates -------------------------------------------------------------------

NOW = 156

new_accounts = []
total_accounts = []
total = 0
for week in range(1, NOW + 1):
    new = (accounts["signup_week"] == week).sum()
    total += new
    new_accounts.append(new)
    total_accounts.append(total)

# The same two columns without the loop
new_per_week = accounts["signup_week"].value_counts().sort_index()
running_total = new_per_week.cumsum()
assert list(new_per_week) == new_accounts and list(running_total) == total_accounts

show("New accounts in the five busiest weeks", new_per_week.sort_values(ascending=False).head())
show("New accounts in weeks 96 to 106", new_per_week.loc[96:106].to_frame("new accounts").T)
show("Median new accounts per week, first and last 13 weeks",
     (new_per_week.loc[:13].median(), new_per_week.loc[NOW - 12:].median()))

weeks = np.arange(1, NOW + 1)
fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(7.6, 3.6))
left_ax.plot(weeks, total_accounts)
left_ax.set_title("Accounts")
left_ax.set_xlabel("Week")
left_ax.set_ylim(0, None)
left_ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
right_ax.plot(weeks, new_accounts)
right_ax.set_title("New accounts per week")
right_ax.set_xlabel("Week")
right_ax.set_ylim(0, None)
right_ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
right_ax.annotate("week 101", xy=(101, new_per_week.loc[101]), xytext=(112, new_per_week.loc[101] * 0.93),
                  color=HIGHLIGHT, va="center")
fig.tight_layout()
save_for_book(fig, "counting-accounts-total-and-new", images_dir=IMAGES_DIR)
plt.close(fig)

# --- The rows behind the number -----------------------------------------------------------

show("Account types in week 101", accounts[accounts["signup_week"] == 101]["account_type"].value_counts())
show("Account types", accounts["account_type"].value_counts())
show("Duplicates", accounts["duplicate_of"].notna().sum())
show("A duplicate and its original", accounts[accounts["account_id"].isin(
    accounts.dropna(subset="duplicate_of").iloc[0][["account_id", "duplicate_of"]].tolist())])

customers = accounts[
    accounts["account_type"].isin(["personal", "business"]) & accounts["duplicate_of"].isna()
]
customer_ids = set(customers["account_id"])
show("len(customers)", len(customers))
show("Accounts that are not customers", len(accounts) - len(customers))
show("Their share of the accounts", f"{1 - len(customers) / len(accounts):.1%}")

orders_of_the_rest = activity[~activity["account_id"].isin(customer_ids)]["orders"].sum()
show("Orders placed by the accounts that are not customers", orders_of_the_rest)

# --- The definition is a query ------------------------------------------------------------

definitions = {
    "has an account": "week <= @now",
    "logged in during the last 4 weeks": "@now - 4 < week <= @now and logins > 0",
    "ordered during the last 4 weeks": "@now - 4 < week <= @now and orders > 0",
    "ordered during the last 13 weeks": "@now - 13 < week <= @now and orders > 0",
    "ordered during the last 52 weeks": "@now - 52 < week <= @now and orders > 0",
    "has ever ordered": "week <= @now and orders > 0",
}


def count(query, now, activity=activity, customer_ids=customer_ids):
    """How many customers match the definition at the end of the week `now`."""
    matching = set(activity.query(query)["account_id"])
    return len(matching & customer_ids)


for name, query in definitions.items():
    print(f"{count(query, now=NOW):>6,}  {name}")

show("The widest definition against the narrowest",
     f"{count(definitions['has an account'], now=NOW) / count(definitions['ordered during the last 4 weeks'], now=NOW):.1f}x")

# The same definitions, a year earlier
table = pd.DataFrame({
    "week 104": {name: count(query, now=104) for name, query in definitions.items()},
    "week 156": {name: count(query, now=NOW) for name, query in definitions.items()},
})
table["change"] = (table["week 156"] / table["week 104"] - 1).map("{:+.0%}".format)
show("Customers by definition, a year apart", table)

# Every definition, every week
history = {name: [] for name in definitions}
for week in range(1, NOW + 1):
    for name, query in definitions.items():
        history[name].append(count(query, now=week))
history = pd.DataFrame(history, index=pd.RangeIndex(1, NOW + 1, name="week"))

show("Each definition's best week", pd.DataFrame({"week": history.idxmax(), "customers": history.max()}))
show("The definitions in the last 8 weeks", history.loc[NOW - 7:].T)

fig, ax = plt.subplots()
for name, color in [("logged in during the last 4 weeks", SERIES[1]),
                    ("ordered during the last 13 weeks", SERIES[0]),
                    ("ordered during the last 4 weeks", SERIES[2])]:
    ax.plot(history.index, history[name], color=color)
    last_week = history[name].idxmax() == NOW
    ax.annotate(name.replace(" during the", ", the"), xy=(history[name].idxmax(), history[name].max()),
                xytext=(0, 8), textcoords="offset points", color=color,
                ha="right" if last_week else "center", fontsize=11)
ax.set_title("Three definitions of an active customer")
ax.set_xlabel("Week")
ax.set_ylim(0, history["logged in during the last 4 weeks"].max() * 1.15)
ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
save_for_book(fig, "counting-three-definitions", images_dir=IMAGES_DIR)
plt.close(fig)

# --- A number that moves alone --------------------------------------------------------------

mine = activity[activity["account_id"].isin(customer_ids)]
per_week = mine.groupby("week").agg(
    logins=("logins", "sum"),
    accounts_that_logged_in=("account_id", "nunique"),
    orders=("orders", "sum"),
)
show("Logins and orders in the last 8 weeks", per_week.loc[NOW - 7:].T)
quiet, loud = per_week.loc[[149, 151, 153, 155]], per_week.loc[[150, 152, 154, 156]]
show("Newsletter weeks against the weeks between them (mean per week)",
     pd.DataFrame({"no newsletter": quiet.mean(), "newsletter": loud.mean()}).round(0))
show("Largest gap in weekly orders between two of the last weeks without a newsletter",
     int(quiet["orders"].max() - quiet["orders"].min()))

# --- New and lost ---------------------------------------------------------------------------

QUARTER = "@now - 13 < week <= @now and orders > 0"


def buyers(now):
    return set(activity.query(QUARTER)["account_id"]) & customer_ids


before, after = buyers(NOW - 13), buyers(NOW)
show("Buyers 13 weeks ago, buyers now, lost, gained",
     (len(before), len(after), len(before - after), len(after - before)))
recent = set(customers[customers["signup_week"] > NOW - 13]["account_id"])
show("Gained: new accounts", len((after - before) & recent))
show("Gained: older accounts that were not buyers a quarter ago", len((after - before) - recent))

rows = []
for now in range(52, NOW + 1, 13):
    before, after = buyers(now - 13), buyers(now)
    rows.append({"week": now, "buyers": len(after), "gained": len(after - before),
                 "lost": len(before - after)})
show("Gained and lost, quarter by quarter", pd.DataFrame(rows).set_index("week"))

# --- The share that improved ---------------------------------------------------------------

buying = len(buyers(NOW))
print("\n--- The share of buyers, before and after the clean-up")
print(f"{buying:,} of {len(accounts):,} = {buying / len(accounts):.1%}")
print(f"{buying:,} of {len(customers):,} = {buying / len(customers):.1%}")
show("The two shares with two decimals", f"{buying / len(accounts):.2%} and {buying / len(customers):.2%}")
show("Change of the share in percentage points",
     round(100 * buying / len(customers) - 100 * buying / len(accounts), 1))
show("Relative change of the share", f"{(len(accounts) / len(customers) - 1):+.0%}")

# --- The biggest group ----------------------------------------------------------------------

by_country = customers.assign(buyer=customers["account_id"].isin(buyers(NOW))).groupby("country").agg(
    customers=("account_id", "size"), buyers=("buyer", "sum"))
by_country["orders"] = (mine[mine["week"] > NOW - 13].merge(customers[["account_id", "country"]])
                        .groupby("country")["orders"].sum())
by_country["orders"] = by_country["orders"].fillna(0).astype(int)
by_country["share buying"] = (by_country["buyers"] / by_country["customers"]).map("{:.1%}".format)
by_country = by_country.sort_values("customers", ascending=False)
show("Countries, biggest first", by_country.head(6))
show("Countries with at least one customer", len(by_country))
show("Share of customers who have not ordered in the last 52 weeks",
     f"{1 - count(definitions['ordered during the last 52 weeks'], now=NOW) / len(customers):.1%}")
show("Countries with at least one buyer", (by_country["buyers"] > 0).sum())
show("Countries with fewer than ten customers", by_country[by_country["customers"] < 10].T)
show("Countries with a single customer", (by_country["customers"] == 1).sum())

# --- Can you average it? ---------------------------------------------------------------------

show("np.mean of four status codes", np.mean([200, 200, 200, 500]))
show("Mean account id", accounts["account_id"].mean())
show("Mean signup week", round(accounts["signup_week"].mean(), 1))
show("Mean orders per buyer in the last 13 weeks",
     round(mine[(mine["week"] > NOW - 13)]["orders"].sum() / buying, 2))
