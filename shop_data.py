"""Kaffee Welt, the online shop behind *Data Analysis for Programmers*.

    import shop_data

    accounts = shop_data.load_accounts()   # The handed data: one frozen draw
    activity = shop_data.load_activity()

    world = shop_data.accounts_world(seed=1, shop=shop_data.random_shop(rng))  # A fresh draw

Every dataset has two faces. *The world* is a function that draws fresh data from a
truth it knows. *The handed data* is one draw from the world with a fixed seed, which
is what an engineer at the shop would have on disk. A chapter works on the handed data
first and opens the world only to grade a method after the decision is made.

The shop sells coffee beans and brewing equipment in Europe. It opened 156 weeks ago,
its home market is Germany, and its biggest sale of the year starts in three weeks.
Weeks are numbered from 1 (the week the shop opened) to 156 (the last full week).

Datasets so far:

- accounts (the chapter "What are we counting?"): `load_accounts()`, `load_activity()`,
  `accounts_world()`, `random_shop()`.
- requests (the chapters from "How slow is the checkout?" to "Did the deploy cause it?"):
  `load_requests()`, `requests_world()`, `requests_truth()`.
- funnel (the chapters about the checkout experiment, from "How long must the test run?"):
  `load_checkout_history()`, `load_first_launch()`, `load_experiment()`,
  `load_checkout_customers()`, `funnel_world()`.
- benchmark (the chapter "Which version is faster?"): `load_pull_request_benchmark()`,
  `load_same_version_benchmark()`, `load_benchmark()`, `benchmark_world()`.
- load test (the chapter "What did the load test measure?"): `load_load_test_report()`,
  `load_load_test()`, `load_load_test_real_dependency()`, `load_test_world()`.
"""
import heapq
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

# The seeds of the handed data. Changing one changes every number in its chapter.
ACCOUNTS_SEED = 20261211
REQUESTS_SEED = 20261212
FUNNEL_SEED = 20261213
BENCHMARK_SEED = 20261220
LOAD_TEST_SEED = 20261221

WEEKS = 156


# --- Accounts -----------------------------------------------------------------------
#
# Planted truth (kept in step with the "Data to generate" table of the plan):
#
# - Signups per week climb to a peak in the shop's second year and fall afterwards.
#   Customers leave at a constant weekly rate, so the customers who still buy fall
#   while the number of accounts can only grow.
# - Whether a customer has left is hidden. The data shows only logins and orders, and a
#   customer who hasn't ordered for six weeks may be gone or may be between two bags of
#   coffee. `truth` has the hidden number.
# - A block of accounts are not customers: the accounts registered by a signup load
#   test in one week, the staff, and duplicates (a second account opened by a person
#   who already had one). None of them ever orders.
# - One country (DE) is much larger than the others, so it has the most of everything.
#   Customers in CH leave more slowly, so CH has the highest share of buyers among the
#   bigger countries. A tail of countries has a handful of accounts each.
# - Business accounts (cafes and offices) order more often than personal ones.
# - Newsletters make people log in who have stopped buying. Logins move, orders don't.
# - There is no yearly cycle. Last year's sale left no bump in the orders.

COUNTRIES = ["DE", "AT", "CH", "NL", "PL", "FR", "BE", "DK", "CZ", "IT", "SE", "ES", "LU",
             "FI", "IE", "PT", "HU", "NO", "SK", "SI", "EE", "LV", "LT", "GR", "HR", "RO"]
# The home market first, three neighbors, then a tail that halves its way toward nothing
COUNTRY_WEIGHTS = np.array([7600, 800, 600, 450, 200, 150, 80, 50, 30, 20, 10, 5, 3,
                            2, 1, 1, 0.5, 0.5, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1])


@dataclass(frozen=True)
class Shop:
    """The parameters of one shop's history. The defaults are the handed shop's."""
    base_signups: float = 220.0        # Signups per week away from the peak
    peak_signups: float = 300.0        # Extra signups per week at the peak
    peak_week: float = 65.0
    peak_width: float = 45.0
    never_buys: float = 0.30           # Share of signups that never place an order
    business_share: float = 0.06
    leave_rate: float = 0.03           # Weekly chance that a customer leaves for good
    leave_rate_late: float = 0.03      # The same from `leave_change_week` on
    leave_change_week: int = WEEKS + 1
    ch_leave_factor: float = 0.55      # Customers in CH leave more slowly
    order_rate: float = 0.20           # Orders per week of a personal customer (the mean)
    business_order_rate: float = 0.55
    login_rate: float = 0.45           # Logins per week of a customer, besides the orders
    idle_login_rate: float = 0.008     # Logins per week of an account that doesn't buy
    newsletter_weeks: tuple = (150, 152, 154, 156)
    newsletter_login_rate: float = 0.11  # Logins per week of an idle account, newsletter weeks
    load_test_week: int = 101
    load_test_accounts: int = 12000
    staff: int = 45
    duplicate_share: float = 0.04      # Share of personal signups that open a second account
    scale: float = 1.0                 # Multiplies every count. Smaller shops simulate faster


@dataclass
class AccountsWorld:
    accounts: pd.DataFrame   # account_id, signup_week, account_type, country, duplicate_of
    activity: pd.DataFrame   # account_id, week, logins, orders (a row when either is above 0)
    truth: pd.DataFrame      # week, still_buying: customers who have not left, the hidden number
    shop: Shop = field(default_factory=Shop)


def random_shop(rng, scale=0.1):
    """A shop with a history of its own, for grading a method on worlds it hasn't seen."""
    leave_rate = rng.uniform(0.015, 0.05)
    quiet = rng.random() < 0.25
    return Shop(
        base_signups=rng.uniform(80, 300),
        peak_signups=rng.uniform(0, 400),
        peak_week=rng.uniform(40, 190),
        peak_width=rng.uniform(25, 60),
        never_buys=rng.uniform(0.15, 0.45),
        leave_rate=leave_rate,
        leave_rate_late=leave_rate * np.exp(rng.normal(0, 0.35)),
        leave_change_week=int(rng.integers(105, 150)),
        newsletter_weeks=() if quiet else tuple(
            int(week) for week in range(105, WEEKS + 1) if rng.random() < 0.12),
        load_test_week=int(rng.integers(20, WEEKS + 1)),
        load_test_accounts=int(rng.choice([0, 3000, 12000, 30000])),
        scale=scale,
    )


def accounts_world(seed, shop=None):
    """Draws one history of the shop's accounts: who signed up, logged in, ordered, and left."""
    shop = shop or Shop()
    rng = np.random.default_rng(seed)
    weeks = np.arange(1, WEEKS + 1)

    # People who sign up, week by week
    expected = shop.scale * (shop.base_signups + shop.peak_signups * np.exp(
        -((weeks - shop.peak_week) / shop.peak_width) ** 2))
    signup_week = np.repeat(weeks, rng.poisson(expected))
    n = len(signup_week)
    business = rng.random(n) < shop.business_share
    country = rng.choice(COUNTRIES, size=n, p=COUNTRY_WEIGHTS / COUNTRY_WEIGHTS.sum())
    buys = rng.random(n) >= np.where(business, shop.never_buys / 3, shop.never_buys)

    # Who is still a customer in which week. Leaving is final
    leave_rate = np.where(weeks >= shop.leave_change_week, shop.leave_rate_late, shop.leave_rate)
    slower = np.where(country == "CH", shop.ch_leave_factor, 1.0)
    after_signup = weeks[None, :] > signup_week[:, None]
    stays = rng.random((n, WEEKS)) >= leave_rate[None, :] * slower[:, None]
    still_buying = (np.logical_and.accumulate(stays | ~after_signup, axis=1)
                    & (weeks[None, :] >= signup_week[:, None]) & buys[:, None])

    # Orders: each customer has a pace of their own, and most accounts are opened at the checkout
    pace = np.where(business, shop.business_order_rate, shop.order_rate) * rng.gamma(2.0, 0.5, n)
    orders = rng.poisson(pace[:, None] * still_buying)
    first = (weeks[None, :] == signup_week[:, None]) & buys[:, None] & (rng.random(n) < 0.8)[:, None]
    orders = np.where(first & (orders == 0), 1, orders)

    # Logins: customers log in to look around, everybody else almost never does,
    # and a newsletter brings some of them back for a look
    newsletter = np.isin(weeks, shop.newsletter_weeks)
    idle_rate = np.where(newsletter, shop.newsletter_login_rate, shop.idle_login_rate)
    exists = weeks[None, :] >= signup_week[:, None]
    login_rate = np.where(still_buying, shop.login_rate, idle_rate[None, :]) * exists
    logins = rng.poisson(login_rate) + orders
    logins = np.where((weeks[None, :] == signup_week[:, None]) & (logins == 0), 1, logins)

    people = pd.DataFrame({
        "signup_week": signup_week,
        "account_type": np.where(business, "business", "personal"),
        "country": country,
        "original": -1,
    })

    # Accounts that are not customers: duplicates, the load test, the staff
    extra, extra_logins = [], []
    again = np.flatnonzero((~business) & (rng.random(n) < shop.duplicate_share))
    again_week = signup_week[again] + rng.geometric(0.05, len(again))
    again, again_week = again[again_week <= WEEKS], again_week[again_week <= WEEKS]
    extra.append(pd.DataFrame({"signup_week": again_week, "account_type": "personal",
                               "country": country[again], "original": again}))
    extra_logins.append(_one_week(again_week, 1 + rng.poisson(0.6, len(again))))

    n_test = int(round(shop.load_test_accounts * shop.scale))
    test_week = np.full(n_test, shop.load_test_week)
    extra.append(pd.DataFrame({"signup_week": test_week, "account_type": "test",
                               "country": "DE", "original": -1}))
    extra_logins.append(_one_week(test_week, np.ones(n_test, dtype=int)))

    n_staff = int(round(shop.staff * min(1.0, shop.scale * 4)))
    staff_week = np.sort(rng.integers(1, WEEKS + 1, n_staff))
    extra.append(pd.DataFrame({"signup_week": staff_week, "account_type": "staff",
                               "country": "DE", "original": -1}))
    extra_logins.append(rng.poisson(2.5, (n_staff, WEEKS)) * (weeks[None, :] >= staff_week[:, None]))

    accounts = pd.concat([people] + extra, ignore_index=True)
    logins = np.vstack([logins] + extra_logins)
    orders = np.vstack([orders, np.zeros((len(accounts) - n, WEEKS), dtype=int)])

    # Ids are handed out in the order the accounts were opened
    order = np.lexsort((rng.random(len(accounts)), accounts["signup_week"].to_numpy()))
    new_id = np.empty(len(accounts), dtype=int)
    new_id[order] = np.arange(1, len(accounts) + 1)
    original = accounts["original"].to_numpy()
    accounts["account_id"] = new_id
    accounts["duplicate_of"] = pd.array(np.where(original >= 0, new_id[original], 0), dtype="Int64")
    accounts.loc[original < 0, "duplicate_of"] = pd.NA
    accounts = (accounts.drop(columns="original").sort_values("account_id")
                [["account_id", "signup_week", "account_type", "country", "duplicate_of"]]
                .reset_index(drop=True))

    row, column = np.nonzero((logins > 0) | (orders > 0))
    activity = (pd.DataFrame({"account_id": new_id[row], "week": weeks[column],
                              "logins": logins[row, column], "orders": orders[row, column]})
                .sort_values(["week", "account_id"]).reset_index(drop=True))

    truth = pd.DataFrame({"week": weeks, "still_buying": still_buying.sum(axis=0)})
    return AccountsWorld(accounts, activity, truth, shop)


def _one_week(signup_week, logins):
    """A logins matrix for accounts that log in during their first week and never again."""
    matrix = np.zeros((len(signup_week), WEEKS), dtype=int)
    matrix[np.arange(len(signup_week)), np.asarray(signup_week, dtype=int) - 1] = logins
    return matrix


_handed = {}


def _handed_accounts():
    if "accounts" not in _handed:
        _handed["accounts"] = accounts_world(ACCOUNTS_SEED)
    return _handed["accounts"]


def load_accounts():
    """The handed data: one row per account of the shop."""
    return _handed_accounts().accounts.copy()


def load_activity():
    """The handed data: one row per account and week in which the account logged in or ordered."""
    return _handed_accounts().activity.copy()


def accounts_truth():
    """The answer key of the handed data. For grading only: nobody at the shop has this table."""
    return _handed_accounts().truth.copy()


# --- Requests -----------------------------------------------------------------------
#
# One week of requests to the checkout API: week 156, from Monday 2026-11-02 to Sunday
# 2026-11-08. The sale starts on Friday 2026-11-27.
#
# Planted truth (kept in step with the "Data to generate" table of the plan):
#
# - Two populations in one latency column. A cache hit answers from the cached cart and
#   prices. A cache miss recomputes prices, tax and shipping and calls the payment provider.
# - A heavy tail on the misses: a small share of them wait for a retry at the payment
#   provider, and the wait has a Pareto distribution.
# - One incident: on Friday evening the payment provider was slow for half an hour. The
#   week's slowest requests are in that half hour, and some of them ended in a 504.
# - Volume has a daily cycle (an evening peak) and a weekly one (busier weekends). Misses get
#   slower as the load rises.
# - The users are the handed shop's customers of week 156. Every order of that week is one
#   completed checkout. The other checkouts were started and abandoned.
# - A few business accounts order through a script that asks for a quote every few minutes.
#   They send about a third of all requests, and nearly all of their requests are cache hits.
# - Every customer has a pace of their own (the size of the cart), so the requests of one
#   customer are more alike than the requests of two customers.
# - Four hosts. checkout-1 and checkout-2 are identical. checkout-3 is slightly slower on
#   misses. checkout-4 gets a tenth of the traffic and has a worse tail.
# - A deploy on Tuesday at 14:00 made misses 5% faster. The newsletter went out on Tuesday at
#   16:00 and brought visitors who start a checkout with a cold cache and leave. So latency
#   rose after the deploy while the deploy made nothing slower.

WEEK_START = pd.Timestamp("2026-11-02")
HOSTS = ["checkout-1", "checkout-2", "checkout-3", "checkout-4"]
MINUTES = 7 * 24 * 60


@dataclass(frozen=True)
class Checkout:
    """The parameters of one week of the checkout API. The defaults are the handed week's."""
    hit_median: float = 38.0            # Latency of a cache hit, ms
    hit_sigma: float = 0.30
    miss_median: float = 420.0          # Latency of a cache miss, ms
    miss_sigma: float = 0.35
    hit_share: float = 0.58             # Cache hits among the requests of a checkout by a person
    script_hit_share: float = 0.93      # The same for the business accounts that use a script
    newsletter_hit_share: float = 0.30  # The same for visitors sent by the newsletter
    tail_share: float = 0.02            # Misses that wait for a retry at the payment provider
    tail_start: float = 1500.0          # The shortest such wait, ms
    tail_alpha: float = 1.8             # Pareto shape of the wait. The smaller, the heavier
    user_sigma: float = 0.20            # How much customers differ from each other (misses)
    load_effect: float = 0.25           # Misses are this much slower at the week's peak load
    host_weights: tuple = (0.30, 0.30, 0.30, 0.10)
    host_miss_factor: tuple = (1.0, 1.0, 1.04, 1.15)
    host_tail_factor: tuple = (1.0, 1.0, 1.0, 3.0)
    abandoned_per_order: float = 2.3    # Abandoned checkouts for every completed one
    scripts: int = 5                    # Business accounts that order through a script
    script_interval: tuple = (1.5, 3.5)  # Minutes between two requests of a script
    deploy_minute: int = 24 * 60 + 14 * 60       # Tuesday 14:00
    deploy_miss_factor: float = 0.95
    newsletter_minute: int = 24 * 60 + 16 * 60   # Tuesday 16:00
    newsletter_boost: float = 2.5       # Extra abandoned checkouts right after the newsletter
    newsletter_half_life: float = 10 * 60        # Minutes
    incident_minute: int = 4 * 24 * 60 + 21 * 60 + 10   # Friday 21:10
    incident_length: int = 30           # Minutes
    incident_median: float = 15000.0    # Extra wait of a miss during the incident, ms
    incident_sigma: float = 0.4
    incident_504: float = 0.4
    declined: float = 0.03              # Misses that end with 402, payment declined
    server_error: float = 0.002         # Requests that end with 500
    timeout: float = 120000.0           # The API gives up after this long and answers 504, ms


@dataclass
class RequestsWorld:
    requests: pd.DataFrame   # time, user, host, latency_ms, status, cache_hit
    truth: pd.DataFrame      # One row per request: script, newsletter, tail, incident, load
    checkout: Checkout = field(default_factory=Checkout)


def _traffic_shape():
    """How busy each minute of the week is, without the newsletter. The mean is 1."""
    minute = np.arange(MINUTES)
    hour = (minute % 1440) / 60
    day = minute // 1440
    daily = 0.15 + np.exp(-((hour - 20) / 3.0) ** 2) + 0.45 * np.exp(-((hour - 12.5) / 2.5) ** 2)
    weekly = np.array([1.0, 0.95, 0.95, 1.0, 1.1, 1.3, 1.35])[day]
    shape = daily * weekly
    return shape / shape.mean()


def requests_world(seed, checkout=None):
    """Draws one week of requests to the checkout API of the handed shop."""
    checkout = checkout or Checkout()
    rng = np.random.default_rng(seed)
    minute = np.arange(MINUTES)

    # The customers of week 156 and what they did in it
    handed = _handed_accounts()
    week = handed.activity[handed.activity["week"] == WEEKS].merge(
        handed.accounts[["account_id", "account_type", "duplicate_of"]], on="account_id")
    week = week[week["account_type"].isin(["personal", "business"]) & week["duplicate_of"].isna()]
    business = week[week["account_type"] == "business"].sort_values("orders", ascending=False)
    script_users = business["account_id"].to_numpy()[:checkout.scripts]
    people = week[~week["account_id"].isin(script_users)]

    # Checkouts by people: one completed checkout per order, and the abandoned ones
    shape = _traffic_shape()
    since = minute - checkout.newsletter_minute
    boost = np.where(since >= 0, checkout.newsletter_boost * 0.5 ** (since / checkout.newsletter_half_life), 0.0)
    done_user = np.repeat(people["account_id"].to_numpy(), people["orders"].to_numpy())
    n_done = len(done_user)
    n_left = rng.poisson(checkout.abandoned_per_order * n_done)
    left_user = rng.choice(people["account_id"].to_numpy(), size=n_left,
                           p=people["logins"].to_numpy() / people["logins"].sum())
    done_start = rng.choice(minute, size=n_done, p=shape / shape.sum())
    left_weight = shape * (1 + boost)
    left_start = rng.choice(minute, size=n_left, p=left_weight / left_weight.sum())
    from_newsletter = rng.random(n_left) < (boost / (1 + boost))[left_start]

    session_user = np.concatenate([done_user, left_user])
    session_start = np.concatenate([done_start, left_start]) + rng.random(n_done + n_left)
    session_newsletter = np.concatenate([np.zeros(n_done, dtype=bool), from_newsletter])
    calls = np.concatenate([rng.integers(4, 6, n_done), rng.choice([1, 2, 3], n_left, p=[0.45, 0.35, 0.20])])
    session = np.repeat(np.arange(len(calls)), calls)
    gap = rng.exponential(0.7, len(session))
    first = np.r_[True, session[1:] != session[:-1]]
    gap[first] = 0.0
    offset = np.cumsum(gap) - np.repeat(np.cumsum(gap)[first], calls)
    human = pd.DataFrame({"minute": session_start[session] + offset, "user": session_user[session],
                          "script": False, "newsletter": session_newsletter[session]})

    # The scripts: a request every few minutes from 07:00 to 19:00, Monday to Saturday
    script_rows = []
    for user in script_users:
        interval = rng.uniform(*checkout.script_interval)
        for day in range(6):
            n = int(12 * 60 / interval)
            times = day * 1440 + 7 * 60 + np.arange(n) * interval + rng.normal(0, 0.2, n)
            script_rows.append(pd.DataFrame({"minute": times, "user": user, "script": True, "newsletter": False}))
    table = pd.concat([human] + script_rows, ignore_index=True)
    table = table[(table["minute"] >= 0) & (table["minute"] < MINUTES)].sort_values("minute").reset_index(drop=True)
    n = len(table)
    at = table["minute"].to_numpy()
    script, newsletter = table["script"].to_numpy(), table["newsletter"].to_numpy()

    # The load: requests in the surrounding 15 minutes, as a share of the week's busiest 15
    per_minute = np.bincount(at.astype(int), minlength=MINUTES)
    rolling = np.convolve(per_minute, np.ones(15), mode="same")
    load = (rolling / rolling.max())[at.astype(int)]

    host = rng.choice(len(HOSTS), size=n, p=checkout.host_weights)
    hit_share = np.where(script, checkout.script_hit_share,
                         np.where(newsletter, checkout.newsletter_hit_share, checkout.hit_share))
    cache_hit = rng.random(n) < hit_share

    # Latency
    users, user_index = np.unique(table["user"].to_numpy(), return_inverse=True)
    user_effect = np.exp(rng.normal(0, checkout.user_sigma, len(users)))[user_index]
    hit_ms = checkout.hit_median * np.exp(rng.normal(0, checkout.hit_sigma, n))
    miss_ms = (checkout.miss_median * np.exp(rng.normal(0, checkout.miss_sigma, n)) * user_effect
               * (1 + checkout.load_effect * load) * np.array(checkout.host_miss_factor)[host]
               * np.where(at >= checkout.deploy_minute, checkout.deploy_miss_factor, 1.0))
    tail = ~cache_hit & (rng.random(n) < checkout.tail_share * np.array(checkout.host_tail_factor)[host])
    tail_ms = checkout.tail_start * (1 + rng.pareto(checkout.tail_alpha, n))
    incident = (~cache_hit & (at >= checkout.incident_minute)
                & (at < checkout.incident_minute + checkout.incident_length))
    incident_ms = checkout.incident_median * np.exp(rng.normal(0, checkout.incident_sigma, n))
    latency = np.where(cache_hit, hit_ms, miss_ms + tail * tail_ms + incident * incident_ms)

    status = np.full(n, 200)
    status[~cache_hit & (rng.random(n) < checkout.declined)] = 402
    status[rng.random(n) < checkout.server_error] = 500
    status[incident & (rng.random(n) < checkout.incident_504)] = 504
    status[latency >= checkout.timeout] = 504
    latency = np.minimum(latency, checkout.timeout)

    requests = pd.DataFrame({
        "time": (WEEK_START + pd.to_timedelta(np.floor(at * 60), unit="s")).astype("datetime64[s]"),
        "user": table["user"].to_numpy(),
        "host": np.array(HOSTS)[host],
        "latency_ms": np.round(latency, 1),
        "status": status,
        "cache_hit": cache_hit,
    })
    truth = pd.DataFrame({"script": script, "newsletter": newsletter, "tail": tail,
                          "incident": incident, "load": load})
    return RequestsWorld(requests, truth, checkout)


def _handed_requests():
    if "requests" not in _handed:
        _handed["requests"] = requests_world(REQUESTS_SEED)
    return _handed["requests"]


def load_requests():
    """The handed data: one row per request to the checkout API during week 156."""
    return _handed_requests().requests.copy()


def requests_truth():
    """The answer key of the handed requests. For grading only: no log has these columns."""
    return _handed_requests().truth.copy()


# --- The checkout funnel and its experiment ----------------------------------------------
#
# One row per checkout session: a customer opens the checkout and either places an order or
# leaves. The history covers the eight weeks before the test (weeks 149 to 156, from Monday
# 2026-09-14 to Sunday 2026-11-08). The test of the new checkout was launched on Monday
# 2026-11-09, found broken, and launched again on Thursday 2026-11-12.
#
# Planted truth (kept in step with the "Data to generate" table of the plan):
#
# - Customers differ. Each has a pace of visiting and a chance of ordering of their own, so
#   the sessions of one customer are alike and a session is not an independent draw.
# - Business accounts visit more often, order more often and spend more.
# - A weekly cycle: weekends have more sessions and a lower share of them ends in an order.
# - The new checkout (variant B) raises the chance of an order by `lift`, plus a novelty
#   effect that fades, and makes orders slightly smaller.
# - The first launch had a broken split: variant B logged a customer only after the new page
#   had loaded its script, so a share of the customers who left without ordering are missing
#   from B. B is smaller than A, and its conversion looks better than it is.
# - The test itself runs two whole weeks with the same planted lift. Its guardrail: the first
#   payment attempt of a session fails `payment_failure_b` times as often in variant B.
# - The customers have a country, a device and a channel. None of them changes what the new
#   checkout does, so every segment has the same true lift. Business accounts order more often
#   and spend more under both versions.

HISTORY_START = pd.Timestamp("2026-09-14")
HISTORY_DAYS = 56
FIRST_LAUNCH_START = pd.Timestamp("2026-11-09")
FIRST_LAUNCH_DAYS = 3
EXPERIMENT_START = pd.Timestamp("2026-11-12")
EXPERIMENT_DAYS = 14
SEGMENT_COUNTRIES = ["DE", "AT", "CH", "NL", "FR", "PL", "IT", "ES", "BE", "DK"]
SEGMENT_COUNTRY_SHARES = [0.45, 0.12, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03, 0.03, 0.02]


@dataclass(frozen=True)
class Funnel:
    customers: int = 16000                  # Customers who open the checkout now and then
    visits_per_week: float = 0.42           # Sessions per customer and week, on average
    visit_shape: float = 0.6                # Gamma shape of the customers' paces
    business_share: float = 0.06
    business_visits: float = 2.5            # Business accounts visit this many times as often
    conversion: float = 0.30                # Share of sessions that end in an order
    conversion_concentration: float = 2.0   # Beta a + b. Smaller: customers differ more
    business_conversion: float = 1.5        # Odds multiplier of a business account
    day_traffic: tuple = (0.90, 0.85, 0.90, 0.95, 1.05, 1.25, 1.10)     # Monday to Sunday
    day_conversion: tuple = (1.08, 1.05, 1.03, 1.00, 0.97, 0.92, 0.95)
    order_median: float = 42.0              # EUR
    order_sigma: float = 0.6
    business_order: float = 4.0
    lift: float = 0.05                      # Relative lift of variant B in conversion
    novelty: float = 0.08                   # Extra relative lift on the first day of exposure
    novelty_half_life: float = 3.0          # Days
    order_factor: float = 0.97              # Variant B's orders are this much smaller
    lost_share: float = 0.25                # First launch: B loses this share of non-buyers
    payment_failure: float = 0.03           # Sessions with an order whose first payment attempt failed
    payment_failure_no_order: float = 0.015 # The same for sessions that ended without an order
    payment_failure_b: float = 1.5          # Variant B fails this many times as often


@dataclass
class FunnelWorld:
    history: pd.DataFrame        # One row per checkout session of the eight weeks before the test
    first_launch: pd.DataFrame   # The sessions of the broken first launch, with the variant
    experiment: pd.DataFrame     # The sessions of the test itself, two whole weeks
    profiles: pd.DataFrame       # One row per customer: country, device, channel, account type
    customers: pd.DataFrame      # The answer key: one row per customer with pace and chance
    funnel: Funnel


def _customers(funnel, rng):
    business = rng.random(funnel.customers) < funnel.business_share
    pace = rng.gamma(funnel.visit_shape, funnel.visits_per_week / funnel.visit_shape, funnel.customers)
    pace = pace * np.where(business, funnel.business_visits, 1.0)
    a = funnel.conversion * funnel.conversion_concentration
    chance = rng.beta(a, funnel.conversion_concentration - a, funnel.customers)
    odds = chance / (1 - chance) * np.where(business, funnel.business_conversion, 1.0)
    chance = odds / (1 + odds)
    user = np.sort(rng.choice(np.arange(10_000, 80_000), size=funnel.customers, replace=False))
    return pd.DataFrame({"user": user, "business": business, "pace": pace, "chance": chance})


def _sessions(customers, start, days, funnel, rng, variant=None):
    """Checkout sessions of `days` days from `start`. `variant` is an array of "A"/"B" per customer."""
    parts = []
    first_seen = np.full(len(customers), -1)
    for day in range(days):
        date = start + pd.Timedelta(days=day)
        weekday = date.dayofweek
        count = rng.poisson(customers["pace"].to_numpy() / 7 * funnel.day_traffic[weekday])
        who = np.repeat(np.arange(len(customers)), count)
        if len(who) == 0:
            continue
        first_seen[who[first_seen[who] < 0]] = day
        chance = customers["chance"].to_numpy()[who] * funnel.day_conversion[weekday]
        factor = np.ones(len(who))
        if variant is not None:
            exposed = day - first_seen[who]
            lift = funnel.lift + funnel.novelty * 0.5 ** (exposed / funnel.novelty_half_life)
            chance = chance * np.where(variant[who] == "B", 1 + lift, 1.0)
            factor = np.where(variant[who] == "B", funnel.order_factor, 1.0)
        converted = rng.random(len(who)) < np.clip(chance, 0, 0.98)
        value = (funnel.order_median * np.exp(rng.normal(0, funnel.order_sigma, len(who)))
                 * np.where(customers["business"].to_numpy()[who], funnel.business_order, 1.0) * factor)
        seconds = np.sort(rng.integers(7 * 3600, 23 * 3600, len(who)))
        order = rng.permutation(len(who))
        part = pd.DataFrame({"time": date + pd.to_timedelta(seconds, unit="s"),
                             "user": customers["user"].to_numpy()[who[order]],
                             "converted": converted[order],
                             "order_value": np.where(converted[order], np.round(value[order], 2), 0.0)})
        if variant is not None:
            part.insert(2, "variant", variant[who[order]])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def funnel_world(seed, funnel=None):
    """Draw the checkout funnel: the history before the test and the broken first launch.

    Every table has its own random stream, so adding a table later changes none of the others."""
    funnel = funnel or Funnel()
    customers = _customers(funnel, np.random.default_rng([seed, 0]))
    history = _sessions(customers, HISTORY_START, HISTORY_DAYS, funnel, np.random.default_rng([seed, 1]))

    rng = np.random.default_rng([seed, 2])
    variant = np.where(rng.random(len(customers)) < 0.5, "A", "B")
    launch = _sessions(customers, FIRST_LAUNCH_START, FIRST_LAUNCH_DAYS, funnel, rng, variant)
    # The bug: B logs a customer only after its script has loaded. A share of the B customers
    # whose first session ended without an order never show up in the log at all.
    first = launch.drop_duplicates("user")
    at_risk = first.loc[(first["variant"] == "B") & ~first["converted"], "user"].to_numpy()
    lost = at_risk[rng.random(len(at_risk)) < funnel.lost_share]
    launch = launch[~launch["user"].isin(lost)].reset_index(drop=True)
    # The test itself, after the logging was fixed. The customers are dealt again.
    rng = np.random.default_rng([seed, 3])
    variant = np.where(rng.random(len(customers)) < 0.5, "A", "B")
    experiment = _sessions(customers, EXPERIMENT_START, EXPERIMENT_DAYS, funnel, rng, variant)
    # The guardrail has its own stream: did the first payment attempt of the session fail?
    rng = np.random.default_rng([seed, 4])
    chance = np.where(experiment["converted"], funnel.payment_failure, funnel.payment_failure_no_order)
    chance = chance * np.where(experiment["variant"] == "B", funnel.payment_failure_b, 1.0)
    experiment["payment_failed"] = rng.random(len(experiment)) < chance
    # What the shop knows about a customer. Nothing here depends on the variant.
    rng = np.random.default_rng([seed, 5])
    count = len(customers)
    profiles = pd.DataFrame({
        "user": customers["user"].to_numpy(),
        "country": rng.choice(SEGMENT_COUNTRIES, size=count, p=SEGMENT_COUNTRY_SHARES),
        "device": rng.choice(["phone", "desktop", "tablet"], size=count, p=[0.55, 0.37, 0.08]),
        "channel": rng.choice(["direct", "search", "newsletter", "ad", "referral"], size=count,
                              p=[0.34, 0.27, 0.19, 0.13, 0.07]),
        "account": np.where(customers["business"], "business", "private"),
    })
    return FunnelWorld(history, launch, experiment, profiles, customers, funnel)


def _handed_funnel():
    if "funnel" not in _handed:
        _handed["funnel"] = funnel_world(FUNNEL_SEED)
    return _handed["funnel"]


def load_checkout_history():
    """The handed data: one row per checkout session in the eight weeks before the test."""
    return _handed_funnel().history.copy()


def load_first_launch():
    """The handed data: the checkout sessions of the first launch of the test, with the variant."""
    return _handed_funnel().first_launch.copy()


def load_experiment():
    """The handed data: the checkout sessions of the two-week test, with the variant."""
    return _handed_funnel().experiment.copy()


def load_checkout_customers():
    """The handed data: one row per customer of the checkout, with country, device, channel and account type."""
    return _handed_funnel().profiles.copy()


# --- The benchmark --------------------------------------------------------------------
#
# A developer rewrote `price_basket`, the function that prices a basket on a cache miss of
# the checkout. A benchmark starts a fresh process (a launch) and calls the function on the
# same recorded baskets again and again (the iterations). One row is one call.
#
# Planted truth:
#
# - A typical call of the new version takes 10% less time than one of the old version.
# - The new version pauses twice as often (it allocates more), so its slowest 1% of calls
#   is slower than the old version's.
# - The first calls of every launch are slow (warm-up), up to 2.5 times the usual time.
# - Every launch has its own offset (memory layout, the state of the machine). The
#   iterations of one launch share it.
# - The machine drifts during a session: each launch starts from the level of the one
#   before it. The first launch of a session runs on a cold machine and is 12% slower.
# - Now and then, something else is busy on the machine, and a whole launch is 12% to 30%
#   slower.
# - The pull request's own run is one launch of the old version followed by one launch of
#   the new version. Its seed was picked so that the old launch is a busy one.

@dataclass(frozen=True)
class Bench:
    old_ms: float = 40.0                # A typical call of the old version
    new_ratio: float = 0.90             # A typical call of the new version, relative to the old one
    iteration_sigma: float = 0.04       # Spread of the calls inside a launch (log scale)
    warmup_extra: float = 1.5           # The first call takes 1 + this times the usual time
    warmup_calls: float = 20.0          # The extra shrinks by e every this many calls
    pause_old: float = 0.01             # Chance that a call of the old version hits a pause
    pause_new: float = 0.02             # The same for the new version
    pause_median: float = 25.0          # Length of a pause, ms
    pause_sigma: float = 0.5
    launch_sigma: float = 0.025         # Offset of a launch (log scale)
    drift_sigma: float = 0.012          # Step of the machine's drift from launch to launch (log scale)
    cold_first: float = 0.12            # The first launch of a session is this much slower
    busy_chance: float = 0.08           # Chance that something else is busy during a launch
    busy_range: tuple = (1.12, 1.30)    # How much slower a busy launch is


@dataclass
class BenchmarkWorld:
    timings: pd.DataFrame    # The handed data: one row per call (launch, version, iteration, ms)
    truth: pd.DataFrame      # One row per launch: cold, busy, and the factor all its calls share
    bench: Bench


def benchmark_world(seed, order, iterations=1000, bench=None, warm=False):
    """One session of a benchmark: the launches run one after another in the given `order`
    (a list of "old" and "new"). With `warm=True`, a launch that is thrown away has already
    warmed the machine, so no recorded launch is cold."""
    bench = bench or Bench()
    rng = np.random.default_rng(seed)
    count = len(order)
    is_new = np.array([version == "new" for version in order])
    drift = np.cumsum(rng.normal(0, bench.drift_sigma, count))
    offset = rng.normal(0, bench.launch_sigma, count)
    busy = rng.random(count) < bench.busy_chance
    busy_factor = np.where(busy, rng.uniform(*bench.busy_range, count), 1.0)
    cold = np.zeros(count, dtype=bool)
    cold[0] = not warm
    factor = np.exp(drift + offset) * busy_factor * np.where(cold, 1 + bench.cold_first, 1.0)
    base = bench.old_ms * np.where(is_new, bench.new_ratio, 1.0) * factor

    iteration = np.arange(iterations)
    warmup = 1 + bench.warmup_extra * np.exp(-iteration / bench.warmup_calls)
    ms = base[:, None] * warmup[None, :] * np.exp(rng.normal(0, bench.iteration_sigma, (count, iterations)))
    chance = np.where(is_new, bench.pause_new, bench.pause_old)[:, None]
    paused = rng.random((count, iterations)) < chance
    ms = ms + paused * np.exp(rng.normal(np.log(bench.pause_median), bench.pause_sigma, (count, iterations)))
    timings = pd.DataFrame({
        "launch": np.repeat(np.arange(1, count + 1), iterations),
        "version": np.repeat(np.array(order), iterations),
        "iteration": np.tile(iteration + 1, count),
        "ms": ms.ravel().round(3),
    })
    truth = pd.DataFrame({"launch": np.arange(1, count + 1), "version": order, "cold": cold,
                          "busy": busy, "factor": factor})
    return BenchmarkWorld(timings, truth, bench)


def paired_order(seed, pairs):
    """A run order for `pairs` pairs of launches. A coin decides which version of a pair goes first."""
    rng = np.random.default_rng(seed)
    order = []
    for _ in range(pairs):
        order += ["old", "new"] if rng.random() < 0.5 else ["new", "old"]
    return order


PULL_REQUEST_STREAM = 1452    # Picked so that the old launch is busy and the claim is 30%


def _handed_benchmark():
    if "benchmark" not in _handed:
        pairs = benchmark_world([BENCHMARK_SEED, 2], paired_order([BENCHMARK_SEED, 3], 20), warm=True)
        pairs.timings.insert(1, "pair", (pairs.timings["launch"] + 1) // 2)
        _handed["benchmark"] = {
            "pull_request": benchmark_world([BENCHMARK_SEED, PULL_REQUEST_STREAM], ["old", "new"], iterations=10_000),
            "same_version": benchmark_world([BENCHMARK_SEED, 1], ["old"] * 21),
            "pairs": pairs,
        }
    return _handed["benchmark"]



def load_pull_request_benchmark():
    """The handed data: the run behind the pull request, one launch per version, old first."""
    return _handed_benchmark()["pull_request"].timings.copy()


def load_same_version_benchmark():
    """The handed data: 21 launches of the old version in one session."""
    return _handed_benchmark()["same_version"].timings.copy()


def load_benchmark():
    """The handed data: 20 pairs of launches, one of each version, in a random order inside the pair."""
    return _handed_benchmark()["pairs"].timings.copy()


# --- The load test --------------------------------------------------------------------
#
# The shop's API under a load test (all of its requests, of which the checkout is a small
# part). A request waits for one of the service's threads, the thread does the service's own work and then calls the login provider,
# and the response goes out when the provider has answered. One row is one request.
#
# Planted truth:
#
# - The load rises in steps of one minute: 100, 200, 300, 400 and 500 requests per second.
# - With the mocked provider, the service can take about 680 requests per second (40
#   threads, 59 ms per request on average). The mock sleeps for a time drawn from the
#   provider's latencies and has no limit of its own.
# - The real provider handles 14 calls at a time, about 365 per second. Past that, its
#   queue grows, the calls hold the service's threads, and the service's own queue fills.
# - A request that finds the queue full (800 waiting) gets a 503 within 2 ms.
# - In the last step, the service freezes for 4 seconds (one stop of the whole process).
# - The first seconds of the test are slow (warm-up).
# - The closed generator has 100 virtual users. Each sends its next request one pacing
#   interval after its previous one, or when the previous response is back, whichever is
#   later. The open generator sends on a fixed schedule and waits for nobody.

@dataclass(frozen=True)
class LoadTest:
    steps: tuple = (100, 200, 300, 400, 500)   # Requests per second
    step_seconds: float = 60.0
    threads: int = 40
    queue_limit: int = 800
    own_median: float = 0.018           # The service's own work, seconds
    own_sigma: float = 0.5
    provider_median: float = 0.032      # One call of the login provider, seconds
    provider_sigma: float = 0.6
    provider_servers: int = 14          # How many calls the real provider handles at a time
    rejection: float = 0.002            # A 503 comes back this fast
    stall_start: float = 272.0          # Seconds into the test
    stall_length: float = 4.0
    warmup_extra: float = 2.0
    warmup_seconds: float = 4.0
    users: int = 100                    # Virtual users of the closed generator
    stalls: tuple = ()                  # (start, length) pairs. Empty: the one stall above
    arrivals: str = "even"              # The open generator's schedule: "even" gaps or "random" ones


@dataclass
class LoadTestWorld:
    requests: pd.DataFrame   # The handed data: one row per request that was sent
    load_test: LoadTest


def load_test_world(seed, generator="open", provider="mock", load_test=None):
    """One run of the load test, recorded by a "closed" or an "open" generator, against the
    "mock" of the login provider or the "real" one."""
    cfg = load_test or LoadTest()
    rng = np.random.default_rng(seed)
    end = cfg.step_seconds * len(cfg.steps)
    stalls = sorted(cfg.stalls or ((cfg.stall_start, cfg.stall_length),))

    def to_work(wall):       # The service's clock stops during a stall
        return wall - sum(min(max(wall - start, 0.0), length) for start, length in stalls)

    def to_wall(work):
        wall = work
        for start, length in stalls:
            if wall > start:
                wall += length
        return wall

    def rate_at(wall):
        return cfg.steps[min(int(wall // cfg.step_seconds), len(cfg.steps) - 1)]

    events, counter = [], 0

    def push(time, kind, request):
        nonlocal counter
        heapq.heappush(events, (time, counter, kind, request))
        counter += 1

    sent, users, answered, status = [], [], [], []

    def send(wall, user):
        request = len(sent)
        sent.append(wall)
        users.append(user)
        answered.append(np.nan)
        status.append(0)
        push(to_work(wall), "arrive", request)

    if generator == "open":
        wall = 0.0
        while wall < end:
            send(wall, -1)
            wall += 1 / rate_at(wall) if cfg.arrivals == "even" else rng.exponential(1 / rate_at(wall))
    else:
        for user in range(cfg.users):
            send(user / cfg.users / cfg.steps[0] * cfg.users, user)      # Spread over the first interval

    free_threads, waiting = cfg.threads, deque()
    provider_free, provider_waiting = cfg.provider_servers, deque()

    def start(time, request):
        warm = 1 + cfg.warmup_extra * np.exp(-to_wall(time) / cfg.warmup_seconds)
        push(time + warm * rng.lognormal(np.log(cfg.own_median), cfg.own_sigma), "own_done", request)

    def call_provider(time, request):
        push(time + rng.lognormal(np.log(cfg.provider_median), cfg.provider_sigma), "provider_done", request)

    def respond(time, request, code):
        wall = to_wall(time)
        answered[request], status[request] = wall, code
        user = users[request]
        if user >= 0:                                         # A virtual user sends its next request
            following = max(wall, sent[request] + cfg.users / rate_at(sent[request]))
            if following < end:
                send(following, user)

    while events:
        time, _, kind, request = heapq.heappop(events)
        if kind == "arrive":
            if free_threads > 0:
                free_threads -= 1
                start(time, request)
            elif len(waiting) < cfg.queue_limit:
                waiting.append(request)
            else:
                push(time + cfg.rejection, "rejected", request)
        elif kind == "rejected":
            respond(time, request, 503)
        elif kind == "own_done":
            if provider == "mock":
                call_provider(time, request)
            elif provider_free > 0:
                provider_free -= 1
                call_provider(time, request)
            else:
                provider_waiting.append(request)
        else:                                                 # The provider answered
            if provider == "real":
                if provider_waiting:
                    call_provider(time, provider_waiting.popleft())
                else:
                    provider_free += 1
            respond(time, request, 200)
            if waiting:
                start(time, waiting.popleft())
            else:
                free_threads += 1

    table = pd.DataFrame({"sent": np.round(sent, 4), "user": users,
                          "step": [rate_at(wall) for wall in sent],
                          "latency_ms": np.round(1000 * (np.array(answered) - np.array(sent)), 1),
                          "status": status})
    if generator == "open":
        table = table.drop(columns="user")
    return LoadTestWorld(table.sort_values("sent").reset_index(drop=True), cfg)


def _handed_load_test():
    if "load_test" not in _handed:
        _handed["load_test"] = {
            "report": load_test_world([LOAD_TEST_SEED, 0], "closed", "mock"),
            "open": load_test_world([LOAD_TEST_SEED, 1], "open", "mock"),
            "real": load_test_world([LOAD_TEST_SEED, 2], "open", "real"),
        }
    return _handed["load_test"]


def load_load_test_report():
    """The handed data: the load test behind the report, with 100 virtual users and the mocked provider."""
    return _handed_load_test()["report"].requests.copy()


def load_load_test():
    """The handed data: the same test with requests sent on a fixed schedule."""
    return _handed_load_test()["open"].requests.copy()


def load_load_test_real_dependency():
    """The handed data: the fixed schedule against the login provider's test environment."""
    return _handed_load_test()["real"].requests.copy()


# --- The capacity test and the traffic of the sale (the chapter "How much traffic can we handle?") ---
#
# The capacity test is the load test above with finer steps against the login provider's
# test environment. Every step lasts three minutes. The generator is an open one, and it
# sends at random moments with the step's rate as their average, the way customers arrive.
#
# Planted truth:
#
# - The provider's test environment handles 14 calls at a time, about 365 per second, so
#   the step at 375 requests per second is past the limit.
# - The service still freezes for 4 seconds now and then. The freezes come at random, one
#   per 10 minutes on average, and CAPACITY_STREAM was picked so that the test has three
#   of them, none in the steps from 340 up.
#
# The traffic is the number of requests to the API per minute since the sale began, with a
# daily cycle, busier weekends, and three newsletters that went to a part of the list.
# A newsletter to the whole list adds about 260 requests per second at its top.

CAPACITY_STEPS = (100, 150, 200, 250, 300, 325, 340, 350, 360, 375)
CAPACITY_STEP_SECONDS = 180.0
CAPACITY_STREAM = 23
FREEZE_EVERY = 600.0          # Seconds between two freezes, on average
SALE_START = pd.Timestamp("2026-11-27")
SALE_DAYS_SO_FAR = 17
NEWSLETTERS = (("2026-12-01 10:00", 0.30), ("2026-12-05 10:00", 0.45), ("2026-12-10 10:00", 0.60))
NEWSLETTER_FULL_LIST = 260.0  # Requests per second that a newsletter to everybody adds at its top


def capacity_freezes(stream=None):
    """When the service freezes during the capacity test: seconds into the test."""
    rng = np.random.default_rng([LOAD_TEST_SEED, 10, CAPACITY_STREAM if stream is None else stream])
    end, time, starts = CAPACITY_STEP_SECONDS * len(CAPACITY_STEPS), 0.0, []
    while True:
        time += rng.exponential(FREEZE_EVERY)
        if time >= end - 10:
            return tuple(round(start, 1) for start in starts)
        starts.append(time)
        time += 4.0


def capacity_test_world(seed, stream=None, arrivals="random"):
    cfg = LoadTest(steps=CAPACITY_STEPS, step_seconds=CAPACITY_STEP_SECONDS,
                   stalls=tuple((start, 4.0) for start in capacity_freezes(stream)), arrivals=arrivals)
    return load_test_world(seed, "open", "real", cfg)


def load_capacity_test():
    """The handed data: ten load steps of three minutes against the provider's test environment."""
    if "capacity_test" not in _handed:
        _handed["capacity_test"] = capacity_test_world([LOAD_TEST_SEED, 3])
    return _handed["capacity_test"].requests.copy()


def load_capacity_test_evenly_spaced():
    """The handed data: the same test with the requests of a step sent at equal gaps."""
    if "capacity_test_even" not in _handed:
        _handed["capacity_test_even"] = capacity_test_world([LOAD_TEST_SEED, 4], arrivals="even")
    return _handed["capacity_test_even"].requests.copy()


def sale_traffic_world(seed):
    """Requests to the shop's API per minute since the sale began."""
    rng = np.random.default_rng(seed)
    minutes = pd.date_range(SALE_START, periods=SALE_DAYS_SO_FAR * 24 * 60, freq="min")
    hour = (minutes.hour + minutes.minute / 60).to_numpy()
    shape = (8 + 50 * np.exp(-((hour - 12.5) / 2.6) ** 2) + 85 * np.exp(-((hour - 20.5) / 1.9) ** 2)
             + 12 * np.exp(-((hour - 8.5) / 1.2) ** 2))
    weekend = np.where(minutes.dayofweek >= 5, 1.15, 1.0)
    day_noise = rng.lognormal(0, 0.06, SALE_DAYS_SO_FAR)[(minutes - SALE_START).days]
    rate = shape * weekend * day_noise
    for sent_at, share in NEWSLETTERS:
        since = (minutes - pd.Timestamp(sent_at)).total_seconds().to_numpy() / 60
        wave = np.where(since >= 0, (1 - np.exp(-since / 3)) * np.exp(-since / 35), 0.0)
        rate = rate + NEWSLETTER_FULL_LIST * share * rng.lognormal(0, 0.05) * wave / 0.727
    rate = rate * rng.lognormal(0, 0.03, len(minutes))
    return pd.DataFrame({"minute": minutes, "requests": rng.poisson(60 * rate)})


def load_sale_traffic():
    """The handed data: requests to the shop's API per minute since the sale began."""
    if "sale_traffic" not in _handed:
        _handed["sale_traffic"] = sale_traffic_world([LOAD_TEST_SEED, 20])
    return _handed["sale_traffic"].copy()


def load_newsletters():
    """The handed data: when the newsletters of the sale went out, and to what share of the list."""
    return pd.DataFrame({"sent_at": [pd.Timestamp(sent_at) for sent_at, _ in NEWSLETTERS],
                         "share_of_list": [share for _, share in NEWSLETTERS]})


# --- A month of the API's metrics (the chapter "Should this page someone?") ---
#
# One row per minute for four weeks: the requests the API answered and how many of them
# failed. The incident log and the log of the controller's repairs come with it.
#
# Planted truth:
#
# - Traffic has the daily and weekly cycle of the sale, and three newsletters push it up.
# - 0.3% of the requests fail on a normal minute.
# - Ten times, a routing rule goes missing and half of the requests fail, until the
#   controller repairs it at its next check, one or two minutes later.
# - Four incidents: an outage in the afternoon (40% of the requests fail for 35 minutes), a
#   routing rule that the controller doesn't repair at night (45% for 30 minutes), a slow
#   burn in the evening (0.8% for five hours, which never crosses a threshold of 1%), and a
#   drop of traffic at midday with no errors at all (requests fall by 40% for 25 minutes).

ALERTS_SEED = 20261222
METRICS_START = pd.Timestamp("2026-11-16")
METRICS_DAYS = 28
INCIDENTS = (("2026-11-25 14:20", 35, "outage"), ("2026-12-02 11:30", 25, "traffic drop"),
             ("2026-12-04 03:10", 30, "routing rule not repaired"), ("2026-12-08 18:00", 300, "slow burn"))


@dataclass
class AlertsWorld:
    metrics: pd.DataFrame      # The handed data: minute, requests, errors
    incidents: pd.DataFrame    # The handed data: the incident log
    repairs: pd.DataFrame      # The handed data: the controller's log of repaired routing rules


def alerts_world(seed):
    rng = np.random.default_rng(seed)
    minutes = pd.date_range(METRICS_START, periods=METRICS_DAYS * 24 * 60, freq="min")
    hour = (minutes.hour + minutes.minute / 60).to_numpy()
    shape = (8 + 50 * np.exp(-((hour - 12.5) / 2.6) ** 2) + 85 * np.exp(-((hour - 20.5) / 1.9) ** 2)
             + 12 * np.exp(-((hour - 8.5) / 1.2) ** 2))
    weekend = np.where(minutes.dayofweek >= 5, 1.15, 1.0)
    day_noise = rng.lognormal(0, 0.06, METRICS_DAYS)[(minutes - METRICS_START).days]
    rate = shape * weekend * day_noise
    for sent_at, share in NEWSLETTERS:
        since = (minutes - pd.Timestamp(sent_at)).total_seconds().to_numpy() / 60
        wave = np.where(since >= 0, (1 - np.exp(-since / 3)) * np.exp(-since / 35), 0.0)
        rate = rate + NEWSLETTER_FULL_LIST * share * rng.lognormal(0, 0.05) * wave / 0.727
    rate = rate * rng.lognormal(0, 0.03, len(minutes))
    failing = np.full(len(minutes), 0.003)

    def window(start, length):
        first = int((pd.Timestamp(start) - METRICS_START).total_seconds() // 60)
        return slice(first, first + length)

    taken = np.zeros(len(minutes), dtype=bool)
    for start, length, kind in INCIDENTS:
        span = window(start, length)
        taken[span.start - 120:span.stop + 120] = True
        if kind == "outage":
            failing[span] = 0.40
        elif kind == "routing rule not repaired":
            failing[span] = 0.45
        elif kind == "slow burn":
            failing[span] = 0.008
        else:
            rate[span] *= 0.6
    repairs = []
    while len(repairs) < 10:
        first = int(rng.integers(7 * 24 * 60, len(minutes) - 10))
        if taken[first - 30:first + 30].any():
            continue
        length = int(rng.integers(1, 3))
        failing[first:first + length] = rng.uniform(0.4, 0.6)
        taken[first - 30:first + 30] = True
        repairs.append((minutes[first + length], length))
    requests = rng.poisson(60 * rate)
    metrics = pd.DataFrame({"minute": minutes, "requests": requests, "errors": rng.binomial(requests, failing)})
    incidents = pd.DataFrame([{"start": pd.Timestamp(start), "end": pd.Timestamp(start) + pd.Timedelta(minutes=length),
                               "what": kind} for start, length, kind in INCIDENTS])
    repairs = pd.DataFrame(sorted(repairs), columns=["repaired_at", "minutes_broken"])
    return AlertsWorld(metrics, incidents, repairs)


def _handed_alerts():
    if "alerts" not in _handed:
        _handed["alerts"] = alerts_world(ALERTS_SEED)
    return _handed["alerts"]


def load_api_metrics():
    """The handed data: requests and errors of the shop's API per minute, for four weeks."""
    return _handed_alerts().metrics.copy()


def load_incident_log():
    """The handed data: the incidents that the team wrote up in those four weeks."""
    return _handed_alerts().incidents.copy()


def load_repairs():
    """The handed data: every time the controller found a routing rule missing and restored it."""
    return _handed_alerts().repairs.copy()


# --- The chapter "How many errors were there?" (#sampling)

SAMPLING_SEED = 20261242      # Picked so that the 1% sample has three rows of the coupon error and none of the gift-card error
LOG_EVENING = pd.Timestamp("2026-12-15 18:00")
LOG_HOURS = 6
LOG_REQUESTS = 1_100_000
LOG_USERS = 40_000
SAMPLE_RATE = 0.01
SLOW_MS = 1000.0              # The tail sampler keeps every request that is slower than this


def sampling_world(seed):
    """The full request log of one evening. The shop never stored it: the pipeline kept samples."""
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.uniform(0, LOG_HOURS * 3600, LOG_REQUESTS))
    appetite = rng.lognormal(0, 1.0, LOG_USERS)                     # A few users send most of the requests
    user = rng.choice(LOG_USERS, size=LOG_REQUESTS, p=appetite / appetite.sum())
    latency = rng.lognormal(np.log(120), 0.5, LOG_REQUESTS)
    slow = rng.random(LOG_REQUESTS) < 0.008
    latency[slow] = rng.lognormal(np.log(1500), 0.4, slow.sum())
    error = np.full(LOG_REQUESTS, "", dtype=object)
    error[rng.random(LOG_REQUESTS) < 0.003] = "internal_error"

    def planted(code, users, extra_tries, first_hour, last_hour):
        """`users` customers hit the bug, and each tries again a few times within minutes."""
        rows = []
        for one in rng.choice(LOG_USERS, size=users, replace=False):
            at = rng.uniform(first_hour * 3600, last_hour * 3600)
            for attempt in range(1 + rng.poisson(extra_tries)):
                rows.append((at + attempt * rng.uniform(5, 90), one, rng.lognormal(np.log(80), 0.3), code))
        return rows

    bugs = planted("coupon_crash", 100, 2.0, 3.0, 4.5) + planted("gift_card_crash", 25, 0.6, 0.0, 6.0)
    log = pd.DataFrame({"seconds": np.concatenate([seconds, [row[0] for row in bugs]]),
                        "user_id": np.concatenate([user, [row[1] for row in bugs]]) + 100_000,
                        "latency_ms": np.concatenate([latency, [row[2] for row in bugs]]).round(1),
                        "error": np.concatenate([error, np.array([row[3] for row in bugs], dtype=object)])})
    log = log.sort_values("seconds", kind="stable").reset_index(drop=True)
    log.insert(0, "time", LOG_EVENING + pd.to_timedelta(log.pop("seconds").round(3), unit="s"))
    log["status"] = np.where(log["error"] == "", 200, 500)
    kept = rng.random(len(log)) < SAMPLE_RATE
    in_tail_sample = (log["status"] == 500) | (log["latency_ms"] > SLOW_MS) | (rng.random(len(log)) < SAMPLE_RATE)
    return log, kept, in_tail_sample.to_numpy()


def _handed_log():
    if "log" not in _handed:
        _handed["log"] = sampling_world(SAMPLING_SEED)
    return _handed["log"]


def load_log_sample():
    """The handed data: the 1% of the evening's requests that the logging pipeline kept."""
    log, kept, _ = _handed_log()
    return log[kept].reset_index(drop=True)


def load_tail_sample():
    """The handed data: the tracing system's sample. Every failed or slow request, and 1% of the others."""
    log, _, in_tail_sample = _handed_log()
    return log[in_tail_sample].reset_index(drop=True)


def load_full_log():
    """The evening's whole log, which only the generator has. The chapter uses it to check its estimates."""
    return _handed_log()[0].copy()


# --- The chapter "It passed 20 times. Is it fixed?" (#flaky-tests)

FLAKY_SEED = 20261695         # Picked so that 38 of the 380 old runs failed and the 20 runs on the fix branch passed
FLAKY_TEST = "test_checkout_applies_coupon"
FLAKY_BEFORE, FLAKY_BRANCH, FLAKY_AFTER = 380, 20, 300
FLAKY_RATE_BEFORE = 0.10      # The test had two causes of failure
FLAKY_RATE_AFTER = 0.02       # The fix removed one of them


def flaky_world(seed):
    """Every CI run of one test: six weeks before the fix, 20 runs on the fix's branch, five weeks after the merge."""
    rng = np.random.default_rng(seed)
    phases = [("before the fix", FLAKY_BEFORE, FLAKY_RATE_BEFORE, "2026-11-02", 42),
              ("fix branch", FLAKY_BRANCH, FLAKY_RATE_AFTER, "2026-12-14 09:00", 0.25),
              ("after the merge", FLAKY_AFTER, FLAKY_RATE_AFTER, "2026-12-15", 33)]
    parts = []
    for phase, runs, rate, start, days in phases:
        at = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.uniform(0, days * 86400, runs)).round(), unit="s")
        parts.append(pd.DataFrame({"finished_at": at, "phase": phase, "passed": rng.random(runs) >= rate}))
    history = pd.concat(parts, ignore_index=True)
    history.insert(0, "test", FLAKY_TEST)
    return history


def _handed_flaky():
    if "flaky" not in _handed:
        _handed["flaky"] = flaky_world(FLAKY_SEED)
    return _handed["flaky"]


def load_test_runs():
    """The handed data: the CI runs of the flaky test up to the 20 green runs on the fix's branch."""
    history = _handed_flaky()
    return history[history["phase"] != "after the merge"].reset_index(drop=True)


def load_test_runs_after_merge():
    """The five weeks after the merge, which the developer didn't have when the ticket was closed."""
    history = _handed_flaky()
    return history[history["phase"] == "after the merge"].reset_index(drop=True)


# --- The chapter "Is the new prompt better?" (#llm-evals)

EVAL_SEED = 20261799          # Picked so that the first run scores 39 of 50 for the old prompt and 42 of 50 for the new one
EVAL_ARTICLES = 10           # Help-center articles that the questions were written from
EVAL_QUESTIONS = 5            # Questions per article
EVAL_RUNS = 5


def eval_world(seed, articles=EVAL_ARTICLES, runs=EVAL_RUNS):
    """The support assistant answers every question `runs` times with each prompt, and people grade the answers.

    A question has a chance to be answered correctly that depends on its article, on the question
    and on the prompt. The answers are sampled, so the same prompt can pass a question in one run
    and fail it in the next. On an endless supply of questions, the new prompt is about three points better.
    """
    rng = np.random.default_rng(seed)
    article = np.repeat(np.arange(1, articles + 1), EVAL_QUESTIONS)
    topic = rng.normal(0, 0.9, articles)[article - 1]
    question = rng.normal(0, 1.2, len(article))
    reacts = rng.normal(0.25, 0.7, len(article))             # How the question takes the new prompt
    chance = {"old": 1 / (1 + np.exp(-(1.75 + topic + question))),
              "new": 1 / (1 + np.exp(-(1.75 + topic + question + reacts)))}
    rows = []
    for run in range(1, runs + 1):
        for prompt in ["old", "new"]:
            passed = rng.random(len(article)) < chance[prompt]
            rows.append(pd.DataFrame({"example": np.arange(1, len(article) + 1), "article": article,
                                      "prompt": prompt, "run": run, "passed": passed}))
    return pd.concat(rows, ignore_index=True), chance


def _handed_eval():
    if "eval" not in _handed:
        _handed["eval"] = eval_world(EVAL_SEED)
    return _handed["eval"]


def load_eval_run():
    """The handed data: one graded run of both prompts on the 50 examples of the eval set."""
    results = _handed_eval()[0]
    return results[results["run"] == 1].drop(columns="run").reset_index(drop=True)


def load_eval_runs():
    """The handed data: five graded runs of both prompts on the same 50 examples."""
    return _handed_eval()[0].copy()


# --- The chapter "Can we trust the score?" (#eval-trust)

TRUST_SEED = 20261400
JUDGE_PASSES_GOOD = 0.93      # The judge passes a correct answer this often
JUDGE_PASSES_BAD = 0.30       # ...and a wrong answer this often
BIG_EVAL = 400
VARIANTS = 20


def _judge(rng, correct):
    return np.where(correct, rng.random(len(correct)) < JUDGE_PASSES_GOOD, rng.random(len(correct)) < JUDGE_PASSES_BAD)


def trust_world(seed):
    """The eval after the team grew it to 400 examples and handed the grading to an LLM judge."""
    rng = np.random.default_rng(seed)
    # 200 answers that people graded and the judge graded too.
    correct = rng.random(200) < 0.80
    calibration = pd.DataFrame({"answer": np.arange(1, 201), "people": correct, "judge": _judge(rng, correct)})
    # Both prompts on the 400 examples, graded by the judge only. The new prompt is five points better.
    ease = rng.beta(4, 1.2, BIG_EVAL)
    chance = {"old": np.clip(ease * 0.78 / ease.mean(), 0, 1), "new": np.clip(ease * 0.83 / ease.mean(), 0, 1)}
    parts = []
    for prompt in ["old", "new"]:
        correct = rng.random(BIG_EVAL) < chance[prompt]
        parts.append(pd.DataFrame({"example": np.arange(1, BIG_EVAL + 1), "prompt": prompt,
                                   "correct": correct, "judge": _judge(rng, correct)}))
    judged = pd.concat(parts, ignore_index=True)
    # Twenty variants of the prompt that are all as good as the old one, on the eval set and on 400 fresh examples.
    fresh_ease = rng.beta(4, 1.2, BIG_EVAL)
    fresh_chance = np.clip(fresh_ease * 0.78 / fresh_ease.mean(), 0, 1)
    rows = []
    for variant in range(1, VARIANTS + 1):
        rows.append({"variant": variant,
                     "eval set": int(_judge(rng, rng.random(BIG_EVAL) < chance["old"]).sum()),
                     "fresh examples": int(_judge(rng, rng.random(BIG_EVAL) < fresh_chance).sum())})
    variants = pd.DataFrame(rows)
    # 200 questions that customers really asked, answered with the new prompt and graded by people.
    real = pd.DataFrame({"question": np.arange(1, 201), "passed": rng.random(200) < 0.70})
    return calibration, judged, variants, real


def _handed_trust():
    if "trust" not in _handed:
        _handed["trust"] = trust_world(TRUST_SEED)
    return _handed["trust"]


def load_judge_calibration():
    """The handed data: 200 answers graded by people and by the LLM judge."""
    return _handed_trust()[0].copy()


def load_judged_eval():
    """The handed data: both prompts on 400 examples, graded by the judge."""
    return _handed_trust()[1].drop(columns="correct")


def load_judged_eval_truth():
    """The same rows with the grade that people would have given, which only the generator has."""
    return _handed_trust()[1].copy()


def load_prompt_variants():
    """The handed data: the judge's pass counts of twenty prompt variants on the eval set and on 400 fresh examples."""
    return _handed_trust()[2].copy()


def load_real_questions():
    """The handed data: 200 questions from real conversations, answered with the new prompt and graded by people."""
    return _handed_trust()[3].copy()
