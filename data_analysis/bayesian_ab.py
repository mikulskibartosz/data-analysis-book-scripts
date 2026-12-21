"""The code of the chapter "What is the probability that B is better?" (#bayesian-ab), in the chapter's order.

Run it from the blog directory:

    _books/files/ml.sh python _books/files/data_analysis/bayesian_ab.py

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
NEVER = 999


def show(title, value):
    print(f"\n--- {title}")
    print(value.to_markdown() if hasattr(value, "to_markdown") else value)


# --- The result of the test, per customer -------------------------------------------------------

test = shop_data.load_experiment()
customers = test.groupby("user").agg(variant=("variant", "first"), ordered=("converted", "max"))
counts = customers.groupby("variant")["ordered"].agg(["size", "sum"])
show("Customers and customers who ordered", counts)
N_A, ORDERED_A = int(counts.loc["A", "size"]), int(counts.loc["A", "sum"])
N_B, ORDERED_B = int(counts.loc["B", "size"]), int(counts.loc["B", "sum"])
show("Chi-square p", stats.chi2_contingency([[ORDERED_A, N_A - ORDERED_A], [ORDERED_B, N_B - ORDERED_B]], correction=False).pvalue)

# --- Keep the worlds that produced our data -----------------------------------------------------

rng = np.random.default_rng(41)
WORLDS = 10_000_000
world_rates = rng.random(WORLDS)                        # Before the data: any rate between 0 and 1
world_orders = rng.binomial(N_A, world_rates)           # Every world runs its own test of 3,378 customers
kept_rates = world_rates[world_orders == ORDERED_A]     # Keep the worlds that got exactly our result
show("Worlds kept", len(kept_rates))
show("Kept rates: mean and middle 95%", (kept_rates.mean(), np.percentile(kept_rates, [2.5, 97.5])))

# --- The same on a grid -------------------------------------------------------------------------

rates = np.linspace(0.001, 0.999, 999)
prior = np.ones(len(rates)) / len(rates)         # Every rate equally plausible before the data
posterior = np.empty(len(rates))
for i, rate in enumerate(rates):
    likelihood = stats.binom.pmf(ORDERED_A, N_A, rate)       # How often this rate produces our data
    posterior[i] = prior[i] * likelihood
posterior = posterior / posterior.sum()
show("Grid: most plausible rate, mean rate", (rates[posterior.argmax()], (rates * posterior).sum()))
cumulative = np.cumsum(posterior)
show("Grid: middle 95%", (rates[np.searchsorted(cumulative, 0.025)], rates[np.searchsorted(cumulative, 0.975)]))
show("Grid: probability that the rate is above 0.45", posterior[rates > 0.45].sum())

posterior_a = stats.beta(1 + ORDERED_A, 1 + N_A - ORDERED_A)
posterior_b = stats.beta(1 + ORDERED_B, 1 + N_B - ORDERED_B)
show("Beta shortcut for A: mean and middle 95%", (posterior_a.mean(), posterior_a.ppf([0.025, 0.975])))
show("Beta shortcut for B: mean and middle 95%", (posterior_b.mean(), posterior_b.ppf([0.025, 0.975])))

fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.linspace(0.38, 0.52, 560)
ax.hist(kept_rates, bins=np.arange(0.38, 0.4601, 0.004), density=True, color=MUTED, label="Worlds that produced 1,414 of 3,378")
ax.plot(x, posterior_a.pdf(x), color=SERIES[0], linewidth=2, label="Old checkout (A)")
ax.plot(x, posterior_b.pdf(x), color=HIGHLIGHT, linewidth=2, label="New checkout (B)")
ax.set_xlabel("Share of customers who order")
ax.set_ylabel("Plausibility (density)")
ax.set_xlim(0.38, 0.52)
ax.legend(loc="upper right")
save_for_book(fig, "bayesian-ab-two-posteriors", images_dir=IMAGES_DIR)

# --- Two groups ---------------------------------------------------------------------------------

rng = np.random.default_rng(42)
DRAWS = 100_000
better = 0
lifts = np.empty(DRAWS)
for i in range(DRAWS):
    rate_a = rng.beta(1 + ORDERED_A, 1 + N_A - ORDERED_A)     # One plausible rate for each page
    rate_b = rng.beta(1 + ORDERED_B, 1 + N_B - ORDERED_B)
    lifts[i] = rate_b / rate_a - 1
    if rate_b > rate_a:
        better += 1
show("Probability that B is better", better / DRAWS)
show("Probability that the lift is above 5%, above 8.1%", ((lifts > 0.05).mean(), (lifts > 0.081).mean()))
show("Lift: mean and middle 95% (the credible interval)", (lifts.mean(), np.percentile(lifts, [2.5, 97.5])))
show("One minus half the chi-square p", 1 - 0.06495456406432398 / 2)

# --- What it costs to be wrong ------------------------------------------------------------------

rng = np.random.default_rng(43)
rate_a = rng.beta(1 + ORDERED_A, 1 + N_A - ORDERED_A, DRAWS)
rate_b = rng.beta(1 + ORDERED_B, 1 + N_B - ORDERED_B, DRAWS)
loss_if_we_ship_b = np.maximum(rate_a - rate_b, 0)           # Points of conversion lost when A was better
loss_if_we_keep_a = np.maximum(rate_b - rate_a, 0)
show("Expected loss in percentage points: ship B, keep A", (100 * loss_if_we_ship_b.mean(), 100 * loss_if_we_keep_a.mean()))
show("The same in customers who order per two weeks (6,657 customers)",
     (loss_if_we_ship_b.mean() * (N_A + N_B), loss_if_we_keep_a.mean() * (N_A + N_B)))
show("When B is worse (share of draws), by how many points on average", ((rate_a > rate_b).mean(), 100 * (rate_a - rate_b)[rate_a > rate_b].mean()))

# --- The prior ----------------------------------------------------------------------------------

base_rates = np.linspace(0.36, 0.48, 241)
candidate_lifts = np.linspace(-0.20, 0.30, 501)


def lift_posterior(prior_width, ordered_a=ORDERED_A, n_a=N_A, ordered_b=ORDERED_B, n_b=N_B):
    """The plausibility of every candidate lift, on a grid of base rates and lifts.

    Before the data, a lift comes from a bell curve around 0 with the given width. None: every lift is equally plausible."""
    plausibility = np.empty(len(candidate_lifts))
    for i, lift in enumerate(candidate_lifts):
        prior = 1.0 if prior_width is None else stats.norm.pdf(lift, 0, prior_width)
        likelihood = (stats.binom.pmf(ordered_a, n_a, base_rates)
                      * stats.binom.pmf(ordered_b, n_b, base_rates * (1 + lift)))       # For every base rate
        plausibility[i] = prior * likelihood.sum()
    return plausibility / plausibility.sum()


rows = []
posteriors = {}
for name, width in [("any lift is equally plausible", None), ("mild: 95% of changes within ±20%", 0.10),
                    ("skeptical: 95% within ±10%", 0.05), ("very skeptical: 95% within ±4%", 0.02)]:
    plausibility = lift_posterior(width)
    posteriors[name] = plausibility
    cumulative = np.cumsum(plausibility)
    rows.append({"before the data": name, "P(B better)": plausibility[candidate_lifts > 0].sum(),
                 "P(lift > 5%)": plausibility[candidate_lifts > 0.05].sum(),
                 "expected lift": (plausibility * candidate_lifts).sum(),
                 "low": candidate_lifts[np.searchsorted(cumulative, 0.025)],
                 "high": candidate_lifts[np.searchsorted(cumulative, 0.975)]})
show("The lift under four priors", pd.DataFrame(rows).set_index("before the data").round(3))

fig, ax = plt.subplots(figsize=(9, 4.2))
for (name, plausibility), color in zip(posteriors.items(), [MUTED, SERIES[0], HIGHLIGHT, SERIES[1]]):
    ax.plot(100 * candidate_lifts, plausibility / (candidate_lifts[1] - candidate_lifts[0]) / 100, color=color, linewidth=2, label=name)
ax.axvline(0, color=MUTED, linewidth=1)
ax.set_xlim(-8, 16)
ax.set_xlabel("Lift of the share of customers who order (%)")
ax.set_ylabel("Plausibility after the data (density)")
ax.legend(title="Before the data")
save_for_book(fig, "bayesian-ab-priors", images_dir=IMAGES_DIR)

# The prior, checked with worlds: draw the lift from the skeptical prior, run the test, keep what looks like ours
rng = np.random.default_rng(44)
WORLDS = 400_000
true_lift = rng.normal(0, 0.05, WORLDS)
world_a = rng.binomial(N_A, 0.4186, WORLDS) / N_A
world_b = rng.binomial(N_B, np.clip(0.4186 * (1 + true_lift), 0, 1), WORLDS) / N_B
measured = world_b / world_a - 1
like_ours = (measured > 0.049) & (measured < 0.059)
show("Worlds with a measured lift between 4.9% and 5.9%", int(like_ours.sum()))
show("Their true lifts: mean, share above 0, share above 5%, middle 95%",
     (true_lift[like_ours].mean(), (true_lift[like_ours] > 0).mean(), (true_lift[like_ours] > 0.05).mean(),
      np.percentile(true_lift[like_ours], [2.5, 97.5])))
winners = measured > 0.08
show("Worlds with a measured lift above 8%: share, mean measured lift, mean true lift",
     (winners.mean(), measured[winners].mean(), true_lift[winners].mean()))

# A small sample: the Netherlands, where the prior matters
profiles = shop_data.load_checkout_customers().set_index("user")
customers = customers.join(profiles)
dutch = customers[customers["country"] == "NL"].groupby("variant")["ordered"].agg(["size", "sum"])
show("The Netherlands", dutch)
rows = []
wide_lifts = np.linspace(-0.6, 1.2, 901)
for name, width in [("any lift is equally plausible", None), ("skeptical: 95% within ±10%", 0.05)]:
    plausibility = np.empty(len(wide_lifts))
    rates_nl = np.linspace(0.15, 0.75, 241)
    for i, lift in enumerate(wide_lifts):
        prior = 1.0 if width is None else stats.norm.pdf(lift, 0, width)
        second = np.clip(rates_nl * (1 + lift), 0, 1)
        likelihood = (stats.binom.pmf(dutch.loc["A", "sum"], dutch.loc["A", "size"], rates_nl)
                      * stats.binom.pmf(dutch.loc["B", "sum"], dutch.loc["B", "size"], second))
        plausibility[i] = prior * likelihood.sum()
    plausibility /= plausibility.sum()
    cumulative = np.cumsum(plausibility)
    rows.append({"before the data": name, "P(B better)": plausibility[wide_lifts > 0].sum(),
                 "expected lift": (plausibility * wide_lifts).sum(),
                 "low": wide_lifts[np.searchsorted(cumulative, 0.025)], "high": wide_lifts[np.searchsorted(cumulative, 0.975)]})
show("The Netherlands under two priors (measured lift below)", pd.DataFrame(rows).set_index("before the data").round(3))
show("The Netherlands, measured lift", (dutch.loc["B", "sum"] / dutch.loc["B", "size"]) / (dutch.loc["A", "sum"] / dutch.loc["A", "size"]) - 1)

# --- The two intervals ----------------------------------------------------------------------------

rng = np.random.default_rng(22)
ordered = customers["ordered"].to_numpy()
in_b = (customers["variant"] == "B").to_numpy()
group_a, group_b = ordered[~in_b], ordered[in_b]
boot = np.empty(10_000)
for i in range(10_000):
    a = group_a[rng.integers(0, len(group_a), len(group_a))]
    b = group_b[rng.integers(0, len(group_b), len(group_b))]
    boot[i] = b.mean() / a.mean() - 1
show("Bootstrap interval of the lift, as in the chapter before last", np.percentile(boot, [2.5, 97.5]))
show("Bootstrap: share of lifts above zero", (boot > 0).mean())

# --- What Bayes doesn't fix ---------------------------------------------------------------------


def by_customer(sessions, start):
    day = (sessions["time"].dt.normalize() - pd.Timestamp(start)).dt.days + 1
    sessions = sessions.assign(day=day)
    table = sessions.groupby("user").agg(first_seen=("day", "min"))
    table["first_order"] = sessions[sessions["converted"]].groupby("user")["day"].min()
    table["first_order"] = table["first_order"].fillna(NEVER).astype(int)
    return table


def probability_b_is_better(ordered, in_b, rng, draws=2000):
    a, b = ordered[~in_b], ordered[in_b]
    rate_a = rng.beta(1 + a.sum(), 1 + len(a) - a.sum(), draws)
    rate_b = rng.beta(1 + b.sum(), 1 + len(b) - b.sum(), draws)
    return (rate_b > rate_a).mean()


history = shop_data.load_checkout_history()
past = by_customer(history[history["time"] >= "2026-10-26"], "2026-10-26")
past_seen, past_order = past["first_seen"].to_numpy(), past["first_order"].to_numpy()

rng = np.random.default_rng(45)
ROUNDS = 2000
shipped_b = shipped_either = sure_at_the_end = 0
for _ in range(ROUNDS):
    fake_b = rng.random(len(past)) < 0.5                  # Both groups get the same page
    probabilities = np.empty(14)
    for day in range(1, 15):
        seen = past_seen <= day
        probabilities[day - 1] = probability_b_is_better(past_order[seen] <= day, fake_b[seen], rng)
    if probabilities.max() > 0.95:                        # "B is better" on some day
        shipped_b += 1
    if probabilities.max() > 0.95 or probabilities.min() < 0.05:
        shipped_either += 1
    if probabilities[-1] > 0.95:
        sure_at_the_end += 1
show("Nothing changed, daily looks: B declared better on some day, either page declared better, B on the last day only",
     (shipped_b / ROUNDS, shipped_either / ROUNDS, sure_at_the_end / ROUNDS))

# The real test, day by day
real = by_customer(test, "2026-11-12")
real["variant"] = test.groupby("user")["variant"].first()
real_seen, real_order = real["first_seen"].to_numpy(), real["first_order"].to_numpy()
real_b = (real["variant"] == "B").to_numpy()
rng = np.random.default_rng(46)
daily = []
for day in range(1, 15):
    seen = real_seen <= day
    daily.append(probability_b_is_better(real_order[seen] <= day, real_b[seen], rng, draws=100_000))
show("The real test: probability that B is better at the end of every day", np.round(daily, 3))

# Does stopping break the posterior, or the prior? Synthetic tests of the shop's size: 14 days,
# 240 customers per group and day, a base rate of 42%. The posterior of the lift is approximated
# by a bell curve, which makes the prior a shrinking factor.
rng = np.random.default_rng(47)
SYNTHETIC, DAYS, PER_DAY, BASE = 20_000, 14, 240, 0.42


def synthetic_tests(true_lift):
    """The measured lift and its standard error at the end of every day, for one test per true lift."""
    a = np.cumsum(rng.binomial(PER_DAY, BASE, (len(true_lift), DAYS)), axis=1)
    b = np.cumsum(rng.binomial(PER_DAY, (BASE * (1 + true_lift))[:, None], (len(true_lift), DAYS)), axis=1)
    n = PER_DAY * np.arange(1, DAYS + 1)
    rate_a, rate_b = a / n, b / n
    return rate_b / rate_a - 1, (rate_b / rate_a) * np.sqrt((1 - rate_a) / a + (1 - rate_b) / b)


def daily_probabilities(lift, error, prior_width):
    """P(B is better) at the end of every day. The prior of the lift is a bell curve around 0. None: flat."""
    shrink = 1.0 if prior_width is None else prior_width ** 2 / (prior_width ** 2 + error ** 2)
    center, width = shrink * lift, np.sqrt(shrink) * error        # The posterior of the lift
    return stats.norm.cdf(center / width)                         # The part of it above 0


drawn = rng.normal(0, 0.05, SYNTHETIC)                      # True lifts from the skeptical prior
lift, error = synthetic_tests(drawn)
for name, width in [("skeptical prior", 0.05), ("flat prior", None)]:
    probabilities = daily_probabilities(lift, error, width)
    stopped = probabilities.max(axis=1) > 0.95
    show(f"Synthetic, lifts drawn from the skeptical prior, read with the {name}: above 95% on some day, B really better among those",
         (stopped.mean(), (drawn[stopped] > 0).mean()))

lift, error = synthetic_tests(np.zeros(SYNTHETIC))          # Nothing changed in any of these tests
for name, width in [("flat prior", None), ("skeptical prior", 0.05)]:
    probabilities = daily_probabilities(lift, error, width)
    show(f"Synthetic, nothing changed, {name}: B above 95% on some day, on the last day",
         ((probabilities.max(axis=1) > 0.95).mean(), (probabilities[:, -1] > 0.95).mean()))
