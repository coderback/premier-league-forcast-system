"""The market-informed `odds-ratings` arm: price inversion, the ratings fit, and the leakage guard.

The test that matters most is the leakage one. This arm reads bookmakers' prices, and the whole
claim that it is still a forecast rests on it never reading the price of the match it forecasts, or
of anything on or after that date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plmodel.config import load_config
from plmodel.model.odds_ratings import (
    OddsRatingsError, fit_odds_ratings, implied_rates, price_table, three_way,
)

MAX_GOALS = 12


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_the_inversion_recovers_the_rates_that_made_the_price() -> None:
    rng = np.random.default_rng(0)
    lam, mu = rng.uniform(0.3, 3.5, 500), rng.uniform(0.2, 3.0, 500)
    probs = three_way(lam, mu, MAX_GOALS)
    rates = implied_rates(probs, max_goals=MAX_GOALS, tolerance=1e-12, max_iter=100)
    np.testing.assert_allclose(rates[:, 0], lam, rtol=1e-8)
    np.testing.assert_allclose(rates[:, 1], mu, rtol=1e-8)


def test_an_inversion_that_does_not_converge_raises() -> None:
    probs = three_way(np.array([3.4]), np.array([0.3]), MAX_GOALS)
    with pytest.raises(OddsRatingsError, match="did not converge"):
        implied_rates(probs, max_goals=MAX_GOALS, tolerance=1e-12, max_iter=1)


def test_bet365_is_preferred_and_william_hill_fills_its_gaps() -> None:
    frame = pd.DataFrame({
        "B365H": [2.0, np.nan], "B365D": [3.4, np.nan], "B365A": [3.8, np.nan],
        "WHH": [5.0, 1.8], "WHD": [3.6, 3.5], "WHA": [1.7, 4.5],
    })
    prices = price_table(frame, ("bet365", "william_hill"))
    assert prices[0, 0] > prices[0, 2]          # bet365's home favourite, not William Hill's away one
    assert prices[1, 0] > prices[1, 2]          # William Hill's price where bet365 has none
    assert np.isnan(price_table(frame.iloc[:, :0], ("bet365",))).all()


def _league(n_rounds: int = 30) -> tuple[pd.DataFrame, dict[str, float]]:
    """Six clubs whose implied rates come exactly from known strengths."""
    attack = {"A": 0.4, "B": 0.2, "C": 0.0, "D": 0.0, "E": -0.2, "F": -0.4}
    rows = []
    day = pd.Timestamp("2020-08-01")
    clubs = list(attack)
    for r in range(n_rounds):
        for i, h in enumerate(clubs):
            a = clubs[(i + r + 1) % len(clubs)]
            if a == h:
                continue
            rows.append({"date": day, "home_team": h, "away_team": a,
                         "lam": np.exp(0.1 + 0.25 + attack[h]), "mu": np.exp(0.1 + attack[a])})
        day += pd.Timedelta(days=4)
    return pd.DataFrame(rows), attack


def test_the_fit_recovers_known_strengths() -> None:
    history, attack = _league()
    rates = history[["lam", "mu"]].to_numpy()
    ratings = fit_odds_ratings(history, rates, ref_date=history["date"].max() + pd.Timedelta(days=1),
                               half_life_days=10_000.0, ridge=1e-9, lookback_days=10_000.0)
    fitted = dict(zip(ratings.teams, ratings.attack))
    centred = {k: v - np.mean(list(fitted.values())) for k, v in fitted.items()}
    for club, value in attack.items():
        assert centred[club] == pytest.approx(value, abs=1e-6)
    assert ratings.home_advantage == pytest.approx(0.25, abs=1e-6)


def test_nothing_on_or_after_the_barrier_is_read() -> None:
    """Change every price dated on or after the barrier to nonsense: the fit must not move."""
    history, _ = _league()
    rates = history[["lam", "mu"]].to_numpy()
    barrier = history["date"].iloc[len(history) // 2]
    kwargs = dict(ref_date=barrier, half_life_days=30.0, ridge=0.05, lookback_days=1500.0)
    clean = fit_odds_ratings(history, rates, **kwargs)
    poisoned = rates.copy()
    poisoned[(history["date"] >= barrier).to_numpy()] = [[9.0, 0.1]]
    dirty = fit_odds_ratings(history, poisoned, **kwargs)
    assert clean.teams == dirty.teams
    np.testing.assert_array_equal(clean.attack, dirty.attack)
    assert clean.n_obs == int((history["date"] < barrier).sum())


def test_no_priced_history_is_refused_rather_than_guessed() -> None:
    history, _ = _league(2)
    with pytest.raises(OddsRatingsError, match="no priced match"):
        fit_odds_ratings(history, np.full((len(history), 2), np.nan),
                         ref_date=history["date"].max(), half_life_days=30.0, ridge=0.05,
                         lookback_days=1500.0)


def test_the_arm_never_reads_a_later_price_in_a_walk(cfg) -> None:
    """End to end through the harness: poisoning the prices of the last matchday's matches must
    leave every earlier forecast bit-for-bit unchanged."""
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, arm_track, run_arm

    rng = np.random.default_rng(3)
    clubs = ["Arsenal", "Chelsea", "Everton", "Fulham"]
    rows = []
    for d in range(16):
        day = pd.Timestamp("2024-08-01") + pd.Timedelta(days=7 * d)
        for k in range(2):
            h, a = clubs[(d + k) % 4], clubs[(d + k + 1 + d % 2) % 4]
            if h == a:
                a = clubs[(d + k + 2) % 4]
            rows.append({"date": day, "season": "2024-25", "division": "E0", "home_team": h,
                         "away_team": a, "result": rng.choice(["H", "D", "A"]),
                         "home_goals": 1.0, "away_goals": 1.0,
                         "B365H": rng.uniform(1.6, 3.5), "B365D": 3.4, "B365A": rng.uniform(2.0, 5.0)})
    matches = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
    splits = walk_forward(matches, min_train_matches=4)
    clean, _ = run_arm(ArmSpec.parse("odds-ratings"), matches, splits, cfg)
    poisoned = matches.copy()
    last = poisoned["date"] == poisoned["date"].max()
    poisoned.loc[last, ["B365H", "B365D", "B365A"]] = [1.05, 15.0, 30.0]
    dirty, _ = run_arm(ArmSpec.parse("odds-ratings"), poisoned, splits, cfg)
    np.testing.assert_array_equal(clean, dirty)

    track = arm_track("odds-ratings")
    assert track.track == "market-informed" and track.reads_match_prices is False


# --- the two-market inversion (`odds-ratings-ou`) ------------------------------------------------

def test_the_two_market_inversion_recovers_the_rates_from_supremacy_and_over() -> None:
    from plmodel.model.odds_ratings import _marginals, _over_parts, two_market_rates

    rng = np.random.default_rng(7)
    lam, mu = rng.uniform(0.4, 3.2, 400), rng.uniform(0.3, 2.6, 400)
    probs = three_way(lam, mu, MAX_GOALS)
    over, _ = _over_parts(_marginals(lam, MAX_GOALS), _marginals(mu, MAX_GOALS))
    rates = two_market_rates(probs[:, 0] - probs[:, 2], over, max_goals=MAX_GOALS,
                             tolerance=1e-12, max_iter=100)
    np.testing.assert_allclose(rates[:, 0], lam, rtol=1e-8)
    np.testing.assert_allclose(rates[:, 1], mu, rtol=1e-8)


def test_rows_without_an_over_under_price_fall_back_to_the_1x2_inversion() -> None:
    from plmodel.model.odds_ratings import market_rates

    frame = pd.DataFrame({
        "B365H": [2.0, 2.0], "B365D": [3.4, 3.4], "B365A": [3.8, 3.8],
        "B365>2.5": [1.80, np.nan], "B365<2.5": [2.05, np.nan],
    })
    kw = dict(max_goals=MAX_GOALS, tolerance=1e-12, max_iter=100)
    with_ou = market_rates(frame, ("bet365",), use_over_under=True, **kw)
    without = market_rates(frame, ("bet365",), use_over_under=False, **kw)
    np.testing.assert_allclose(with_ou[1], without[1])          # no over/under price: unchanged
    assert with_ou[0].sum() > without[0].sum()                   # priced over: a higher level


def test_the_over_under_arm_never_reads_a_later_price_in_a_walk(cfg) -> None:
    """Poison the last matchday's 1X2 and over/under prices: every earlier forecast is unchanged."""
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, arm_track, run_arm

    rng = np.random.default_rng(3)
    clubs = ["Arsenal", "Chelsea", "Everton", "Fulham"]
    rows = []
    for d in range(16):
        day = pd.Timestamp("2024-08-01") + pd.Timedelta(days=7 * d)
        for k in range(2):
            h, a = clubs[(d + 2 * k) % 4], clubs[(d + 2 * k + 1) % 4]
            rows.append({"date": day, "season": "2024-25", "division": "E0", "home_team": h,
                         "away_team": a, "result": rng.choice(["H", "D", "A"]),
                         "home_goals": 1.0, "away_goals": 1.0,
                         "B365H": rng.uniform(1.6, 3.5), "B365D": 3.4, "B365A": rng.uniform(2.0, 5.0),
                         "B365>2.5": rng.uniform(1.6, 2.2), "B365<2.5": rng.uniform(1.6, 2.2)})
    matches = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
    splits = walk_forward(matches, min_train_matches=4)
    clean, _ = run_arm(ArmSpec.parse("odds-ratings-ou"), matches, splits, cfg)
    poisoned = matches.copy()
    last = poisoned["date"] == poisoned["date"].max()
    poisoned.loc[last, ["B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"]] = [1.05, 15.0, 30.0, 1.01, 20.0]
    dirty, _ = run_arm(ArmSpec.parse("odds-ratings-ou"), poisoned, splits, cfg)
    np.testing.assert_array_equal(clean, dirty)
    assert arm_track("odds-ratings-ou").track == "market-informed"
    assert arm_track("odds-ratings-ou").reads_match_prices is False


# --- earlier matches' closing prices (`odds-ratings-ou-close`) -----------------------------------

def test_the_closing_order_prefers_a_close_and_falls_back_to_the_friday_book(cfg) -> None:
    from plmodel.data.odds import OVER_UNDER_CLOSING_FIRST
    from plmodel.model.odds_ratings import over_under_prices

    frame = pd.DataFrame({
        "AvgCH": [5.0, np.nan], "AvgCD": [3.6, np.nan], "AvgCA": [1.7, np.nan],
        "B365H": [2.0, 2.0], "B365D": [3.4, 3.4], "B365A": [3.8, 3.8],
        "AvgC>2.5": [2.40, np.nan], "AvgC<2.5": [1.60, np.nan],
        "B365>2.5": [1.60, 1.60], "B365<2.5": [2.40, 2.40],
    })
    prices = price_table(frame, cfg.odds_ratings.closing_families)
    assert prices[0, 2] > prices[0, 0]              # the close's away favourite, not bet365's home one
    assert prices[1, 0] > prices[1, 2]              # bet365 where there is no close
    over = over_under_prices(frame, OVER_UNDER_CLOSING_FIRST)
    assert over[0] < 0.5 < over[1]                  # the closing under, then bet365's over
    assert over_under_prices(frame)[0] > 0.5        # the pre-close default never reads the close


def _priced_league(*, with_close: bool) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    clubs = ["Arsenal", "Chelsea", "Everton", "Fulham"]
    rows = []
    for d in range(16):
        day = pd.Timestamp("2024-08-01") + pd.Timedelta(days=7 * d)
        for k in range(2):
            h, a = clubs[(d + 2 * k) % 4], clubs[(d + 2 * k + 1) % 4]
            row = {"date": day, "season": "2024-25", "division": "E0", "home_team": h,
                   "away_team": a, "result": rng.choice(["H", "D", "A"]),
                   "home_goals": 1.0, "away_goals": 1.0,
                   "B365H": rng.uniform(1.6, 3.5), "B365D": 3.4, "B365A": rng.uniform(2.0, 5.0),
                   "B365>2.5": rng.uniform(1.6, 2.2), "B365<2.5": rng.uniform(1.6, 2.2)}
            if with_close:
                row.update({"AvgCH": rng.uniform(1.6, 3.5), "AvgCD": 3.5,
                            "AvgCA": rng.uniform(2.0, 5.0),
                            "AvgC>2.5": rng.uniform(1.6, 2.2), "AvgC<2.5": rng.uniform(1.6, 2.2)})
            rows.append(row)
    return pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)


def test_without_closing_prices_the_closing_arm_is_the_incumbent(cfg) -> None:
    """Before 2012-13 no close exists, so the arm must reduce to `odds-ratings-ou` exactly."""
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, arm_track, run_arm

    matches = _priced_league(with_close=False)
    splits = walk_forward(matches, min_train_matches=4)
    incumbent, _ = run_arm(ArmSpec.parse("odds-ratings-ou"), matches, splits, cfg)
    closing, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close"), matches, splits, cfg)
    np.testing.assert_array_equal(incumbent, closing)
    track = arm_track("odds-ratings-ou-close")
    assert track.track == "market-informed" and track.reads_match_prices is False


def test_the_closing_arm_reads_the_close_and_never_a_later_price(cfg) -> None:
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, run_arm

    matches = _priced_league(with_close=True)
    splits = walk_forward(matches, min_train_matches=4)
    clean, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close"), matches, splits, cfg)
    incumbent, _ = run_arm(ArmSpec.parse("odds-ratings-ou"), matches, splits, cfg)
    assert np.abs(clean - incumbent).max() > 1e-6            # the close is actually read

    poisoned = matches.copy()
    last = poisoned["date"] == poisoned["date"].max()
    poisoned.loc[last, ["AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5"]] = [1.05, 15.0, 30.0, 1.01, 20.0]
    dirty, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close"), poisoned, splits, cfg)
    np.testing.assert_array_equal(clean, dirty)


# --- the market's own draw (`odds-ratings-ou-close-rho`) -----------------------------------------

def _dc_prices(lam: np.ndarray, mu: np.ndarray, rho: float) -> pd.DataFrame:
    """Vig-free bet365 1X2 and over/under prices from a Dixon-Coles grid at a known rho."""
    from plmodel.model.scoreline import collapse_three_class, scoreline_matrix, totals_probability

    grid = scoreline_matrix(lam, mu, np.full(len(lam), rho), MAX_GOALS)
    p = collapse_three_class(grid)
    over = totals_probability(grid, 2.5)[0]
    return pd.DataFrame({"B365H": 1 / p[:, 0], "B365D": 1 / p[:, 1], "B365A": 1 / p[:, 2],
                         "B365>2.5": 1 / over, "B365<2.5": 1 / (1 - over)})


def test_the_draw_price_pins_rho_and_leaves_the_rates_alone() -> None:
    """Rho moves equal mass from home and away into the draw and touches no cell above two goals,
    so prices made at a known rho invert to the same rates as at rho 0, and the draw gives rho back."""
    from plmodel.model.odds_ratings import implied_rho, market_rates

    rng = np.random.default_rng(13)
    lam, mu = rng.uniform(0.6, 2.6, 200), rng.uniform(0.4, 2.0, 200)
    frame = _dc_prices(lam, mu, -0.08)
    kw = dict(max_goals=MAX_GOALS, tolerance=1e-12, max_iter=100)
    rates = market_rates(frame, ("bet365",), use_over_under=True, **kw)
    np.testing.assert_allclose(rates[:, 0], lam, rtol=1e-6)
    np.testing.assert_allclose(rates[:, 1], mu, rtol=1e-6)
    np.testing.assert_allclose(implied_rho(frame, ("bet365",), rates, max_goals=MAX_GOALS), -0.08,
                               atol=1e-6)
    one_market = frame.drop(columns=["B365>2.5", "B365<2.5"])
    assert np.isnan(implied_rho(one_market, ("bet365",), rates, max_goals=MAX_GOALS)).all()


def test_the_fit_takes_the_decay_weighted_mean_rho() -> None:
    history, _ = _league()
    rates = history[["lam", "mu"]].to_numpy()
    rho_obs = np.where(np.arange(len(history)) % 2 == 0, -0.1, np.nan)
    kw = dict(ref_date=history["date"].max() + pd.Timedelta(days=1), half_life_days=30.0,
              ridge=0.05, lookback_days=1500.0)
    assert fit_odds_ratings(history, rates, rho_obs=rho_obs, **kw).rho == pytest.approx(-0.1)
    assert fit_odds_ratings(history, rates, **kw).rho == 0.0
    plain = fit_odds_ratings(history, rates, **kw)
    with_rho = fit_odds_ratings(history, rates, rho_obs=rho_obs, **kw)
    np.testing.assert_array_equal(plain.attack, with_rho.attack)       # ratings untouched


def test_without_two_market_prices_the_draw_arm_is_the_incumbent(cfg) -> None:
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, arm_track, run_arm

    matches = _priced_league(with_close=False).drop(columns=["B365>2.5", "B365<2.5"])
    splits = walk_forward(matches, min_train_matches=4)
    incumbent, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close"), matches, splits, cfg)
    draw, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close-rho"), matches, splits, cfg)
    np.testing.assert_array_equal(incumbent, draw)
    track = arm_track("odds-ratings-ou-close-rho")
    assert track.track == "market-informed" and track.reads_match_prices is False


def test_the_draw_arm_moves_only_the_draw_and_never_reads_a_later_price(cfg) -> None:
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, run_arm

    matches = _priced_league(with_close=True)
    splits = walk_forward(matches, min_train_matches=4)
    incumbent, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close"), matches, splits, cfg)
    clean, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close-rho"), matches, splits, cfg)
    assert (clean[:, 1] > incumbent[:, 1]).all()                        # the market's draw is higher
    np.testing.assert_allclose(clean[:, 0] - clean[:, 2], incumbent[:, 0] - incumbent[:, 2],
                               atol=1e-9)                               # supremacy untouched

    poisoned = matches.copy()
    last = poisoned["date"] == poisoned["date"].max()
    poisoned.loc[last, ["AvgCH", "AvgCD", "AvgCA"]] = [1.05, 3.0, 30.0]
    dirty, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close-rho"), poisoned, splits, cfg)
    np.testing.assert_array_equal(clean, dirty)


# --- a year's memory for the level and home advantage (`odds-ratings-ou-close-slow`) -------------

def _drifting_league() -> pd.DataFrame:
    """The six-club league over two seasons, with the home advantage falling halfway through."""
    history, _ = _league(n_rounds=120)
    late = history["date"] > history["date"].iloc[len(history) // 2]
    history.loc[late, "lam"] *= np.exp(-0.15)
    return history


def test_a_level_memory_equal_to_the_team_memory_is_the_one_stage_fit() -> None:
    history = _drifting_league()
    rates = history[["lam", "mu"]].to_numpy()
    kw = dict(ref_date=history["date"].max() + pd.Timedelta(days=1), half_life_days=30.0,
              ridge=0.05, lookback_days=1500.0)
    one = fit_odds_ratings(history, rates, **kw)
    two = fit_odds_ratings(history, rates, level_half_life_days=30.0, **kw)
    for field in ("intercept", "home_advantage"):
        assert getattr(two, field) == pytest.approx(getattr(one, field), abs=1e-10)
    np.testing.assert_allclose(two.attack, one.attack, atol=1e-10)
    np.testing.assert_allclose(two.defence, one.defence, atol=1e-10)


def test_the_slow_fit_takes_its_league_terms_from_the_long_memory() -> None:
    history = _drifting_league()
    rates = history[["lam", "mu"]].to_numpy()
    kw = dict(ref_date=history["date"].max() + pd.Timedelta(days=1), ridge=0.05, lookback_days=1500.0)
    slow = fit_odds_ratings(history, rates, half_life_days=30.0, level_half_life_days=365.0, **kw)
    year = fit_odds_ratings(history, rates, half_life_days=365.0, **kw)
    month = fit_odds_ratings(history, rates, half_life_days=30.0, **kw)
    assert slow.home_advantage == year.home_advantage and slow.intercept == year.intercept
    assert slow.home_advantage > month.home_advantage + 0.02            # it lags the fall
    assert abs(slow.attack.mean()) < 1e-12 and abs(slow.defence.mean()) < 1e-12


def test_the_slow_arm_never_reads_a_later_price(cfg) -> None:
    from plmodel.eval.backtest import walk_forward
    from plmodel.eval.compare import ArmSpec, arm_track, run_arm

    matches = _priced_league(with_close=True)
    splits = walk_forward(matches, min_train_matches=4)
    clean, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close-slow"), matches, splits, cfg)
    poisoned = matches.copy()
    last = poisoned["date"] == poisoned["date"].max()
    poisoned.loc[last, ["AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5"]] = [1.05, 15.0, 30.0, 1.01, 20.0]
    dirty, _ = run_arm(ArmSpec.parse("odds-ratings-ou-close-slow"), poisoned, splits, cfg)
    np.testing.assert_array_equal(clean, dirty)
    track = arm_track("odds-ratings-ou-close-slow")
    assert track.track == "market-informed" and track.reads_match_prices is False
