"""`dc+sot-form+shots`: production pooled with a shots model on its own memory (2026-12-15)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from plmodel.config import load_config
from plmodel.eval.backtest import walk_forward
from plmodel.eval.compare import ArmSpec, run_arm

ARM = "dc+sot-form+shots"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _with_observation(cfg, **values):
    seams = dict(cfg.model.seams)
    seams["observation"] = {**(seams.get("observation") or {}), **values}
    return dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, seams=seams))


def _league(*, with_shots: bool) -> pd.DataFrame:
    """Six clubs, three seasons of double round robins, goals and shots on target drawn from known
    strengths."""
    rng = np.random.default_rng(21)
    strength = dict(zip("ABCDEF", (0.5, 0.3, 0.1, -0.1, -0.3, -0.5)))
    clubs = list(strength)
    rows, day = [], pd.Timestamp("2021-08-07")
    for season in ("2021-22", "2022-23", "2023-24"):
        for r in range(10):
            for i in range(3):
                h, a = clubs[(i + r) % 6], clubs[(5 - i + r) % 6]
                if r % 2:
                    h, a = a, h
                lam = np.exp(0.3 + strength[h] - strength[a])
                mu = np.exp(0.05 + strength[a] - strength[h])
                hg, ag = rng.poisson(lam), rng.poisson(mu)
                rows.append({"date": day, "season": season, "division": "E0", "home_team": h,
                             "away_team": a, "home_goals": float(hg), "away_goals": float(ag),
                             "played": True, "result": "H" if hg > ag else "A" if ag > hg else "D",
                             "home_sot": float(rng.poisson(3.3 * lam)) if with_shots else np.nan,
                             "away_sot": float(rng.poisson(3.3 * mu)) if with_shots else np.nan})
            day += pd.Timedelta(days=7)
        day += pd.Timedelta(days=60)
    return pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)


def _splits(matches):
    return walk_forward(matches, first_season="2022-23", last_season="2023-24", min_train_matches=30)


def test_the_arm_refuses_to_run_before_its_memory_is_chosen(cfg) -> None:
    unset = _with_observation(cfg, channel_half_life_days=None)
    matches = _league(with_shots=True)
    with pytest.raises(ValueError, match="chosen on the tuning span"):
        run_arm(ArmSpec.parse(ARM), matches, _splits(matches), unset)


def test_without_shots_history_the_arm_is_production(cfg) -> None:
    on = _with_observation(cfg, channel_half_life_days=180)
    matches = _league(with_shots=False)
    splits = _splits(matches)
    production, _ = run_arm(ArmSpec.parse("dc+sot-form"), matches, splits, on)
    pooled, _ = run_arm(ArmSpec.parse(ARM), matches, splits, on)
    np.testing.assert_array_equal(production, pooled)


def test_before_a_season_has_resolved_the_weight_is_zero_and_the_arm_is_production(cfg) -> None:
    on = _with_observation(cfg, channel_half_life_days=180)        # min_pool_history stays 380
    matches = _league(with_shots=True)
    splits = _splits(matches)
    production, _ = run_arm(ArmSpec.parse("dc+sot-form"), matches, splits, on)
    pooled, _ = run_arm(ArmSpec.parse(ARM), matches, splits, on)
    np.testing.assert_array_equal(production, pooled)


def test_once_the_weight_is_free_the_pool_moves_and_reads_no_later_shots(cfg) -> None:
    on = _with_observation(cfg, channel_half_life_days=180, min_pool_history=12)
    matches = _league(with_shots=True)
    splits = _splits(matches)
    production, _ = run_arm(ArmSpec.parse("dc+sot-form"), matches, splits, on)
    clean, _ = run_arm(ArmSpec.parse(ARM), matches, splits, on)
    assert np.abs(clean - production).max() > 1e-6
    np.testing.assert_allclose(clean.sum(axis=1), 1.0, atol=1e-12)

    poisoned = matches.copy()
    last = poisoned["date"] == poisoned["date"].max()
    poisoned.loc[last, ["home_sot", "away_sot"]] = [40.0, 0.0]
    dirty, _ = run_arm(ArmSpec.parse(ARM), poisoned, splits, on)
    np.testing.assert_array_equal(clean, dirty)


def test_the_memory_grid_is_the_registered_one(cfg) -> None:
    observation = cfg.model.seams["observation"]
    assert list(observation["channel_half_life_grid"]) == [90, 180, 365]
    assert observation["channels"] == ["goals"]                  # production is untouched
