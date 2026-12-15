"""`dc+sot-form+promo`: production with the promotion prior switched on (2026-12-15)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from plmodel.config import load_config
from plmodel.eval.backtest import walk_forward
from plmodel.eval.compare import ArmSpec, run_arm

ARM = "dc+sot-form+promo"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _league() -> pd.DataFrame:
    """Six clubs, three seasons, goals and shots on target from known strengths. Nobody is promoted."""
    rng = np.random.default_rng(8)
    strength = dict(zip("ABCDEF", (0.5, 0.3, 0.1, -0.1, -0.3, -0.5)))
    clubs = list(strength)
    rows, day = [], pd.Timestamp("2021-08-07")
    for season in ("2021-22", "2022-23", "2023-24"):
        for r in range(10):
            for i in range(3):
                h, a = clubs[(i + r) % 6], clubs[(5 - i + r) % 6]
                if r % 2:
                    h, a = a, h
                lam, mu = np.exp(0.3 + strength[h] - strength[a]), np.exp(0.05 + strength[a] - strength[h])
                hg, ag = rng.poisson(lam), rng.poisson(mu)
                rows.append({"date": day, "season": season, "division": "E0", "home_team": h,
                             "away_team": a, "home_goals": float(hg), "away_goals": float(ag),
                             "played": True, "result": "H" if hg > ag else "A" if ag > hg else "D",
                             "home_sot": float(rng.poisson(3.3 * lam)), "away_sot": float(rng.poisson(3.3 * mu))})
            day += pd.Timedelta(days=7)
        day += pd.Timedelta(days=60)
    return pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)


def test_without_enough_promoted_clubs_the_arm_is_production(cfg) -> None:
    matches = _league()
    splits = walk_forward(matches, first_season="2022-23", last_season="2023-24", min_train_matches=30)
    production, _ = run_arm(ArmSpec.parse("dc+sot-form"), matches, splits, cfg)
    promo, _ = run_arm(ArmSpec.parse(ARM), matches, splits, cfg)
    np.testing.assert_array_equal(production, promo)


def test_the_fit_carries_both_the_shots_form_and_the_configured_prior(cfg, monkeypatch) -> None:
    import plmodel.model.dixon_coles as dc

    seen = {}

    class _Stop(Exception):
        pass

    def spy(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(dc, "fit_dixon_coles", spy)
    matches = _league()
    splits = walk_forward(matches, first_season="2022-23", last_season="2023-24", min_train_matches=30)
    with pytest.raises(_Stop):
        run_arm(ArmSpec.parse(ARM), matches, splits[:1], cfg)
    assert seen["covariates"] == cfg.model.covariate_spec(terms=("sot_form",), mode="diff")
    assert seen["promotion"] == cfg.model.promotion_spec(enabled=True)
    assert seen["promotion"].shrinkage == cfg.model.seams["promotion"]["shrinkage"]


def test_production_itself_never_carries_the_prior(cfg, monkeypatch) -> None:
    import plmodel.model.dixon_coles as dc

    seen = {}

    class _Stop(Exception):
        pass

    def spy(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(dc, "fit_dixon_coles", spy)
    matches = _league()
    splits = walk_forward(matches, first_season="2022-23", last_season="2023-24", min_train_matches=30)
    with pytest.raises(_Stop):
        run_arm(ArmSpec.parse("dc+sot-form"), matches, splits[:1], cfg)
    assert seen["promotion"] is None
    assert cfg.model.seams["promotion"]["enabled"] is False
