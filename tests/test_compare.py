"""The acceptance harness: arms, gates, and the guards that keep it honest.

The most important test in this file is :func:`test_an_arm_that_does_nothing_is_refused`. A broken
experiment returning "no effect" looks exactly like a correct experiment returning "no effect", and
no amount of care distinguishes them — only an assertion does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plmodel.config import load_config
from plmodel.eval import metrics
from plmodel.eval.backtest import walk_forward
from plmodel.eval.compare import (
    ArmResult, ArmSpec, assert_aligned, assert_arms_differ, gate_verdicts, register,
    registered_arms, report_json, run_compare,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _corpus(n_days: int = 12, *, season: str = "2024-25") -> pd.DataFrame:
    """A small synthetic league: two matches per matchday, alternating results."""
    dates, home, away, results = [], [], [], []
    teams = ["Arsenal", "Chelsea", "Everton", "Fulham"]
    for d in range(n_days):
        day = pd.Timestamp("2024-08-01") + pd.Timedelta(days=d * 7)
        for k in range(2):
            dates.append(day)
            home.append(teams[(d + k) % len(teams)])
            away.append(teams[(d + k + 1) % len(teams)])
            results.append(["H", "D", "A"][(d + k) % 3])
    return pd.DataFrame(
        {
            "date": dates, "season": season, "division": "E0",
            "home_team": home, "away_team": away, "result": results,
            "AvgCH": 2.10, "AvgCD": 3.40, "AvgCA": 3.60,
            "B365H": 2.05, "B365D": 3.50, "B365A": 3.70,
        }
    ).sort_values("date", kind="stable").reset_index(drop=True)


def _run(cfg, arms, corpus=None, **kw):
    corpus = _corpus() if corpus is None else corpus
    splits = walk_forward(corpus, min_train_matches=2)
    return run_compare(
        corpus, splits, cfg, arms,
        n_bins=cfg.audit.calibration_bins, big_six=cfg.audit.big_six, **kw
    )


# --- the arm registry ---------------------------------------------------------------------------

def test_baseline_arms_are_registered() -> None:
    assert {"uniform", "home-always", "home-rate"} <= set(registered_arms())


def test_unknown_arm_raises() -> None:
    with pytest.raises(ValueError, match="unknown arm"):
        ArmSpec.parse("no-such-arm")


def test_duplicate_arms_are_refused(cfg) -> None:
    with pytest.raises(ValueError, match="duplicate arms"):
        _run(cfg, ["uniform", "uniform"])


def test_registering_a_name_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register("uniform")(lambda ctx: None)


# --- the guards ---------------------------------------------------------------------------------

def test_an_arm_that_does_nothing_is_refused() -> None:
    """The false-null trap: an arm silently reproducing the baseline returns an uninformative
    null that is indistinguishable from a real one. This assertion is the only defence."""
    probs = np.full((4, 3), 1.0 / 3.0)
    results = [ArmResult(name="baseline", probs=probs),
               ArmResult(name="broken", probs=probs.copy())]
    with pytest.raises(ValueError, match="not doing anything"):
        assert_arms_differ(results)


def test_arms_that_differ_are_accepted() -> None:
    a = ArmResult(name="baseline", probs=np.full((4, 3), 1.0 / 3.0))
    b = ArmResult(name="variant", probs=np.tile([0.5, 0.25, 0.25], (4, 1)))
    assert_arms_differ([a, b])


def test_misaligned_arms_are_refused() -> None:
    """A paired comparison on mismatched rows is meaningless, so it fails rather than reindexes."""
    left = _corpus(4)
    right = left.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="do not align"):
        assert_aligned([left, right])


def test_baseline_is_reproducible_bit_for_bit(cfg) -> None:
    """Half of the false-null guard: the baseline must not drift between runs."""
    first = _run(cfg, ["uniform", "home-rate"])
    second = _run(cfg, ["uniform", "home-rate"])
    assert np.array_equal(first.arms[0].probs, second.arms[0].probs)
    assert first.arms[1].pooled == second.arms[1].pooled


def test_an_arm_with_partial_coverage_is_refused(cfg) -> None:
    """A forecaster that cannot cover the pool is a benchmark, not an arm."""
    @register("_holey")
    def _holey(ctx):
        probs = np.full((len(ctx.test), 3), 1.0 / 3.0)
        probs[0] = np.nan
        return probs

    with pytest.raises(ValueError, match="NaN probabilities"):
        _run(cfg, ["_holey"])


# --- the report ----------------------------------------------------------------------------------

def test_report_embeds_the_acceptance_rule_verbatim(cfg) -> None:
    """The brief's requirement: a report can never claim a rule the config does not state."""
    payload = report_json(_run(cfg, ["uniform", "home-rate"]))
    assert payload["acceptance_rule"] == cfg.acceptance_rule
    assert "Shin de-vigged FRIDAY market" in payload["acceptance_rule"]


def test_report_carries_the_required_blocks(cfg) -> None:
    payload = report_json(_run(cfg, ["uniform", "home-rate"]))
    assert set(payload) >= {"acceptance_rule", "splits", "market", "verdicts", "arms", "fdr"}
    variant = payload["arms"]["home-rate"]
    assert variant["vs_baseline"]["n"] > 0            # paired delta with CI
    assert "p_value" in variant["vs_baseline_dm"]     # DM statistic
    assert variant["slices"]                          # calibration slices
    assert set(variant["calibration"]) == {"home", "draw", "away"}


def test_baseline_has_no_delta_against_itself(cfg) -> None:
    report = _run(cfg, ["uniform", "home-rate"])
    assert report.arms[0].vs_baseline is None
    assert report.arms[1].vs_baseline is not None


def test_pooled_metrics_are_consistent(cfg) -> None:
    from plmodel.eval import metrics

    report = _run(cfg, ["uniform"])
    arm = report.arms[0]
    assert arm.pooled["rps"] == metrics.mean_rps(arm.probs, report.outcomes)
    assert arm.pooled["n"] == len(report.outcomes)


# --- the two gates ---------------------------------------------------------------------------------

def test_gate1_passes_on_a_confident_improvement(cfg) -> None:
    report = _run(cfg, ["uniform", "home-rate"])
    # Force a decisive delta so the gate logic, not the toy data, is what is under test.
    report.arms[1].vs_baseline = {
        "delta_rps": -0.01, "ci_low": -0.02, "ci_high": -0.005, "p_a_better": 0.999, "n": 100
    }
    assert gate_verdicts(report)["home-rate"]["gate1_vs_baseline"] is True


def test_gate1_fails_when_the_ci_straddles_zero(cfg) -> None:
    report = _run(cfg, ["uniform", "home-rate"])
    report.arms[1].vs_baseline = {
        "delta_rps": -0.001, "ci_low": -0.004, "ci_high": +0.002, "p_a_better": 0.80, "n": 100
    }
    assert gate_verdicts(report)["home-rate"]["gate1_vs_baseline"] is False


def test_gate1_passes_on_p_better_alone(cfg) -> None:
    """The rule is explicitly an OR: CI excluding zero, or P(better) >= 0.95."""
    report = _run(cfg, ["uniform", "home-rate"])
    report.arms[1].vs_baseline = {
        "delta_rps": -0.002, "ci_low": -0.005, "ci_high": +0.0001, "p_a_better": 0.96, "n": 100
    }
    verdict = gate_verdicts(report)["home-rate"]
    assert verdict["gate1_vs_baseline"] is True and "P(better)" in verdict["gate1_reason"]


def test_gate2_fails_when_the_market_gap_widens(cfg) -> None:
    """The WC2026 `rsfit` shape: better on the pool, worse against the market. Gate 2 exists
    solely to catch a change that optimises the instrument rather than the target."""
    report = _run(cfg, ["uniform", "home-rate"])
    report.arms[1].vs_baseline = {
        "delta_rps": -0.01, "ci_low": -0.02, "ci_high": -0.005, "p_a_better": 0.999, "n": 100
    }
    report.arms[0].vs_market = {"delta_rps": +0.0060}
    report.arms[1].vs_market = {"delta_rps": +0.0077}
    verdict = gate_verdicts(report)["home-rate"]
    assert verdict["gate2_vs_market"] is False
    assert verdict["accepted"] is False, "gate 1 alone must not accept an arm"


def _passing(cfg):
    """A report rigged so every gate passes, as the starting point for knocking one out."""
    report = _run(cfg, ["uniform", "home-rate"])
    report.arms[1].vs_baseline = {
        "delta_rps": -0.01, "ci_low": -0.02, "ci_high": -0.005, "p_a_better": 0.999, "n": 100
    }
    report.arms[0].vs_market = {"delta_rps": +0.0060}
    report.arms[1].vs_market = {"delta_rps": +0.0041}
    report.fdr = {
        "alpha": 0.05, "n_tests": 1, "n_rejected": 1, "threshold": 0.05,
        "p_adjusted": {"home-rate": 0.01}, "rejected": {"home-rate": True},
    }
    return report, {"home-rate": {"p_a_better": 0.8}}


def test_acceptance_needs_every_gate(cfg) -> None:
    report, sens = _passing(cfg)
    assert gate_verdicts(report, sensitivity=sens)["home-rate"]["accepted"] is True


def test_a_single_span_run_accepts_nothing(cfg) -> None:
    """Gate 4 cannot be computed from one span, and the alternative is remembering to look."""
    report, _ = _passing(cfg)
    verdict = gate_verdicts(report)["home-rate"]
    assert verdict["gate4_sensitivity"] is None
    assert verdict["accepted"] is False
    assert "not evaluated" in verdict["gate4_reason"]


def test_the_family_wise_correction_is_binding(cfg) -> None:
    """`dc-copula` passed a rule that printed "BH rejects 0 of 3" beside its own acceptance."""
    report, sens = _passing(cfg)
    report.fdr["rejected"]["home-rate"] = False
    report.fdr["p_adjusted"]["home-rate"] = 0.097
    verdict = gate_verdicts(report, sensitivity=sens)["home-rate"]
    assert verdict["gate3_family_wise"] is False and verdict["accepted"] is False


def test_a_sensitivity_span_that_leans_the_other_way_blocks_acceptance(cfg) -> None:
    """The `dc-copula` case: exactly zero on the decade it was not selected against."""
    report, _ = _passing(cfg)
    verdict = gate_verdicts(report, sensitivity={"home-rate": {"p_a_better": 0.488}})["home-rate"]
    assert verdict["gate4_sensitivity"] is False and verdict["accepted"] is False


def test_the_sensitivity_gate_is_deliberately_weak(cfg) -> None:
    """It asks the earlier decade to lean the same way, not to reach significance."""
    report, _ = _passing(cfg)
    for p_better, expected in ((0.51, True), (0.5, True), (0.49, False)):
        verdict = gate_verdicts(
            report, sensitivity={"home-rate": {"p_a_better": p_better}}
        )["home-rate"]
        assert verdict["gate4_sensitivity"] is expected, p_better


def test_an_unevaluable_market_gate_is_not_a_failure_and_still_blocks_acceptance(cfg) -> None:
    """No market coverage is reported as not evaluable, never as a failed gate. It still cannot
    accept: a gate that was not run has not been passed, which is how a missing gate 4 has always
    been read. Until 2026-12-14 this test asserted the opposite."""
    report, sens = _passing(cfg)
    report.arms[0].vs_market = report.arms[1].vs_market = None
    verdict = gate_verdicts(report, sensitivity=sens)["home-rate"]
    assert verdict["gate2_vs_market"] is None and verdict["accepted"] is False
    assert verdict["gate2_reason"].startswith("not evaluable: ")
    assert "priced no match" in verdict["gate2_reason"]


# --- the real corpus ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real(cfg):
    """The real corpus, projected to the columns this file's tests actually read.

    The cached corpus carries 193 columns and materialising all of them costs ~400 MB — enough,
    on a machine whose commit limit is already stretched, to leave the paired bootstrap unable to
    allocate its two contiguous ~300 MB arrays. Projecting in the read rather than afterwards is
    what fixes that; trimming a loaded frame gives back almost nothing, because pandas has already
    built every block. Every market family is kept, so no test loses a benchmark it could ask for.
    """
    import pyarrow.parquet as pq

    from plmodel.data.odds import FAMILIES

    path = cfg.cache_dir / "matches.parquet"
    if not path.exists():
        pytest.skip("run `pl ingest` first")
    keep = [
        "date", "division", "season", "played", "result",
        "home_team", "away_team", "home_goals", "away_goals",
        "home_match_index", "away_match_index", "home_sot", "away_sot",
        *(column for family in FAMILIES.values() for column in family.columns),
    ]
    available = set(pq.ParquetFile(path).schema.names)
    corpus = pd.read_parquet(path, columns=[c for c in keep if c in available])
    div = corpus[corpus["division"] == cfg.backtest.prediction_division]
    played = div[div["played"]].sort_values("date", kind="stable").reset_index(drop=True)
    return div, played


@pytest.mark.integration
def test_the_first_milestone(cfg, real) -> None:
    """`pl compare --arms uniform,home-always` end to end — the harness before any model."""
    history, matches = real
    splits = walk_forward(
        matches,
        first_season=cfg.backtest.test_span.first_season,
        last_season=cfg.backtest.test_span.last_season,
        min_train_matches=cfg.backtest.min_train_matches,
    )
    report = run_compare(
        matches, splits, cfg, ["uniform", "home-always"], history=history,
        n_bins=cfg.audit.calibration_bins, big_six=cfg.audit.big_six,
    )
    payload = report_json(report)

    assert payload["acceptance_rule"] == cfg.acceptance_rule
    assert payload["splits"]["n_splits"] == 1153
    assert report.arms[0].pooled["n"] == 3800
    # Gate 2 is scored against bet365's Friday line since 2026-11-18, which prices the whole test
    # decade; the closing average it replaced (2,660 matches from 2019/20) is still reported.
    assert payload["market"]["n_covered"] == 3800
    assert payload["market"]["diagnostics"]["avg_closing"]["n_covered"] == 2660
    assert payload["arms"]["home-always"]["vs_baseline"]["delta_rps"] > 0  # far worse, as it must be
    assert payload["verdicts"]["home-always"]["accepted"] is False


@pytest.mark.integration
def test_market_lands_in_the_published_band(cfg, real) -> None:
    """An external check on the whole odds path: the de-vigged closing line should score
    RPS ~0.19-0.20, the range the literature reports for a sharp market."""
    history, matches = real
    splits = walk_forward(
        matches,
        first_season=cfg.backtest.test_span.first_season,
        last_season=cfg.backtest.test_span.last_season,
        min_train_matches=cfg.backtest.min_train_matches,
    )
    report = run_compare(
        matches, splits, cfg, ["uniform"], history=history,
        n_bins=cfg.audit.calibration_bins, big_six=cfg.audit.big_six,
    )
    assert 0.19 <= report.market["rps_market"] <= 0.20


def test_the_staleness_slice_is_defined_before_kickoff(cfg) -> None:
    """The regime partition the dynamic-model literature never isolates.

    Both keys are causal: how many matches each side has already played, and what month it is.
    Neither reads the result, so a match can be assigned to its regime the moment it is scheduled.
    """
    from plmodel.eval.slices import add_slice_columns

    rows = pd.DataFrame({
        "date": pd.to_datetime(["2024-08-17", "2024-02-10", "2024-11-09", "2024-02-03"]),
        "season": ["2024-25"] * 4,
        "home_team": ["Arsenal", "Arsenal", "Arsenal", "Everton"],
        "away_team": ["Chelsea", "Chelsea", "Chelsea", "Fulham"],
        "home_match_index": [1, 24, 12, 3],
        "away_match_index": [1, 25, 13, 4],
    })
    out = add_slice_columns(
        rows, history=rows.assign(division="E0"), division="E0", big_six=cfg.audit.big_six,
    )
    assert out["slice_staleness"].tolist() == [
        "early_season", "post_january_window", "settled", "early_season"
    ]


@pytest.mark.integration
def test_slices_partition_the_pool(cfg, real) -> None:
    """Every slice must account for every match exactly once."""
    history, matches = real
    splits = walk_forward(
        matches,
        first_season=cfg.backtest.test_span.first_season,
        last_season=cfg.backtest.test_span.last_season,
        min_train_matches=cfg.backtest.min_train_matches,
    )
    report = run_compare(
        matches, splits, cfg, ["home-rate"], history=history,
        n_bins=cfg.audit.calibration_bins, big_six=cfg.audit.big_six,
    )
    slices = report.arms[0].slices
    for key, group in slices.groupby("slice"):
        assert group["n"].sum() == 3800, f"slice {key} does not partition the pool"


@pytest.mark.integration
def test_promoted_teams_are_a_meaningful_share(cfg, real) -> None:
    """Three teams come up each season and play 38 matches apiece, so roughly 108 of a season's
    380 fixtures involve one — about 28%, not the ~15% the build brief estimated."""
    history, matches = real
    splits = walk_forward(
        matches,
        first_season=cfg.backtest.test_span.first_season,
        last_season=cfg.backtest.test_span.last_season,
        min_train_matches=cfg.backtest.min_train_matches,
    )
    report = run_compare(
        matches, splits, cfg, ["uniform"], history=history,
        n_bins=cfg.audit.calibration_bins, big_six=cfg.audit.big_six,
    )
    counts = report.matches["slice_promoted"].value_counts()
    share = counts["involves_promoted"] / counts.sum()
    assert 0.25 <= share <= 0.32


def test_a_declared_family_can_flip_gate_three(cfg) -> None:
    """The pre-commitment has to be enforceable by the machinery, not applied afterwards in prose.

    An arm scored alone clears an uncorrected gate 3. Declared as one of three serial re-scorings —
    which is what NOTES.md pre-committed for dc-gas — the same p-value fails. If this could only be
    done by hand, the report would print ACCEPT beside a ledger entry recording reject, which is the
    "computed, printed, and then ignored" failure the four-gate amendment exists to prevent.
    """
    report, sens = _passing(cfg)
    report.fdr = metrics.benjamini_hochberg({"home-rate": 0.03}, alpha=0.05)
    assert gate_verdicts(report, sensitivity=sens)["home-rate"]["accepted"] is True

    report.fdr = metrics.benjamini_hochberg({"home-rate": 0.03}, alpha=0.05, family_size=3)
    verdict = gate_verdicts(report, sensitivity=sens)["home-rate"]
    assert verdict["gate3_family_wise"] is False
    assert verdict["accepted"] is False
    assert "declared family of 3" in verdict["gate3_reason"]


def test_the_gate_three_reason_does_not_round_away_its_own_threshold(cfg) -> None:
    """alpha/3 formatted to two places prints as 0.02, understating how strict the run was."""
    report, sens = _passing(cfg)
    report.fdr = metrics.benjamini_hochberg({"home-rate": 0.9}, alpha=0.05, family_size=3)
    reason = gate_verdicts(report, sensitivity=sens)["home-rate"]["gate3_reason"]
    assert "0.0500" in reason and "0.02" not in reason


def test_a_hand_built_fdr_block_without_a_family_size_still_reports(cfg) -> None:
    """Reports written before the flag existed must still render their gate-3 reason."""
    report, sens = _passing(cfg)
    report.fdr = {"alpha": 0.05, "n_tests": 1, "n_rejected": 0, "threshold": 0.05,
                  "p_adjusted": {"home-rate": 0.09}, "rejected": {"home-rate": False}}
    reason = gate_verdicts(report, sensitivity=sens)["home-rate"]["gate3_reason"]
    assert "declared family of 1" in reason


def test_a_gate_three_rejection_says_which_way_it_ran(cfg) -> None:
    """BH rejects a TWO-SIDED null, so an arm that is decisively WORSE rejects it too.

    The retuned `gbm` did exactly that on the sensitivity span (2026-09-21): BH-adjusted p 0.0140,
    printed as `gate3 pass`, beside an arm losing to the baseline by +0.00073. Nothing was accepted
    — gate 1 had already failed — but the line reads as an endorsement of the arm, and a reader
    scanning four gate labels is exactly who this harness is written for.

    The gate's VALUE is deliberately unchanged: it still reports what BH decided, and narrowing it
    to a one-sided rule would be an amendment to the acceptance rule rather than a wording fix.
    """
    report, sens = _passing(cfg)

    report.arms[1].vs_baseline_dm = {"mean_diff": +0.00073, "p_value": 0.014}
    verdict = gate_verdicts(report, sensitivity=sens)["home-rate"]
    assert "AGAINST this arm" in verdict["gate3_reason"]
    assert "worse, not better" in verdict["gate3_reason"]
    assert verdict["gate3_family_wise"] is True  # the value, not the wording, is what BH said

    report.arms[1].vs_baseline_dm = {"mean_diff": -0.00073, "p_value": 0.014}
    assert "favours the arm" in gate_verdicts(report, sensitivity=sens)["home-rate"]["gate3_reason"]

    # A non-rejection cannot be misread as an endorsement, so it says only what it means.
    report.fdr["rejected"]["home-rate"] = False
    assert "favours" not in gate_verdicts(report, sensitivity=sens)["home-rate"]["gate3_reason"]


def test_the_season_clustered_interval_is_wider_when_the_gain_comes_in_season_blocks() -> None:
    """Review finding F2. The same mean gain, delivered by a few seasons rather than spread evenly,
    should look far less certain once whole seasons are resampled."""
    import numpy as np

    from plmodel.eval.compare import season_clustered_delta

    rng = np.random.default_rng(0)
    seasons = np.repeat([f"s{i}" for i in range(10)], 380)
    base = rng.uniform(0.1, 0.3, seasons.size)
    noise = rng.normal(0, 0.03, seasons.size)
    block_gain = np.where(np.isin(seasons, ["s2", "s6"]), -0.01, 0.0)
    out = season_clustered_delta(base + noise + block_gain, base, seasons, n_boot=4000, seed=1)
    by_match = out["delta"] + np.array([-1.96, 1.96]) * noise.std() / np.sqrt(seasons.size)
    assert out["n_groups"] == 10
    assert (out["ci_high"] - out["ci_low"]) > 1.5 * (by_match[1] - by_match[0])
    assert out["t_ci_low"] < out["delta"] < out["t_ci_high"]
    assert out["seasons_favouring_a"] == sum(v < 0 for v in out["season_means"].values())


# --- the two tracks and the Friday benchmark ------------------------------------------------------

# The arms that read bookmaker prices. Anything else registering on the market-informed track, or
# anything here drifting off it, is a change to this list made on purpose.
MARKET_INFORMED_ARMS = {"odds-ratings", "odds-ratings-ou", "odds-ratings-ou-close",
                        "odds-ratings-ou-close-rho", "odds-ratings-ou-close-slow"}


def test_only_the_named_arms_are_market_informed() -> None:
    """A market-informed arm must say so where it is registered; production must always be an
    independent arm."""
    from plmodel.eval.compare import TRACK_INDEPENDENT, TRACK_MARKET_INFORMED, arm_track

    for name in registered_arms():
        expected = TRACK_MARKET_INFORMED if name in MARKET_INFORMED_ARMS else TRACK_INDEPENDENT
        assert arm_track(name).track == expected, name
    assert arm_track("dc+sot-form").track == TRACK_INDEPENDENT        # production


def test_an_arm_reading_its_own_match_prices_cannot_be_independent() -> None:
    with pytest.raises(ValueError, match="cannot be on the independent track"):
        register("bad-arm-reads-prices", reads_match_prices=True)
    with pytest.raises(ValueError, match="unknown track"):
        register("bad-arm-track", track="semi-informed")


def test_gate2_is_the_friday_line_and_the_close_is_still_reported(cfg) -> None:
    report = _run(cfg, ["uniform", "home-rate"])
    payload = report_json(report)
    assert payload["market"]["benchmark"] == cfg.odds.gate_benchmark == "bet365"
    assert "avg_closing" in payload["market"]["diagnostics"]
    assert "avg_closing" in payload["arms"]["home-rate"]["vs_market_diagnostics"]
    assert payload["arms"]["home-rate"]["track"] == "independent"
    assert "to bet365" in gate_verdicts(report)["home-rate"]["gate2_reason"]


def test_an_arm_reading_its_own_prices_is_gated_on_the_close(cfg) -> None:
    """Its input cannot also be its yardstick: gate 2 moves to the closing market."""
    report, sens = _passing(cfg)
    arm = report.arms[1]
    arm.reads_match_prices, arm.track = True, "market-informed"
    report.arms[0].vs_market_diagnostics["avg_closing"] = {"delta_rps": +0.0050}
    arm.vs_market_diagnostics["avg_closing"] = {"delta_rps": +0.0062}   # worse against the close
    verdict = gate_verdicts(report, sensitivity=sens)["home-rate"]
    assert verdict["gate2_vs_market"] is False                           # though it beat bet365
    assert "to avg_closing" in verdict["gate2_reason"]
    assert verdict["track"] == "market-informed"
