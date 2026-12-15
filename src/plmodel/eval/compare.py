"""The acceptance harness — the standing instrument every candidate change is judged by.

One arm changes one axis. Every arm replays the identical walk-forward splits, is scored on the
identical matches, and is compared to the baseline with the paired bootstrap and a HAC-corrected
Diebold-Mariano. The acceptance rule is read from config and embedded verbatim in the report, so a
report can never claim a rule the project does not hold.

Three guards make this a falsification machine rather than a scoreboard:

**The alignment guard.** Arms are compared per match, so a silent reindex would destroy the
pairing that makes the comparison sensitive in the first place. Row identities are asserted equal
across arms and the run fails loudly rather than reindexing.

**The does-it-do-anything guard.** ``assert_arms_differ`` requires every non-baseline arm's
probability vector to differ from the baseline's, and the baseline to be reproducible bit for bit.
This exists because of the WC2026 false-null trap: a broken experiment returning "no effect" looks
exactly like a correct experiment returning "no effect", and nothing else in a harness can tell
them apart.

**The market gate.** Gate 1 is scored on the full pool; gate 2 on the odds-covered subset, because
the acceptance rule scopes it there. An arm that improves the pooled number while degrading against
the market has optimised the instrument rather than the target — precisely what WC2026's ``rsfit``
arm did, and the reason there are two gates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import dataclasses

import numpy as np
import pandas as pd

from plmodel.config import Config
from plmodel.eval import metrics
from plmodel.eval.backtest import Split, training_frame, validate_splits
from plmodel.eval.calibration import calibration_report
from plmodel.eval.slices import add_slice_columns, all_slices
from plmodel.model.counts import INDEPENDENT_KAPPA, UNIT_SHAPE

# A pool weight this size or larger counts as the channel materially contributing, for
# reporting only — nothing is gated on it. Matches the threshold the reproduction used when
# calling a fitted weight "near zero".
_MATERIAL_POOL_WEIGHT = 0.05

# Columns that identify a match. Two arms disagreeing on these are not comparable.
ALIGN_COLUMNS: tuple[str, ...] = ("date", "division", "home_team", "away_team")

@dataclass(frozen=True)
class ArmContext:
    """Everything a forecaster is allowed to see at one barrier.

    ``state`` is a per-arm scratch dict that persists across the walk — the seam a fitted model
    uses to warm-start from its previous solution and to honour the refit cadence. Model-free arms
    ignore it. Nothing here reaches past the barrier: ``train`` is already filtered by the
    splitter, and ``split.is_refit`` is decided from the barrier's position, never from results.
    """

    split: Split
    test: pd.DataFrame
    train: pd.DataFrame
    cfg: Config
    state: dict
    # Multi-division history for the joint-tier fit, ALREADY truncated at the barrier by
    # ``backtest.training_frame`` -- the same guard the prediction frame goes through, so extra
    # divisions cannot bypass the barrier just because they did not come from ``train``. None for
    # every arm that does not ask for it.
    tiers: pd.DataFrame | None = None


# A forecaster returns (n, 3) probabilities for the context's test rows.
Forecaster = Callable[[ArmContext], np.ndarray]

_REGISTRY: dict[str, Forecaster] = {}

# The two tracks of the acceptance rule (config.yaml). INDEPENDENT arms read match facts only;
# MARKET-INFORMED arms read bookmaker prices of any kind. Production is always independent.
TRACK_INDEPENDENT = "independent"
TRACK_MARKET_INFORMED = "market-informed"


@dataclass(frozen=True)
class ArmTrack:
    """Which track an arm is on, and whether it reads the forecast match's own pre-close prices
    (which moves its gate 2 to the closing market: an input cannot also be the yardstick)."""

    track: str = TRACK_INDEPENDENT
    reads_match_prices: bool = False


_TRACKS: dict[str, ArmTrack] = {}


def register(
    name: str, *, track: str = TRACK_INDEPENDENT, reads_match_prices: bool = False
) -> Callable[[Forecaster], Forecaster]:
    """Register a forecaster under an arm name, on a track.

    Every arm registered so far reads goals, shots, dates and other match facts only, so the
    default is independent. An arm that reads any bookmaker price must say so here: the track is
    stated where the arm is defined, not inferred later from what it happened to do.
    """
    if track not in (TRACK_INDEPENDENT, TRACK_MARKET_INFORMED):
        raise ValueError(f"unknown track {track!r} for arm {name!r}")
    if reads_match_prices and track != TRACK_MARKET_INFORMED:
        raise ValueError(f"arm {name!r} reads match prices, so it cannot be on the independent track")

    def deco(fn: Forecaster) -> Forecaster:
        if name in _REGISTRY:
            raise ValueError(f"forecaster {name!r} already registered")
        _REGISTRY[name] = fn
        _TRACKS[name] = ArmTrack(track=track, reads_match_prices=reads_match_prices)
        return fn

    return deco


def arm_track(name: str) -> ArmTrack:
    """The track an arm was registered on."""
    if name not in _TRACKS:
        raise ValueError(f"unknown arm {name!r}; registered: {registered_arms()}")
    return _TRACKS[name]


def registered_arms() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


@register("uniform")
def _uniform(ctx: ArmContext) -> np.ndarray:
    from plmodel.model.baselines import uniform

    return uniform(ctx.test)


@register("home-always")
def _home_always(ctx: ArmContext) -> np.ndarray:
    from plmodel.model.baselines import home_always

    return home_always(ctx.test)


@register("home-rate")
def _home_rate(ctx: ArmContext) -> np.ndarray:
    """The league's long-run home/draw/away split, estimated from data before the barrier."""
    from plmodel.model.baselines import empirical_base_rate, home_rate

    return home_rate(ctx.test, rate=empirical_base_rate(ctx.train))


@register("dixon-coles")
def _dixon_coles(ctx: ArmContext) -> np.ndarray:
    """Per-team Dixon-Coles, warm-started along the walk and refit on the configured cadence."""
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


def _dc_arm(ctx: "ArmContext", *, ha_mode: str) -> np.ndarray:
    """Shared body for the production model and its home-advantage variants.

    One function so the variants cannot drift from the baseline in any way other than the seam —
    which is what makes the paired delta attributable to the seam alone.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    window = (model.seams.get("home_advantage") or {})
    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
            ha_mode=ha_mode,
            ha_window=(window.get("empty_start"), window.get("empty_end")),
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


@register("ha-trend")
def _ha_trend(ctx: ArmContext) -> np.ndarray:
    """Home advantage carries a linear trend, so the forecast uses its CURRENT value."""
    return _dc_arm(ctx, ha_mode="trend")


@register("ha-empty")
def _ha_empty(ctx: ArmContext) -> np.ndarray:
    """Home advantage carries an explicit behind-closed-doors term."""
    return _dc_arm(ctx, ha_mode="empty")


@register("ha-both")
def _ha_both(ctx: ArmContext) -> np.ndarray:
    return _dc_arm(ctx, ha_mode="trend+empty")


def _tier_arm(ctx: "ArmContext", *, divisions: tuple[str, ...]) -> np.ndarray:
    """Shared body for the joint multi-division fits.

    Every parameter is estimated on the pooled frame and the forecast is made for the prediction
    division only. There is no division term: a team's attack and defence mean the same thing
    wherever it plays, and the opponent's parameters carry the rest, so the lower division's lower
    scoring rate falls out of its teams having weaker attack and defence rather than needing to be
    stated. Promotion and relegation link the two scales -- clubs that have played in both
    divisions are the bridge, and thirty-three seasons supply plenty of them.

    The one thing a pooled fit is *forced* to share is home advantage, and that is the assumption
    worth checking rather than asserting. Measured on 2010-11 onward, the home:away goal ratio is
    1.248 in E0 and 1.248 in E1, agreeing to four decimal places in logs (+0.2216 against +0.2219).
    E2 is materially different at +0.1925, which is why adding it is a separate arm rather than a
    free extension of this one.

    The likelihood half-life stays at the production value. Unlike the Elo-scalar and score-driven
    arms, more divisions is not a substitute for time decay -- it adds teams, not recency -- so
    there is no fairness argument for giving this arm its own memory, and giving it one anyway
    would make the delta a two-axis change. If the arm is accepted, the acceptance rule's mandated
    retune is where the half-life gets to move.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    if ctx.tiers is None:
        raise ValueError(
            f"arm needs multi-division history for {list(divisions)}; pass `tiers=` to run_arm. "
            "Refusing to fall back to the prediction division, which would silently make this arm "
            "the baseline and turn its null into an uninformative one."
        )
    history = ctx.tiers[ctx.tiers["division"].isin(divisions)]
    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_dixon_coles(
            history,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


@register("dc-tiers")
def _dc_tiers(ctx: ArmContext) -> np.ndarray:
    """The plan's Arm 8: fit the top two divisions jointly, forecast the top one.

    A promoted club arrives with no top-flight form and is pinned at the league average by the
    production model. That is not a missing feature but a wrong one: the club has just played
    forty-six competitive matches the model refuses to look at.
    """
    return _tier_arm(ctx, divisions=("E0", "E1"))


@register("dc-tiers3")
def _dc_tiers3(ctx: ArmContext) -> np.ndarray:
    """The same fit one division further down, where home advantage stops matching."""
    return _tier_arm(ctx, divisions=("E0", "E1", "E2"))


@register("dc-gas")
def _dc_gas(ctx: ArmContext) -> np.ndarray:
    """The plan's Arm 3: score-driven dynamic team states on top of the fitted level.

    Two things happen at every barrier and only one of them is a refit. The level parameters honour
    the ordinary refit cadence and warm-start from the previous solution, exactly as the baseline
    does. The **filter always re-runs**, because its whole job is to be current: a state refreshed
    only on refit barriers would be a stale rating pretending to be a dynamic one.

    The arm carries its own half-life, tuned on the tuning span. Decay and dynamics are substitutes
    for one another, so handing this arm the production value would make the comparison a test of
    whose hyperparameter happened to suit whom.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles
    from plmodel.model.dynamics import DynamicFit, GasSpec, filter_states

    model = ctx.cfg.model
    spec = ctx.state.get("spec")
    if spec is None:
        spec = GasSpec.from_seam(
            model.seams.get("dynamics") or {},
            state_bound=model.param_bounds["gas_state"][1],
            fallback_half_life=model.decay_half_life_days,
        )
        ctx.state["spec"] = spec

    level = ctx.state.get("level")
    if level is None or ctx.split.is_refit:
        level = fit_dixon_coles(
            ctx.train,
            half_life_days=spec.half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("level"),
            max_iter=model.max_iter,
        )
        ctx.state["level"] = level

    dynamic = DynamicFit(level, filter_states(ctx.train, level, spec), spec)
    ctx.state.setdefault("fits", []).append(dynamic)
    return dynamic.predict_proba(ctx.test)


def _gbm_spec(cfg: Config):
    """The tree settings, read from config rather than defaulted anywhere in code."""
    from plmodel.model.hybrid import GbmSpec

    gbm = cfg.model.gbm
    return GbmSpec(
        n_estimators=int(gbm["n_estimators"]),
        learning_rate=float(gbm["learning_rate"]),
        num_leaves=int(gbm["num_leaves"]),
        min_data_in_leaf=int(gbm["min_data_in_leaf"]),
        seed=int(cfg.seed),
    )


def _hybrid_parents(ctx: "ArmContext") -> tuple[np.ndarray, np.ndarray]:
    """``(dc_probs, gbm_probs)`` at this barrier, from one shared Dixon-Coles fit.

    Shared on purpose. The tree model consumes the level fit's abilities, so refitting the level
    separately for each parent would let them drift apart in ways that have nothing to do with the
    axis under test.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles
    from plmodel.model.hybrid import fit_hybrid

    model = ctx.cfg.model
    if ctx.state.get("level") is None or ctx.split.is_refit:
        ctx.state["level"] = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("level"),
            max_iter=model.max_iter,
        )
        ctx.state["hybrid"] = fit_hybrid(
            ctx.train, ctx.state["level"], spec=_gbm_spec(ctx.cfg)
        )
        ctx.state.setdefault("fits", []).append(ctx.state["hybrid"])
    return (
        ctx.state["level"].predict_proba(ctx.test),
        ctx.state["hybrid"].predict_proba(ctx.test),
    )


@register("gbm")
def _gbm(ctx: ArmContext) -> np.ndarray:
    """The gradient-boosted parent on its own.

    Run because an ensemble result is uninterpretable without it. "The blend beat the baseline" and
    "the blend beat both its parents" are different claims, and only the second is an ensemble
    result rather than a better single model wearing a blend's clothes.
    """
    return _hybrid_parents(ctx)[1]


def _blend_arm(ctx: "ArmContext", *, fixed_weight: float | None) -> np.ndarray:
    """Logarithmic pool of the two parents, at a fixed weight or one fitted online.

    With ``fixed_weight=None`` the weight is chosen at every barrier by minimising log loss over
    every EARLIER barrier's already-resolved forecasts -- matches that are all strictly before this
    barrier, so the choice is leak-free by construction. Until enough resolved history has
    accumulated the weight is pinned at zero, which makes the arm exactly the goals baseline rather
    than a guess.
    """
    from plmodel.model.baselines import outcomes_of
    from plmodel.reproduce.pooling import fit_pair_weight, log_pool

    seam = ctx.cfg.model.seams.get("ensemble") or {}
    dc_probs, gbm_probs = _hybrid_parents(ctx)

    weight = fixed_weight
    if weight is None:
        weight = 0.0
        resolved = ctx.state.setdefault("resolved", [])
        if resolved:
            past_outcomes = np.concatenate([r[2] for r in resolved])
            if len(past_outcomes) >= int(seam["min_pool_history"]):
                weight = fit_pair_weight(
                    np.vstack([r[1] for r in resolved]),
                    np.vstack([r[0] for r in resolved]),
                    past_outcomes,
                    n_grid=int(seam["pool_weight_grid"]),
                )["weight"]
        resolved.append((dc_probs, gbm_probs, outcomes_of(ctx.test)))

    ctx.state.setdefault("weights", []).append(float(weight))
    return log_pool([gbm_probs, dc_probs], [weight, 1.0 - weight])


@register("ens-gbm")
def _ens_gbm(ctx: ArmContext) -> np.ndarray:
    """The blend with its weight fitted by predictive likelihood -- the arm the plan specifies."""
    return _blend_arm(ctx, fixed_weight=None)


@register("ens-gbm-half")
def _ens_gbm_half(ctx: ArmContext) -> np.ndarray:
    """The blend at the fixed even split the WC2026 project shipped."""
    seam = ctx.cfg.model.seams.get("ensemble") or {}
    return _blend_arm(ctx, fixed_weight=float(seam["even_split_weight"]))


def _decay_arm(ctx: "ArmContext", *, dynamics: bool) -> np.ndarray:
    """Shared body for the per-parameter-decay arms.

    One half-life governs every parameter in the production fit. Three measurements say that is one
    number doing two jobs: home advantage falls +0.2711 -> +0.1774 across the test decade, the
    goal-rate bias is three times worse on away goals than home, and 2023-24 moved the league's
    scoring level faster than a 730-day memory can follow. Meanwhile the score-driven arm wants the
    opposite -- a long memory, because its states are what make old data usable -- and today it can
    only buy that by also buying a stale home advantage.

    The half-lives come from the seam even though the seam ships off, exactly as the dynamics arm
    reads its tuned recursion from a seam whose ``enabled`` is false. ``enabled=True`` here says
    "switch it on for this arm" and nothing else; the values themselves stay in one place, so an
    arm and production can never disagree about what they are.

    **The team half-life for the dynamic arm is the dynamics seam's, not this one's.** The decay
    grid was searched against the STATIC model, where team strength wants a short memory; the
    score-driven arm has already had its own team memory tuned to convergence and wants a much
    longer one. Composing each value where it was tuned is the honest assembly. It is still an
    approximation -- the level and home-advantage optima could differ between a static and a
    dynamic model -- and if this arm is accepted, the acceptance rule's mandated retune is where
    its own axes get to move.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles
    from plmodel.model.dynamics import DynamicFit, GasSpec, filter_states

    model = ctx.cfg.model
    decay = ctx.state.get("decay")
    if decay is None:
        decay = model.decay_spec(enabled=True)
        if decay is None:
            raise ValueError(
                "the decay seam's three half-lives are all equal, so this arm would be the "
                "baseline; tune them on the tuning span before running it"
            )
        if dynamics:
            gas = GasSpec.from_seam(
                model.seams.get("dynamics") or {},
                state_bound=model.param_bounds["gas_state"][1],
                fallback_half_life=model.decay_half_life_days,
            )
            decay = dataclasses.replace(decay, team=gas.half_life_days)
            ctx.state["spec"] = gas
        ctx.state["decay"] = decay

    level = ctx.state.get("level")
    if level is None or ctx.split.is_refit:
        level = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("level"),
            max_iter=model.max_iter,
            decay=decay,
        )
        ctx.state["level"] = level

    if not dynamics:
        ctx.state.setdefault("fits", []).append(level)
        return level.predict_proba(ctx.test)

    # The filter always re-runs, exactly as it does for dc-gas: a state refreshed only on refit
    # barriers would be a stale rating pretending to be a dynamic one.
    gas = ctx.state["spec"]
    dynamic = DynamicFit(level, filter_states(ctx.train, level, gas), gas)
    ctx.state.setdefault("fits", []).append(dynamic)
    return dynamic.predict_proba(ctx.test)


@register("dc-shrink")
def _dc_shrink(ctx: ArmContext) -> np.ndarray:
    """General hierarchical shrinkage: every club's attack and defence pulled toward the league.

    Arm 1 fought this model to a draw with four parameters against sixty-seven and named the
    diagnosis -- per-team strengths are over-parameterised relative to the information available.
    Arm 6 is the evidence of a gain: its European flag turned out to be moving strength out of the
    six flagged clubs, attack and defence together by 0.024 log-goals each, and helping most where
    its own covariate contributed nothing. This arm makes that move directly instead of paying for
    it with a spurious calendar term.

    Arm 11 is the special case and it stopped: the promoted-club prior reached 28% of fixtures and
    improved the tuning window by -0.00059, below what this corpus can resolve. This is the general
    case, on 100% of fixtures.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    shrinkage = ctx.state.get("shrinkage")
    if shrinkage is None:
        shrinkage = model.shrinkage_spec(enabled=True)
        if shrinkage is None:
            raise ValueError(
                "dc-shrink needs a non-zero model.seams.shrinkage.strength; at zero the seam is "
                "the baseline and the arm would not differ from it"
            )
        ctx.state["shrinkage"] = shrinkage

    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
            shrinkage=shrinkage,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


@register("dc-promo")
def _dc_promo(ctx: ArmContext) -> np.ndarray:
    """The promotion prior: a promoted club scored against promoted clubs, not the league average.

    The baseline drops a club below ``min_effective_share`` from the fit and scores it at attack =
    defence = 0. Twelve of the thirty promoted clubs since 2016-17 land there, and the league
    average is wrong for them by about -0.30 in log attack and -0.27 in log solidity, on 28% of
    every season's fixtures. Four arms have pointed here; this is the first to aim at it directly.

    **From E0 alone.** Arm 8 went after the same clubs with real Championship results and failed
    backwards, because a pooled fit learns the divisions' gap from the clubs that have played in
    both and those are the parachute-payment sides. The prior here is estimated from promoted
    clubs' own top-flight records, per barrier, from training rows only.

    The shrinkage comes from the seam even though the seam ships off, exactly as the decay and
    dynamics arms read their tuned values from seams whose ``enabled`` is false. ``enabled=True``
    says "switch it on for this arm" and nothing else.
    """
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    promotion = ctx.state.get("promotion")
    if promotion is None:
        promotion = model.promotion_spec(enabled=True)
        if promotion is None:
            raise ValueError("dc-promo needs model.seams.promotion; the seam block is missing")
        ctx.state["promotion"] = promotion

    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
            promotion=promotion,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


@register("dc-decay")
def _dc_decay(ctx: ArmContext) -> np.ndarray:
    """Per-parameter decay alone: the memory split, with no dynamic states."""
    return _decay_arm(ctx, dynamics=False)


@register("dc-gas-decay")
def _dc_gas_decay(ctx: ArmContext) -> np.ndarray:
    """Both: score-driven states on a level whose parameters each carry their own memory."""
    return _decay_arm(ctx, dynamics=True)


def _family_arm(ctx: "ArmContext", *, marginal: str, dependence: str) -> np.ndarray:
    """Shared body for the alternative scoreline families.

    One function so the four cells of the marginal-by-dependence square cannot drift from each
    other, and so the only thing that separates any of them from the production model is the family
    itself: same half-life, same cold-start rule, same warm-started refit cadence.

    The half-life is deliberately NOT re-tuned per family, unlike the score-driven and Elo arms.
    Those two replace the mechanism that tracks change over time, so handing them the production
    memory would have been a handicap. A count law and a dependence device say nothing about time
    at all -- they change the shape of a single match's scoreline distribution -- so there is no
    fairness argument here, and giving one anyway would turn a one-axis test into a two-axis one.
    """
    from plmodel.model.counts import CountSpec
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    spec = CountSpec(
        marginal=marginal,
        dependence=dependence,
        n_series_terms=int(model.seams["scoreline"]["n_series_terms"]),
    )
    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
            family=spec,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


@register("dc-copula")
def _dc_copula(ctx: ArmContext) -> np.ndarray:
    """Poisson margins, Frank copula: the dependence device changed and nothing else."""
    return _family_arm(ctx, marginal="poisson", dependence="frank")


@register("dc-weibull")
def _dc_weibull(ctx: ArmContext) -> np.ndarray:
    """Weibull counts, tau correction: the marginal law changed and nothing else."""
    return _family_arm(ctx, marginal="weibull", dependence="tau")


@register("dc-weibull-copula")
def _dc_weibull_copula(ctx: ArmContext) -> np.ndarray:
    """Both at once -- the specification the literature actually proposes."""
    return _family_arm(ctx, marginal="weibull", dependence="frank")


def _context_arm(
    ctx: "ArmContext", *, terms: tuple[str, ...], mode: str, with_e1: bool = False,
    promotion: bool = False,
) -> np.ndarray:
    """Shared body for the match-context arms.

    One function so the four combinations cannot drift from each other, and so the only thing
    separating any of them from the production model is which context terms the design carries:
    same half-life, same cold-start rule, same tau correction with the same fitted rho, same
    warm-started refit cadence.

    The history is handed to ``predict_proba`` as well as to the fit, because unlike the
    home-advantage terms these do NOT vanish at prediction time. How long each side has rested and
    whether it is in Europe are both known before kickoff, so using them is leak-free — and the
    history reaches no further than the barrier, because the splitter truncated it.
    """
    from plmodel.model.covariates import FORM_COLUMNS, promotion_map
    from plmodel.model.dixon_coles import fit_dixon_coles

    model = ctx.cfg.model
    spec = model.covariate_spec(terms=terms, mode=mode)
    if with_e1:
        if ctx.tiers is None:
            raise ValueError(
                "this arm reads Championship rows; pass `tiers=` to run_arm. Refusing to run on "
                "E0 alone, which would silently make it the recency-bounded arm."
            )
        # Only the columns the term reads. Every fit keeps its spec, so a full-width copy here is
        # held once per barrier for the whole walk -- 192 columns of it exhausted memory on the
        # 1,153-barrier test decade. Nothing else is read, so this changes no number.
        e1 = ctx.tiers.loc[ctx.tiers["division"] == "E1", list(FORM_COLUMNS)].reset_index(drop=True)
        spec = dataclasses.replace(spec, e1_rows=e1)
    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        if with_e1:
            # Recorded per refit so the report can show what the map did over the walk.
            ctx.state.setdefault("e1_maps", []).append(promotion_map(
                ctx.train, spec.e1_rows, window=spec.sot_form_window,
                min_promotions=spec.sot_form_e1_min_promotions,
            ))
        previous = fit_dixon_coles(
            ctx.train,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("fit"),
            max_iter=model.max_iter,
            covariates=spec,
            cov_division=ctx.cfg.backtest.prediction_division,
            promotion=model.promotion_spec(enabled=True) if promotion else None,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test, ctx.train)


@register("rest")
def _rest(ctx: ArmContext) -> np.ndarray:
    """Differential days of rest, one parameter. The plan's primary term."""
    return _context_arm(ctx, terms=("rest",), mode="diff")


@register("rest-euro")
def _rest_euro(ctx: ArmContext) -> np.ndarray:
    """Differential rest plus the European-commitment flag — the arm the plan specifies."""
    return _context_arm(ctx, terms=("rest", "euro"), mode="diff")


@register("rest-split")
def _rest_split(ctx: ArmContext) -> np.ndarray:
    """Differential rest with its attack and defence halves free rather than tied.

    Tests the restriction the differential encoding imposes: that a tired side scores less by
    exactly as much as it concedes more. Same information, one more parameter.
    """
    return _context_arm(ctx, terms=("rest",), mode="split")


@register("dc+sot-form")
def _dc_sot_form(ctx: ArmContext) -> np.ndarray:
    """Trailing shots-on-target differential as one coefficient on top of the goal-based strengths.

    The external-regressor construction of the shots hypothesis. ``dc+sot`` put shots INSIDE the
    likelihood as a second channel sharing the strengths, and was null; here the strengths are the
    production model's and shots can only add what they have not already absorbed.
    """
    return _context_arm(ctx, terms=("sot_form",), mode="diff")


@register("dc+sot-form+promo")
def _dc_sot_form_promo(ctx: ArmContext) -> np.ndarray:
    """Production with the promotion prior switched on.

    Arm 11 ran the prior on plain Dixon-Coles under the cold-start bar as it was before 2026-11-18,
    which pinned clubs for 2.3-8.9 effective matches instead of ~15, and found the pin inert. With
    the bar restored, the pin touches 1.5x (tuning) to 4.5x (test) as many fixtures. Same body as
    production, so the prior is the only difference. Pre-registered 2026-12-15.
    """
    return _context_arm(ctx, terms=("sot_form",), mode="diff", promotion=True)


@register("odds-ratings", track=TRACK_MARKET_INFORMED)
def _odds_ratings(ctx: ArmContext) -> np.ndarray:
    """Ratings fitted to the goal rates implied by EARLIER matches' 1X2 prices (market-informed).

    The forecast match's own price is never read, so ``reads_match_prices`` stays False and gate 2
    is the Friday line as for every arm.
    """
    return _odds_ratings_arm(ctx, use_over_under=False)


@register("odds-ratings-ou", track=TRACK_MARKET_INFORMED)
def _odds_ratings_ou(ctx: ArmContext) -> np.ndarray:
    """`odds-ratings` with the goal level taken from earlier matches' over/under prices.

    Matches priced on both markets are inverted from the 1X2 supremacy and P(over 2.5), so the
    level comes from the market that prices it; the 1X2-only inversion under-states goals by 9-13%
    (NOTES.md, 2026-11-24). Everything else is the incumbent's, shared through one body.
    """
    return _odds_ratings_arm(ctx, use_over_under=True)


@register("odds-ratings-ou-close", track=TRACK_MARKET_INFORMED)
def _odds_ratings_ou_close(ctx: ArmContext) -> np.ndarray:
    """`odds-ratings-ou` fed earlier matches' CLOSING prices where they exist (market-informed).

    A played match's close was set before it kicked off, so it is as leak-free as its Friday price
    and has absorbed the team news and late money the Friday price had not. Closing first, then the
    incumbent's pre-close sources, per row, for both markets. The forecast match's own price is
    still never read, so gate 2 is the Friday line. Pre-registered 2026-12-14.
    """
    return _odds_ratings_arm(ctx, use_over_under=True, closing=True)


@register("odds-ratings-ou-close-rho", track=TRACK_MARKET_INFORMED)
def _odds_ratings_ou_close_rho(ctx: ArmContext) -> np.ndarray:
    """`odds-ratings-ou-close` forecasting the market's own draw (market-informed).

    Dixon-Coles' rho, set at each refit to the decay-weighted mean of the rho earlier matches'
    draw prices imply. Rho leaves the two numbers the rates are inverted from unchanged, so every
    rating is the incumbent's; only the draw it forecasts moves. Pre-registered 2026-12-14.
    """
    return _odds_ratings_arm(ctx, use_over_under=True, closing=True, draw=True)


@register("odds-ratings-ou-close-slow", track=TRACK_MARKET_INFORMED)
def _odds_ratings_ou_close_slow(ctx: ArmContext) -> np.ndarray:
    """`odds-ratings-ou-close` with a year's memory for the league level and home advantage.

    The two league-wide terms are fitted at `odds_ratings.level_half_life_days`, the team terms at
    the usual 30 days with those held fixed. Pre-registered 2026-12-15.
    """
    return _odds_ratings_arm(ctx, use_over_under=True, closing=True, slow=True)


def _odds_ratings_arm(ctx: ArmContext, *, use_over_under: bool, closing: bool = False,
                      draw: bool = False, slow: bool = False) -> np.ndarray:
    """Shared body of the odds-ratings arms.

    Prices are de-vigged and inverted once per walk, over the walk's whole frame, because doing it
    every barrier would cost 12 s x 1,153; each barrier then reads only the rows of its own training
    prefix, and the fit itself refuses any row dated on or after the barrier. In the live path
    there is no walk frame and the training rows are used.
    """
    from plmodel.model.odds_ratings import fit_odds_ratings, implied_rho, market_rates

    oc = ctx.cfg.odds_ratings
    if oc is None:
        raise ValueError("config.yaml has no odds_ratings section")
    source = ctx.state.get("matches")
    if source is None or len(source) < len(ctx.train) or not source.index[: len(ctx.train)].equals(
        ctx.train.index
    ):
        source = ctx.train                                  # live path: the training rows only
    cache = ctx.state.setdefault("odds_rates", {})
    key = (id(source), len(source), use_over_under, closing)
    families = oc.closing_families if closing else oc.families
    from plmodel.data.odds import OVER_UNDER_CLOSING_FIRST

    sources = OVER_UNDER_CLOSING_FIRST if closing else None
    if key not in cache:
        cache[key] = market_rates(
            source, families, use_over_under=use_over_under,
            max_goals=ctx.cfg.model.max_goals, tolerance=oc.inversion_tolerance,
            max_iter=oc.inversion_max_iter, over_under_sources=sources,
        )
    rates = cache[key][: len(ctx.train)]                    # the training prefix, nothing after it
    rho_obs = None
    if draw:
        rho_key = ("rho", *key)
        if rho_key not in cache:
            cache[rho_key] = implied_rho(source, families, cache[key],
                                         max_goals=ctx.cfg.model.max_goals,
                                         over_under_sources=sources)
        rho_obs = cache[rho_key][: len(ctx.train)]
    ratings = fit_odds_ratings(
        ctx.train, rates, ref_date=ctx.split.barrier, half_life_days=oc.half_life_days,
        ridge=oc.ridge, lookback_days=oc.lookback_days, rho_obs=rho_obs,
        level_half_life_days=oc.level_half_life_days if slow else None,
    )
    ctx.state.setdefault("odds_fits", []).append(ratings)
    return ratings.predict_proba(ctx.test, ctx.cfg.model.max_goals)


@register("dc+sot-form-recent")
def _dc_sot_form_recent(ctx: ArmContext) -> np.ndarray:
    """`dc+sot-form` with the form window bounded to matches in the last year.

    Corrects a defect rather than adding information: production's term reads a promoted club's
    form from its last Premier League spell however old. Bounded, that club's term is off until it
    has played in its new spell, and no other club's term changes. Pre-registered 2026-11-17.
    """
    return _context_arm(ctx, terms=("sot_form_recent",), mode="diff")


@register("dc+sot-form+e1")
def _dc_sot_form_e1(ctx: ArmContext) -> np.ndarray:
    """The bounded form term, fed by the club's recent Championship matches as well.

    Each E1 match's differential is mapped onto the E0 scale by a level and slope refitted at every
    barrier from completed promotions (shots only). It is the first arm aimed at WHICH promoted
    club is good rather than at promoted clubs as a group. Pre-registered 2026-11-17.
    """
    return _context_arm(ctx, terms=("sot_form_e1",), mode="diff", with_e1=True)


# Arms that read divisions beyond the prediction division, and so need `tiers=` from the caller.
ARMS_NEEDING_TIERS: frozenset[str] = frozenset({"dc-tiers", "dc-tiers3", "dc+sot-form+e1"})


@register("congestion")
def _congestion(ctx: ArmContext) -> np.ndarray:
    """Matches already played in a trailing window, instead of the gap since the last one.

    A club that played twice in eight days and one that played once are both "four days rested";
    this is the measurement that can tell them apart.
    """
    return _context_arm(ctx, terms=("congestion",), mode="diff")


def _pooled_channel_arm(ctx: "ArmContext", *, channel_name: str) -> np.ndarray:
    """Goals model logarithmically pooled with a chance-creation channel.

    This is the arm the plan actually specifies. Running the channel *instead of* goals is a
    different and much weaker proposition — Pitcan's shots model loses to his goals model outright,
    yet still earns 0.35 weight beside it, because the question is whether it carries information
    the goals model lacks, not whether it is better on its own.

    The weight is fitted **online, on forecasts this walk has already made and whose results have
    since landed**. At each barrier the pool weight minimises log loss over every earlier barrier's
    out-of-sample forecasts. That is leak-free by construction — those matches are all strictly
    before the current barrier — and it is the only way to fit the weight on genuinely
    out-of-sample predictions without surrendering a season of the test pool to a validation
    window. Until enough resolved history has accumulated the weight is pinned at zero, which makes
    the arm exactly the goals baseline rather than a guess.
    """
    from plmodel.model.channels import fit_channel_model, get_channel
    from plmodel.model.dixon_coles import fit_dixon_coles
    from plmodel.reproduce.pooling import fit_pair_weight, log_pool

    from plmodel.model.baselines import outcomes_of

    model = ctx.cfg.model
    observation = model.seams.get("observation") or {}
    min_history = int(observation.get("min_pool_history", 0))
    grid = int(observation.get("pool_weight_grid", 0))
    channel = get_channel(channel_name)

    if previous_needs_refit := (ctx.state.get("goals_fit") is None or ctx.split.is_refit):
        ctx.state["goals_fit"] = fit_dixon_coles(
            ctx.train, half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier, max_goals=model.max_goals,
            param_bounds=model.param_bounds, min_effective_share=model.min_effective_share,
            warm_start=ctx.state.get("goals_fit"), max_iter=model.max_iter,
        )
        try:
            ctx.state["channel_fit"] = fit_channel_model(
                ctx.train, channel=channel, half_life_days=model.decay_half_life_days,
                ref_date=ctx.split.fit_barrier, max_goals=model.max_goals,
                param_bounds=model.param_bounds,
                min_effective_share=model.min_effective_share,
                max_iter=model.max_iter, warm_start=ctx.state.get("channel_fit"),
            )
        except ValueError:
            # The channel has no history yet. Recorded, and the pool falls back to goals alone
            # rather than inventing a forecast.
            ctx.state["channel_fit"] = None
            ctx.state["n_barriers_without_channel"] = (
                ctx.state.get("n_barriers_without_channel", 0) + 1
            )

    goals_probs = ctx.state["goals_fit"].predict_proba(ctx.test)
    channel_fit = ctx.state.get("channel_fit")
    if channel_fit is None:
        ctx.state.setdefault("weights", []).append(0.0)
        return goals_probs
    channel_probs = channel_fit.predict_proba(ctx.test)

    # Fit the weight on everything this walk has already forecast and seen resolved.
    resolved = ctx.state.setdefault("resolved", [])
    weight = 0.0
    if resolved:
        past_goals = np.vstack([r[0] for r in resolved])
        past_channel = np.vstack([r[1] for r in resolved])
        past_outcomes = np.concatenate([r[2] for r in resolved])
        if len(past_outcomes) >= min_history:
            weight = fit_pair_weight(
                past_channel, past_goals, past_outcomes, n_grid=grid
            )["weight"]

    ctx.state.setdefault("weights", []).append(weight)
    resolved.append((goals_probs, channel_probs, outcomes_of(ctx.test)))
    return log_pool([channel_probs, goals_probs], [weight, 1.0 - weight])


@register("dc+xg")
def _dc_plus_xg(ctx: ArmContext) -> np.ndarray:
    """The plan's Arm 4: expected goals as a second observation channel, log-pooled."""
    return _pooled_channel_arm(ctx, channel_name="xg")


@register("dc+sot")
def _dc_plus_sot(ctx: ArmContext) -> np.ndarray:
    """The same pool with shots on target, so the two channels can be compared directly."""
    return _pooled_channel_arm(ctx, channel_name="sot")


@register("dc+sot-form+shots")
def _dc_sot_form_shots(ctx: ArmContext) -> np.ndarray:
    """Production pooled with a shots-on-target model on its OWN memory.

    Arm 4's `dc+sot` fitted its channel at the goals model's half-life; the Pitcan reproduction had
    already shown a shots model wants a far shorter one, so the short-memory channel was never
    tested. Production's fit and forecast are exactly `dc+sot-form`'s; the channel is fitted at
    `observation.channel_half_life_days`, and the pool weight is fitted online as Arm 4's was, on
    earlier forecasts whose results have landed, pinned at zero until `min_pool_history` have.
    Without shots history the arm IS production. Pre-registered 2026-12-15.
    """
    from plmodel.model.baselines import outcomes_of
    from plmodel.model.channels import fit_channel_model, get_channel
    from plmodel.reproduce.pooling import fit_pair_weight, log_pool

    model = ctx.cfg.model
    observation = model.seams.get("observation") or {}
    half_life = observation.get("channel_half_life_days")
    if half_life is None:
        raise ValueError(
            "dc+sot-form+shots needs observation.channel_half_life_days, chosen on the tuning span "
            "from observation.channel_half_life_grid; it is not set"
        )
    production = _context_arm(ctx, terms=("sot_form",), mode="diff")
    if not ctx.state.get("shots_fitted") or ctx.split.is_refit:
        try:
            ctx.state["shots_fit"] = fit_channel_model(
                ctx.train, channel=get_channel("sot"), half_life_days=float(half_life),
                ref_date=ctx.split.fit_barrier, max_goals=model.max_goals,
                param_bounds=model.param_bounds, min_effective_share=model.min_effective_share,
                max_iter=model.max_iter, warm_start=ctx.state.get("shots_fit"),
            )
        except ValueError:
            ctx.state["shots_fit"] = None                   # no shots history yet: production alone
        ctx.state["shots_fitted"] = True
    shots = ctx.state.get("shots_fit")
    if shots is None:
        ctx.state.setdefault("weights", []).append(0.0)
        return production
    shots_probs = shots.predict_proba(ctx.test)

    resolved = ctx.state.setdefault("resolved", [])
    weight = 0.0
    if resolved:
        past_outcomes = np.concatenate([r[2] for r in resolved])
        if len(past_outcomes) >= int(observation.get("min_pool_history", 0)):
            weight = fit_pair_weight(
                np.vstack([r[1] for r in resolved]), np.vstack([r[0] for r in resolved]),
                past_outcomes, n_grid=int(observation.get("pool_weight_grid", 0)),
            )["weight"]
    ctx.state.setdefault("weights", []).append(float(weight))
    resolved.append((production, shots_probs, outcomes_of(ctx.test)))
    if weight == 0.0:
        return production                                   # exactly production, not a renormalised copy
    return log_pool([shots_probs, production], [weight, 1.0 - weight])


@register("elo-dc")
def _elo_dixon_coles(ctx: ArmContext) -> np.ndarray:
    """Dixon-Coles parameterised by one Elo rating difference — the single-scalar comparison.

    The Elo replay is computed once over the whole prediction frame and cached in the arm state: a
    forward pass is causal by construction, so one global replay is both faster and safer than
    replaying per barrier. The replay reads only the prediction division, so this arm faces exactly
    the same promoted-team cold start the production model does — carrying ratings across the
    promotion boundary is the multi-tier arm's question, not this one's.
    """
    from plmodel.model.elo_dc import fit_elo_dixon_coles

    cfg, model = ctx.cfg, ctx.cfg.model
    replay = ctx.state.get("replay")
    if replay is None:
        from plmodel.ratings.elo import compute_elo

        replay = compute_elo(ctx.state["matches"], cfg.elo.to_scheme())
        ctx.state["replay"] = replay

    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        history = replay.history.iloc[: ctx.split.train_end]
        previous = fit_elo_dixon_coles(
            history,
            replay,
            half_life_days=cfg.elo.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            max_iter=model.max_iter,
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous)
    return previous.predict_proba(ctx.test)


def _channel_arm(ctx: "ArmContext", *, channel_name: str) -> np.ndarray:
    """Shared body for every second-observation-channel arm.

    One code path so shots on target and expected goals differ only in which columns they read —
    which is what makes a paired delta between them attributable to the signal rather than to the
    implementation.
    """
    from plmodel.model.channels import fit_channel_model, get_channel

    model = ctx.cfg.model
    channel = get_channel(channel_name)
    previous = ctx.state.get("fit")
    if previous is None or ctx.split.is_refit:
        previous = fit_channel_model(
            ctx.train,
            channel=channel,
            half_life_days=model.decay_half_life_days,
            ref_date=ctx.split.fit_barrier,
            max_goals=model.max_goals,
            param_bounds=model.param_bounds,
            min_effective_share=model.min_effective_share,
            max_iter=model.max_iter,
            warm_start=ctx.state.get("fit"),
        )
        ctx.state["fit"] = previous
        ctx.state.setdefault("fits", []).append(previous.channel_fit)
        ctx.state.setdefault("kappas", []).append((previous.kappa_home, previous.kappa_away))
    return previous.predict_proba(ctx.test)


@register("dixon-coles-sot")
def _dixon_coles_sot(ctx: ArmContext) -> np.ndarray:
    """Shots on target as the chance-creation channel: same machinery, no tau correction."""
    return _channel_arm(ctx, channel_name="sot")


@register("dixon-coles-xg")
def _dixon_coles_xg(ctx: ArmContext) -> np.ndarray:
    """Expected goals as the chance-creation channel.

    Note the asymmetry with the goals model: xG exists only from 2015/16, so this arm trains on a
    far shorter history than its baseline, and after 2023/24 its most recent xG is stale. Both are
    properties of the source, not of the method, and both are reported.
    """
    return _channel_arm(ctx, channel_name="xg")


@dataclass(frozen=True)
class ArmSpec:
    """One arm of the comparison: exactly one axis changed from the baseline."""

    name: str
    forecaster: str

    @classmethod
    def parse(cls, name: str) -> "ArmSpec":
        if name not in _REGISTRY:
            raise ValueError(f"unknown arm {name!r}; registered: {registered_arms()}")
        return cls(name=name, forecaster=name)


@dataclass
class ArmResult:
    name: str
    probs: np.ndarray = field(repr=False)
    pooled: dict[str, float] = field(default_factory=dict)
    calibration: dict[str, object] = field(default_factory=dict, repr=False)
    slices: pd.DataFrame | None = field(default=None, repr=False)
    fit_summary: dict[str, object] | None = None
    vs_baseline: dict[str, float] | None = None
    vs_baseline_dm: dict[str, float] | None = None
    vs_baseline_logloss: dict[str, float] | None = None
    # Gate 1's comparison with whole seasons resampled. Reported beside the gate, never gated on:
    # the acceptance rule is stated in config.yaml and only its owner changes it.
    vs_baseline_by_season: dict[str, object] | None = None
    vs_market: dict[str, float] | None = None
    # The same comparison against every diagnostic market (odds.diagnostic_benchmarks and the
    # informed gate benchmark), each on its own priced rows. Reported for every arm, and gate 2
    # for an arm that reads its own match's prices.
    vs_market_diagnostics: dict[str, dict[str, float]] = field(default_factory=dict)
    track: str = TRACK_INDEPENDENT
    reads_match_prices: bool = False


@dataclass
class CompareReport:
    acceptance_rule: str
    arms: list[ArmResult]
    matches: pd.DataFrame = field(repr=False)
    outcomes: np.ndarray = field(repr=False)
    splits: dict[str, object] = field(default_factory=dict)
    market: dict[str, object] | None = None
    fdr: dict[str, object] | None = None


def _pooled_block(probs: np.ndarray, outcomes: np.ndarray) -> dict[str, float]:
    pooled = metrics.summary(probs, outcomes)
    pooled["rps_uniform"] = metrics.mean_rps(metrics.uniform_baseline(len(outcomes)), outcomes)
    pooled["skill"] = metrics.skill(pooled["rps"], pooled["rps_uniform"])
    return pooled


def run_arm(
    spec: ArmSpec,
    matches: pd.DataFrame,
    splits: Sequence[Split],
    cfg: Config,
    *,
    cache_dir: "Path | None" = None,
    tiers: pd.DataFrame | None = None,
) -> tuple[np.ndarray, dict]:
    """Run one arm over the walk.

    Returns the probabilities aligned to the concatenated test rows, and the arm's end state (a
    fitted arm leaves its fits there for the report).

    With ``cache_dir`` set, a walk already run under the identical arm, splits, matches and
    configuration is read back instead of refitted — see :mod:`plmodel.eval.cache` for the
    fingerprint that makes "identical" checkable rather than assumed. This exists so the statistics
    can be re-run without the fits, which is what makes a sub-analysis thought of after the fact
    affordable. **Delete the cache when model or eval code changes**: the fingerprint covers
    configuration, not source.
    """
    if cache_dir is not None:
        from plmodel.eval import cache

        key = cache.fingerprint(
            spec.name, build_pool(matches, splits), splits, cfg,
            extra=_tier_identity(tiers), matches=matches,
        )
        hit = cache.load(cache_dir, spec.name, key)
        if hit is not None:
            probs, fit_summary = hit
            return probs, {"from_cache": True, "fit_summary": fit_summary}

    forecaster = _REGISTRY[spec.forecaster]
    # The full prediction frame, for arms that need a single pass over all of it (an Elo replay is
    # causal by construction, so computing it once is both faster and safer than per barrier).
    state: dict = {"matches": matches}
    blocks = []
    for split in splits:
        test = split.test(matches)
        # Extra divisions go through the splitter's own truncation, never around it.
        tier_rows = None if tiers is None else training_frame(tiers, split.barrier)
        probs = np.asarray(
            forecaster(ArmContext(split, test, split.train(matches), cfg, state, tier_rows)),
            dtype=float,
        )
        if probs.shape != (len(test), metrics.AWAY + 1):
            raise ValueError(
                f"arm {spec.name!r} returned {probs.shape} for {len(test)} test rows"
            )
        blocks.append(probs)
    stacked = np.vstack(blocks)
    if cache_dir is not None:
        from plmodel.eval import cache

        cache.save(cache_dir, spec.name, key, stacked, _fit_summary(state))
    return stacked, state


def _tier_identity(tiers: pd.DataFrame | None) -> str:
    """What the cache must know about the multi-division frame handed to an arm.

    Two runs of the same arm on the same splits can still differ if one was given a wider corpus,
    and a cache that could not tell them apart would serve one run's forecasts under the other's
    name. Divisions, row count and last date say which frame it was; the content digest says what
    was in it, so a re-ingest that corrects a row also retires the walks that read it.
    """
    if tiers is None:
        return "no-tiers"
    from plmodel.eval import cache

    divisions = ",".join(sorted(tiers["division"].unique()))
    # Contents, not just shape: a corrected Championship row must change the key as surely as a
    # corrected Premier League one.
    return f"{divisions}|{len(tiers)}|{tiers['date'].max()}|{cache.content_digest(tiers)}"


def build_pool(matches: pd.DataFrame, splits: Sequence[Split]) -> pd.DataFrame:
    """The concatenated test rows, in split order — the pool every arm is scored on."""
    frames = [split.test(matches).assign(_split=split.index, _barrier=split.barrier)
              for split in splits]
    return pd.concat(frames, ignore_index=True)


def assert_aligned(frames: Sequence[pd.DataFrame]) -> None:
    """Every arm must be scored on identical match rows, in identical order."""
    if not frames:
        return
    base = frames[0][list(ALIGN_COLUMNS)].reset_index(drop=True)
    for i, other in enumerate(frames[1:], start=1):
        if not base.equals(other[list(ALIGN_COLUMNS)].reset_index(drop=True)):
            raise ValueError(
                f"arm {i} match rows do not align with the baseline; refusing to reindex — "
                "a paired comparison on mismatched rows is meaningless"
            )


def assert_arms_differ(results: Sequence[ArmResult]) -> None:
    """Every non-baseline arm must actually change the forecast.

    The WC2026 false-null trap: an arm that silently reproduces the baseline returns "no effect",
    which is indistinguishable from a correct experiment returning "no effect". Without this check
    a broken harness looks exactly like an honest null.
    """
    if not results:
        return
    baseline = results[0]
    identical = [
        arm.name for arm in results[1:] if np.array_equal(arm.probs, baseline.probs)
    ]
    if identical:
        raise ValueError(
            f"arm(s) {identical} produced probabilities identical to the baseline "
            f"{baseline.name!r} — the arm is not doing anything, so its null is uninformative"
        )


def run_compare(
    matches: pd.DataFrame,
    splits: Sequence[Split],
    cfg: Config,
    arm_names: Sequence[str],
    *,
    history: pd.DataFrame | None = None,
    n_bins: int,
    big_six: tuple[str, ...],
    cache_dir: "Path | None" = None,
    tiers: pd.DataFrame | None = None,
    family_size: int | None = None,
) -> CompareReport:
    """Run every arm over the walk and pair-compare them. The first arm is the baseline.

    ``cache_dir`` reuses forecasts from an identical earlier walk; every guard below still runs on
    them, so a cached comparison is checked exactly as hard as a fresh one.
    """
    if len(arm_names) < 1:
        raise ValueError("need at least one arm")
    specs = [ArmSpec.parse(name) for name in arm_names]
    if len({s.name for s in specs}) != len(specs):
        raise ValueError(f"duplicate arms requested: {list(arm_names)}")

    validate_splits(matches, splits)
    rows = build_pool(matches, splits)
    assert_aligned([rows] * len(specs))  # identical by construction; asserted anyway

    from plmodel.model.baselines import market, outcomes_of

    outcomes = outcomes_of(rows)

    market_probs = market(
        rows, family=cfg.odds.gate_benchmark, method=cfg.odds.devig_primary,
        sum_tolerance=cfg.odds.sum_tolerance,
    )
    covered = ~np.isnan(market_probs).any(axis=1)

    rows = add_slice_columns(
        rows,
        history=history if history is not None else matches,
        division=cfg.backtest.prediction_division,
        big_six=big_six,
        market_probs=market_probs,
    )

    results: list[ArmResult] = []
    for spec in specs:
        probs, state = run_arm(
            spec, matches, splits, cfg, cache_dir=cache_dir, tiers=tiers
        )
        if np.isnan(probs).any():
            raise ValueError(
                f"arm {spec.name!r} produced NaN probabilities; an arm must cover the whole pool. "
                "A partially-covered forecaster is a benchmark, not an arm."
            )
        results.append(
            ArmResult(
                name=spec.name,
                probs=probs,
                pooled=_pooled_block(probs, outcomes),
                calibration=calibration_report(probs, outcomes, n_bins=n_bins),
                slices=all_slices(rows, probs, outcomes, n_bins=n_bins),
                fit_summary=_fit_summary(state),
                track=arm_track(spec.name).track,
                reads_match_prices=arm_track(spec.name).reads_match_prices,
            )
        )
    assert_arms_differ(results)

    baseline = results[0]
    for arm in results[1:]:
        arm.vs_baseline = metrics.paired_delta(
            arm.probs, baseline.probs, outcomes,
            n_boot=cfg.backtest.n_boot, seed=cfg.seed,
        )
        arm.vs_baseline_dm = metrics.diebold_mariano(
            metrics.rps(arm.probs, outcomes), metrics.rps(baseline.probs, outcomes)
        )
        # The same pairing applied to log loss. An arm that moves one rule and not the other is
        # saying something about where in the distribution it changed the forecast, and the
        # acceptance rule scores RPS only — so this is reported, never gated on.
        arm.vs_baseline_logloss = metrics.paired_delta_losses(
            metrics.log_loss(arm.probs, outcomes), metrics.log_loss(baseline.probs, outcomes),
            n_boot=cfg.backtest.n_boot, seed=cfg.seed,
        )
        if "season" in rows.columns:
            arm.vs_baseline_by_season = season_clustered_delta(
                metrics.rps(arm.probs, outcomes), metrics.rps(baseline.probs, outcomes),
                rows["season"].to_numpy(), n_boot=cfg.backtest.n_boot, seed=cfg.seed,
            )

    market_block = _market_block(results, market_probs, covered, outcomes, cfg)
    if market_block is not None:
        market_block["informed_benchmark"] = cfg.odds.informed_gate_benchmark
        market_block["diagnostics"] = _diagnostic_markets(results, rows, outcomes, cfg)
    fdr = _fdr_block(results, cfg, family_size=family_size)

    return CompareReport(
        acceptance_rule=cfg.acceptance_rule,
        arms=results,
        matches=rows,
        outcomes=outcomes,
        splits={
            "n_splits": len(splits),
            "n_refits": sum(1 for s in splits if s.is_refit),
            "first_barrier": str(splits[0].barrier.date()),
            "last_barrier": str(splits[-1].barrier.date()),
            "refit_every": cfg.backtest.refit_every,
        },
        market=market_block,
        fdr=fdr,
    )


def season_clustered_delta(
    loss_a: np.ndarray, loss_b: np.ndarray, seasons: np.ndarray, *, n_boot: int, seed: int
) -> dict[str, object]:
    """Gate 1's paired comparison with whole seasons resampled, plus a t interval on season means.

    Gate 1 resamples matches, which assumes they are independent. A model change that pays off when
    a club's level shifts between seasons gains in team-season blocks, and a decade holds few of
    them: for `dc+sot-form` the season bootstrap's standard error is twice the by-match one
    (NOTES.md, 2026-11-18). With ten clusters the percentile bootstrap is itself a little narrow,
    so the t interval on the season means (unweighted, n_seasons - 1 df) is the conservative one.
    """
    from scipy import stats

    block: dict[str, object] = dict(
        metrics.paired_delta_clustered(loss_a, loss_b, seasons, n_boot=n_boot, seed=seed)
    )
    diffs = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    keys, codes = np.unique(np.asarray(seasons), return_inverse=True)
    means = np.bincount(codes, weights=diffs) / np.bincount(codes)
    block["season_means"] = {str(k): float(v) for k, v in zip(keys, means)}
    block["seasons_favouring_a"] = int((means < 0).sum())
    if len(means) >= 2:
        quantile = float(stats.t.ppf(0.975, len(means) - 1))  # MATH: two-sided 95%, as every CI here
        half = quantile * float(means.std(ddof=1)) / float(np.sqrt(len(means)))
        block["t_ci_low"], block["t_ci_high"] = float(means.mean() - half), float(means.mean() + half)
    else:
        block["t_ci_low"] = block["t_ci_high"] = float("nan")
    return block


def _fit_summary(state: dict) -> dict[str, object] | None:
    """Aggregate what a fitted arm's walk produced. None for model-free arms.

    A walk read from cache carries its summary rather than its fits — the fits are the expensive
    thing the cache exists to avoid keeping — so that is returned unchanged.

    The rho block is the one that matters beyond diagnostics: its sign over the walk decides
    whether a negative-dependence copula arm is worth building at all.
    """
    if state.get("from_cache"):
        return state.get("fit_summary")
    odds_fits = state.get("odds_fits")
    if odds_fits:
        # The market-informed ratings carry no rho or optimiser; what they carry is how many
        # priced matches each fit rested on and how far the strengths spread.
        return {
            "kind": "odds-ratings",
            "n_fits": len(odds_fits),
            "priced_matches_per_fit": {
                "mean": float(np.mean([f.n_obs for f in odds_fits])),
                "min": int(min(f.n_obs for f in odds_fits)),
            },
            "home_advantage": {
                "mean": float(np.mean([f.home_advantage for f in odds_fits])),
                "first": odds_fits[0].home_advantage,
                "last": odds_fits[-1].home_advantage,
            },
            "max_abs_strength": float(max(
                max(np.abs(f.attack).max(), np.abs(f.defence).max()) for f in odds_fits
            )),
        }
    fits = state.get("fits")
    if not fits:
        # A pooled arm keeps its own state shape; its weight trajectory is the whole diagnostic,
        # because a pool whose weight sat at zero is indistinguishable from the baseline and its
        # null says nothing about the channel.
        weights = state.get("weights")
        if weights:
            w = np.asarray(weights, dtype=float)
            return {
                "kind": "pool",
                "n_barriers": int(w.size),
                "weight_on_channel": {
                    "mean": float(w.mean()), "min": float(w.min()), "max": float(w.max()),
                    "final": float(w[-1]),
                    "share_zero": float((w == 0.0).mean()),
                    f"share_above_{_MATERIAL_POOL_WEIGHT}": float(
                        (w > _MATERIAL_POOL_WEIGHT).mean()
                    ),
                },
                "barriers_without_channel": int(state.get("n_barriers_without_channel", 0)),
            }
        return None
    rho = np.array([f.rho for f in fits])

    # Arms return different fit types — the production model, the Elo-scalar comparison, the
    # shots variant — so read only what every fit is guaranteed to carry and probe for the rest.
    # The Elo fit names its home advantage `h`, in the same log-goal units.
    def home_adv(fit) -> float:
        return float(getattr(fit, "home_advantage", None) or getattr(fit, "h", 0.0))

    return {
        "n_fits": len(fits),
        "n_converged": int(sum(f.converged for f in fits)),
        "half_life_days": fits[-1].half_life_days,
        "mean_iterations": float(np.mean([f.n_iterations for f in fits])),
        "home_advantage": {
            "mean": float(np.mean([home_adv(f) for f in fits])),
            "first": home_adv(fits[0]),
            "last": home_adv(fits[-1]),
        },
        "rho": {
            "mean": float(rho.mean()),
            "min": float(rho.min()),
            "max": float(rho.max()),
            "share_negative": float((rho < 0).mean()),
        },
        "n_params": int(getattr(fits[-1], "n_params", 0)) or _parameter_count(fits[-1]),
        "cold_start": {
            "mean_per_fit": float(np.mean([len(getattr(f, "cold_start_teams", ())) for f in fits])),
            "max_per_fit": int(max(len(getattr(f, "cold_start_teams", ())) for f in fits)),
        },
        # Non-zero means rho had to be pulled into its valid range for an extreme matchup, which
        # in practice signals a degenerate half-life rather than an unusual fixture.
        "rho_clamped": int(
            sum(getattr(f, "diagnostics", {}).get("rho_clamped", 0) for f in fits)
        ),
        **_dynamics_block(fits),
        **_family_block(fits),
        **_context_block(fits),
        **_decay_block(fits),
        **_blend_block(state),
        **_e1_map_block(state),
    }


def _e1_map_block(state: dict) -> dict[str, object]:
    """The E1->E0 shots map over the walk. Empty for every arm that does not read E1.

    The share of refits with no map is the number that separates "Championship form was tried and
    did nothing" from "it was never switched on": below the promotion minimum the arm IS the
    recency-bounded arm, and a null from those barriers says nothing about the Championship.
    """
    maps = state.get("e1_maps")
    if not maps:
        return {}
    live = [m for m in maps if m is not None]
    out: dict[str, object] = {"n_refits": len(maps), "n_without_map": len(maps) - len(live)}
    if live:
        a = np.array([m[0] for m in live])
        b = np.array([m[1] for m in live])
        out.update({
            "level_a": {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
                        "final": float(a[-1])},
            "slope_b": {"mean": float(b.mean()), "min": float(b.min()), "max": float(b.max()),
                        "final": float(b[-1])},
        })
    return {"e1_map": out}


def _dynamics_block(fits: Sequence[object]) -> dict[str, object]:
    """State dispersion over the walk — the dynamics arm's analogue of a pool weight.

    Empty for every arm that carries no states. For the one that does, this is what separates "the
    dynamics were tried and did nothing" from "the dynamics were never switched on" — the same
    distinction ``assert_arms_differ`` exists to protect, and the one a null is worthless without.
    """
    states = [getattr(f, "states", None) for f in fits]
    if not any(s is not None for s in states):
        return {}
    dispersion = np.array([s.dispersion for s in states if s is not None])
    return {
        "dynamics": {
            "spec": fits[-1].spec.as_dict(),
            "state_dispersion": {
                "mean": float(dispersion.mean()),
                "min": float(dispersion.min()),
                "max": float(dispersion.max()),
                "final": float(dispersion[-1]),
            },
            "n_state_clipped": int(sum(s.n_state_clipped for s in states if s is not None)),
            "n_tau_invalid": int(sum(s.n_tau_invalid for s in states if s is not None)),
        }
    }


def _decay_block(fits: Sequence[object]) -> dict[str, object]:
    """The per-parameter half-lives, and whether the block cycle actually finished.

    Empty for every arm on the single-memory fit, so a baseline report is unchanged by this seam
    existing. For the arms that carry it, the cycle counts are the part worth reading: a fit that
    stopped because it ran out of cycles is a different object from one that stopped because it
    converged, and reporting only the half-lives would hide the difference.
    """
    specs = [getattr(f, "decay", None) for f in fits]
    if not any(spec is not None for spec in specs):
        return {}
    spec = next(spec for spec in specs if spec is not None)
    cycles = np.array([
        getattr(f, "decay_diagnostics", {}).get("cycles", 0.0) for f in fits
    ], dtype=float)
    capped = sum(
        int(getattr(f, "decay_diagnostics", {}).get("hit_cycle_cap", 0.0)) for f in fits
    )
    movement = np.array([
        getattr(f, "decay_diagnostics", {}).get("final_movement", 0.0) for f in fits
    ], dtype=float)
    return {
        "decay": {
            **spec.as_dict(),
            "cycles": {
                "mean": float(cycles.mean()), "min": float(cycles.min()),
                "max": float(cycles.max()),
            },
            "worst_final_movement": float(movement.max()),
            # Non-zero means at least one fit stopped early. A handful is a slow barrier; a large
            # share means the tolerance or the cap is wrong and the arm is being scored on fits
            # that never settled.
            "n_hit_cycle_cap": int(capped),
        }
    }


def _blend_block(state: dict) -> dict[str, object]:
    """The pool weight over the walk -- the headline parameter of a blend arm.

    Empty for arms that carry no pool. For the ones that do, this separates "the blend was tried
    and the weight settled near zero" from "the blend was never given any weight to begin with",
    which are different findings and only one of them says anything about the second parent.
    """
    weights = state.get("weights")
    if not weights:
        return {}
    w = np.asarray(weights, dtype=float)
    return {
        "blend": {
            "weight_on_gbm": {
                "mean": float(w.mean()), "min": float(w.min()), "max": float(w.max()),
                "final": float(w[-1]),
                "share_zero": float((w == 0.0).mean()),
                f"share_above_{_MATERIAL_POOL_WEIGHT}": float((w > _MATERIAL_POOL_WEIGHT).mean()),
            },
            "n_barriers": int(w.size),
        }
    }


def _family_block(fits: Sequence[object]) -> dict[str, object]:
    """The alternative scoreline family's own two parameters over the walk.

    Empty for every arm on the production family, so a baseline report is unchanged by this seam
    existing. For the arms that carry one, the trajectories ARE the result: a shape that never left
    1 and a dependence parameter that never left 0 would mean the family was switched on and found
    nothing to do, which is a different finding from the family not working.

    ``series_condition`` is the cancellation loss of the Weibull count's alternating sum, worst over
    the walk. It is reported rather than merely asserted because it is the one number that says
    whether these fits are numerics or noise.
    """
    families = [getattr(f, "family", None) for f in fits]
    if not any(f is not None for f in families):
        return {}
    shape = np.array([f.shape for f in fits])
    kappa = np.array([f.kappa for f in fits])
    conditions = [getattr(f, "diagnostics", {}).get("series_condition", 0.0) for f in fits]
    deficits = [getattr(f, "diagnostics", {}).get("tail_deficit", 0.0) for f in fits]
    return {
        "scoreline_family": {
            "family": next(f.label() for f in families if f is not None),
            "weibull_shape": {
                "mean": float(shape.mean()), "min": float(shape.min()),
                "max": float(shape.max()), "final": float(shape[-1]),
                "share_above_one": float((shape > UNIT_SHAPE).mean()),
            },
            "frank_kappa": {
                "mean": float(kappa.mean()), "min": float(kappa.min()),
                "max": float(kappa.max()), "final": float(kappa[-1]),
                "share_negative": float((kappa < INDEPENDENT_KAPPA).mean()),
            },
            "worst_series_condition": float(max(conditions)),
            "worst_tail_deficit": float(max(deficits)),
        }
    }


def _context_block(fits: Sequence[object]) -> dict[str, object]:
    """What the match-context covariates were fitted to, over the walk. Empty when the seam is off.

    Every coefficient is reported with its whole trajectory rather than only its last value,
    because a context term that changes sign along the walk is measuring something other than the
    thing it is named after — and a term pinned at a bound is reporting that its box, not the
    data, chose it.

    ``undefined`` is the count of matches where a term had no value and was switched off rather
    than filled in. It belongs in the report for the same reason cold starts do: a covariate that
    was silently absent for a tenth of the sample is a different covariate.
    """
    named = [f for f in fits if getattr(f, "cov_names", ())]
    if not named:
        return {}
    last = named[-1]
    terms: dict[str, object] = {}
    for k, name in enumerate(last.cov_names):
        series = np.array([f.cov_params[k] for f in named])
        terms[name] = {
            "mean": float(series.mean()),
            "min": float(series.min()),
            "max": float(series.max()),
            "final": float(series[-1]),
            "share_negative": float((series < 0.0).mean()),
        }
    undefined: dict[str, int] = {}
    for fit in named:
        for term, count in getattr(fit, "cov_undefined", {}).items():
            undefined[term] = max(undefined.get(term, 0), int(count))
    return {
        "covariates": {
            "spec": last.cov_spec.label(),
            "n_fits": len(named),
            "terms": terms,
            "max_matches_with_term_undefined": undefined,
        }
    }


def _parameter_count(fit) -> int:
    """How many free parameters a fit carries — the axis Arm 1 is actually about.

    The per-team model grows with the league; the Elo-scalar model does not. Reporting it makes the
    parsimony side of the comparison visible next to the accuracy side.
    """
    teams = getattr(fit, "teams", None)
    if teams is None:
        return int(fit.as_dict().get("n_params", 0))
    # intercept, home advantage, rho, plus (n_teams - 1) free attack and defence parameters.
    count = 3 + 2 * (len(teams) - 1)
    # An alternative scoreline family swaps rho for its own scalars rather than adding to it: a
    # copula arm has no rho at all, so counting both would overstate what it spends.
    family = getattr(fit, "family", None)
    if family is not None:
        count += int(family.fits_shape) + int(family.fits_kappa) - int(not family.fits_rho)
    # Context covariates are pure additions: they buy an extra term without giving anything up.
    count += len(getattr(fit, "cov_names", ()))
    return count


def _market_block(
    results: Sequence[ArmResult],
    market_probs: np.ndarray,
    covered: np.ndarray,
    outcomes: np.ndarray,
    cfg: Config,
) -> dict[str, object] | None:
    """Gate 2: every arm against the de-vigged market on the odds-covered subset."""
    block: dict[str, object] = {
        "benchmark": cfg.odds.gate_benchmark,
        "devig": cfg.odds.devig_primary,
        "n_covered": int(covered.sum()),
        "n_total": int(len(outcomes)),
    }
    if not covered.any():
        return block
    covered_market = market_probs[covered]
    covered_outcomes = outcomes[covered]
    block["rps_market"] = metrics.mean_rps(covered_market, covered_outcomes)
    block["log_loss_market"] = metrics.mean_log_loss(covered_market, covered_outcomes)
    for arm in results:
        arm.vs_market = metrics.paired_delta(
            arm.probs[covered], covered_market, covered_outcomes,
            n_boot=cfg.backtest.n_boot, seed=cfg.seed,
        )
    return block


def _diagnostic_markets(
    results: Sequence[ArmResult], rows: pd.DataFrame, outcomes: np.ndarray, cfg: Config
) -> dict[str, dict[str, object]]:
    """Every arm against each diagnostic market, each on its own priced rows.

    The closing line stays reported after the gate moved to the Friday line, so the earlier
    headline (+0.0050 to the close) remains comparable with every later one. The informed gate
    benchmark is always included, because a market-informed arm that reads its own match's prices
    is gated on it. A family whose columns the frame does not carry is reported as absent.
    """
    from plmodel.data.odds import OddsError, get_family
    from plmodel.model.baselines import market

    names = list(dict.fromkeys(
        [*cfg.odds.diagnostic_benchmarks, cfg.odds.informed_gate_benchmark]
    ))
    out: dict[str, dict[str, object]] = {}
    for name in names:
        if name == cfg.odds.gate_benchmark:
            continue
        try:
            probs = market(rows, family=name, method=cfg.odds.devig_primary,
                           sum_tolerance=cfg.odds.sum_tolerance)
        except OddsError:
            out[name] = {"n_covered": 0, "absent": True}
            continue
        covered = ~np.isnan(probs).any(axis=1)
        block: dict[str, object] = {
            "settlement": get_family(name).settlement,
            "n_covered": int(covered.sum()),
        }
        if covered.any():
            block["rps_market"] = metrics.mean_rps(probs[covered], outcomes[covered])
            for arm in results:
                arm.vs_market_diagnostics[name] = metrics.paired_delta(
                    arm.probs[covered], probs[covered], outcomes[covered],
                    n_boot=cfg.backtest.n_boot, seed=cfg.seed,
                )
        out[name] = block
    return out


def _fdr_block(
    results: Sequence[ArmResult], cfg: Config, *, family_size: int | None = None
) -> dict[str, object] | None:
    """Benjamini-Hochberg across the family of arms tested in this run.

    Uses the DM p-value, which is a genuine two-sided p-value; the bootstrap's ``p_a_better`` is a
    one-sided posterior-style quantity and is not an input to FDR control.
    """
    p_values = {
        arm.name: arm.vs_baseline_dm["p_value"]
        for arm in results[1:]
        if arm.vs_baseline_dm is not None
    }
    if not p_values:
        return None
    return metrics.benjamini_hochberg(
        p_values, alpha=cfg.backtest.fdr_alpha, family_size=family_size
    )


def gate_verdicts(
    report: CompareReport, *, sensitivity: dict[str, dict[str, float]] | None = None
) -> dict[str, dict[str, object]]:
    """Apply the acceptance rule's four gates to each non-baseline arm.

    Gate 1 — the paired delta is favourable: 95% CI excluding 0, or P(better) >= 0.95.
    Gate 2 — the delta against the market does not degrade. Where the market covers no match this
             is NOT EVALUABLE: not a failure, but not a pass either, so it blocks acceptance exactly
             as a missing gate 4 does (amended 2026-12-14; until then None let an arm through). The
             gate benchmark, bet365's Friday line, prices both evaluation spans; the closing average
             that gates an arm reading the match's own prices begins in 2019/20, so such an arm is
             not evaluable on the sensitivity span.
    Gate 3 — Benjamini-Hochberg across this run's family of arms rejects the null for this arm.
             Reported since the first arm; binding since 2026-08-21, because `dc-copula` passed a
             rule that printed "BH rejects 0 of 3" beside its own acceptance.
             **The null is equal accuracy and the DM p-value is TWO-SIDED**, so a rejection means
             the forecasts differ, not that the arm is better — an arm that is decisively WORSE
             rejects it too, and then prints `gate3 pass`. The reason line says which direction
             the rejection ran, because the label alone reads as an endorsement and the retuned
             `gbm` produced exactly that on the sensitivity span (2026-09-21).
    Gate 4 — the sensitivity span does not contradict: P(better) there >= 0.5. Deliberately weak.
             It cannot be computed from a single run, so ``sensitivity`` must be supplied, and
             **a run without it accepts nothing** — which is the point, since the alternative is
             remembering to look.

    The verdict is reported, never acted on automatically.
    """
    baseline = report.arms[0]
    rejected = ((report.fdr or {}).get("rejected") or {}) if report.fdr else {}
    verdicts: dict[str, dict[str, object]] = {}
    for arm in report.arms[1:]:
        delta = arm.vs_baseline or {}
        ci_excludes_zero = bool(delta.get("ci_high", 0.0) < 0.0)
        p_better = float(delta.get("p_a_better", 0.0))
        gate1 = ci_excludes_zero or p_better >= _P_BETTER_BAR

        # Gate 2 on the Friday market, or -- for an arm that reads its own match's prices -- on
        # the closing market, which that input does not contain.
        gate2 = None
        if arm.reads_match_prices:
            gate2_benchmark = (report.market or {}).get("informed_benchmark")
            arm_gap = arm.vs_market_diagnostics.get(gate2_benchmark)
            base_gap = baseline.vs_market_diagnostics.get(gate2_benchmark)
        else:
            gate2_benchmark = (report.market or {}).get("benchmark")
            arm_gap, base_gap = arm.vs_market, baseline.vs_market
        if arm_gap is not None and base_gap is not None:
            gate2 = bool(arm_gap["delta_rps"] <= base_gap["delta_rps"])

        gate3 = bool(rejected.get(arm.name, False)) if report.fdr else None
        # Which way a gate-3 rejection ran. Read off the DM's own loss differential rather than
        # the bootstrap's, so the direction describes the same statistic whose p-value BH corrected
        # — negative favours the arm, matching every other sign convention in this project.
        dm_favours_arm = float((arm.vs_baseline_dm or {}).get("mean_diff", 0.0)) < 0.0

        other = (sensitivity or {}).get(arm.name)
        gate4 = None if other is None else bool(
            float(other.get("p_a_better", 0.0)) >= _SENSITIVITY_LEAN_BAR
        )

        verdicts[arm.name] = {
            "gate1_vs_baseline": gate1,
            "gate1_reason": (
                "95% CI excludes 0" if ci_excludes_zero
                else f"P(better) = {p_better:.3f}"
            ),
            # Beside gate 1, not part of it: the same comparison with whole seasons resampled.
            "gate1_by_season": _by_season_line(arm.vs_baseline_by_season),
            "gate2_vs_market": gate2,
            "gate2_reason": (
                f"not evaluable: {gate2_benchmark} priced no match in this pool, so nothing can "
                "be accepted on this run" if gate2 is None else
                f"arm gap {arm_gap['delta_rps']:+.5f} vs baseline gap "
                f"{base_gap['delta_rps']:+.5f} to {gate2_benchmark}"
            ),
            "track": arm.track,
            "gate3_family_wise": gate3,
            "gate3_reason": (
                None if gate3 is None else
                f"BH-adjusted p = {(report.fdr or {}).get('p_adjusted', {}).get(arm.name, float('nan')):.4f} "
                f"at alpha {(report.fdr or {}).get('alpha', float('nan')):.4f} "
                f"across a declared family of "
                f"{(report.fdr or {}).get('family_size', (report.fdr or {}).get('n_tests', 0))}"
                + (
                    f" ({(report.fdr or {}).get('n_tests', 0)} scored here)"
                    if (report.fdr or {}).get("family_size", 0)
                    > (report.fdr or {}).get("n_tests", 0) else ""
                )
                # Only a rejection needs the direction spelled out: a non-rejection cannot be
                # misread as an endorsement, so it is left to say the one thing it means.
                + (
                    "" if not gate3 else
                    "; the two-sided test rejects and the loss differential favours the arm"
                    if dm_favours_arm else
                    # ASCII on purpose: this string is printed to the console by _print_compare,
                    # and a non-ASCII character here would raise UnicodeEncodeError on a cp1252
                    # terminal at the very end of a twenty-minute walk.
                    "; NOTE the two-sided test rejects AGAINST this arm -- the loss differential "
                    "favours the BASELINE, so this is evidence the arm is worse, not better"
                )
            ),
            "gate4_sensitivity": gate4,
            "gate4_reason": (
                "not evaluated: no sensitivity-span result supplied" if gate4 is None
                else f"sensitivity P(better) = {float(other.get('p_a_better', 0.0)):.3f}"
            ),
            "accepted": bool(gate1 and gate2 is True and bool(gate3) and bool(gate4)),
        }
    return verdicts


def _by_season_line(block: dict[str, object] | None) -> str | None:
    """One line for the console and the verdict: gate 1's comparison with seasons resampled."""
    if not block:
        return None
    n_groups = int(block["n_groups"])
    return (
        f"by season (reported, not gated): 95% CI [{block['ci_low']:+.5f}, {block['ci_high']:+.5f}]"
        f", t on season means [{block['t_ci_low']:+.5f}, {block['t_ci_high']:+.5f}]"
        f", {block['seasons_favouring_a']}/{n_groups} seasons favour the arm"
    )


# The sensitivity span is asked only to lean the same way, not to reach significance: the two
# evaluation decades are different eras and a real effect can be genuinely smaller on one.
_SENSITIVITY_LEAN_BAR = 0.5

# The acceptance rule's one-sided bar: P(better) >= 0.95. Stated in config.yaml's rule text; kept
# here as a named constant so the code and the rule cannot drift apart silently.
_P_BETTER_BAR = 0.95


def report_json(
    report: CompareReport, *, sensitivity: dict[str, dict[str, float]] | None = None
) -> dict[str, object]:
    """The JSON report. The acceptance rule is embedded verbatim, as the brief requires."""
    return {
        "acceptance_rule": report.acceptance_rule,
        "splits": report.splits,
        "market": report.market,
        "fdr": report.fdr,
        "verdicts": gate_verdicts(report, sensitivity=sensitivity),
        "arms": {
            arm.name: {
                "pooled": arm.pooled,
                "vs_baseline": arm.vs_baseline,
                "vs_baseline_dm": arm.vs_baseline_dm,
                "vs_baseline_logloss": arm.vs_baseline_logloss,
                "vs_baseline_by_season": arm.vs_baseline_by_season,
                "vs_market": arm.vs_market,
                "vs_market_diagnostics": arm.vs_market_diagnostics,
                "track": arm.track,
                "reads_match_prices": arm.reads_match_prices,
                "calibration": {
                    outcome: block["decomposition"]
                    for outcome, block in arm.calibration.items()
                },
                "fit": arm.fit_summary,
                "slices": (
                    arm.slices.to_dict("records") if arm.slices is not None else None
                ),
            }
            for arm in report.arms
        },
    }
