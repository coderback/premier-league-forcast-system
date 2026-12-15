"""Load and validate the central config.yaml into a typed structure.

No magic numbers live in code: every hyperparameter is read from here. See NOTES.md for the
justification of each value, and tests/test_no_magic_numbers.py for the check that enforces it.

A section still empty in config.yaml loads as an empty mapping rather than a default-filled
object, so "not yet tuned" can never be mistaken for "tuned"; a section that has landed is typed,
and a missing setting inside one is a load error rather than a silent default.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from plmodel.model.counts import CountSpec
from plmodel.model.decay import DecaySpec
from plmodel.model.promotion import PromotionSpec
from plmodel.model.shrinkage import ShrinkageSpec
from plmodel.model.covariates import CovariateSpec

# Repo root = three levels up from this file (src/plmodel/config.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


class ConfigError(ValueError):
    """Raised when config.yaml is missing a required key or carries an impossible value."""


@dataclass(frozen=True)
class DataConfig:
    """football-data.co.uk ingest settings."""

    base_url: str
    divisions: tuple[str, ...]
    first_season: str
    min_expected_rows: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class OddsConfig:
    """Which market benchmark the acceptance rule's second gate is scored against, and how the
    bookmaker's margin is removed. The column names live in data/odds.py; only decisions here."""

    devig_primary: str
    devig_sensitivity: str
    gate_benchmark: str
    diagnostic_benchmarks: tuple[str, ...]
    sum_tolerance: float
    # Gate 2's benchmark for a market-informed arm that reads the forecast match's own prices.
    informed_gate_benchmark: str = "avg_closing"


@dataclass(frozen=True)
class SeasonSpan:
    """An inclusive span of seasons, labelled as the corpus labels them ("2016-17")."""

    first_season: str
    last_season: str


@dataclass(frozen=True)
class BacktestConfig:
    """The walk-forward protocol and the statistics applied to its output."""

    prediction_division: str
    test_span: SeasonSpan
    sensitivity_span: SeasonSpan
    tuning_span: SeasonSpan
    half_life_grid_days: tuple[float, ...]
    refit_every: int
    min_train_matches: int
    n_boot: int
    fdr_alpha: float
    # Minimum variation ratio before a decay half-life may be tuned for a parameter. See
    # eval/tuning.py:parameter_is_tunable and the config comment beside the value.
    tuning_stationarity_ratio: float = 0.5
    # Minimum training history for a TUNING barrier, loosened from the evaluation spans' own
    # threshold so the search is not run on a third of the window it names.
    tuning_min_train_matches: int = 1304


@dataclass(frozen=True)
class ModelConfig:
    """The production Dixon-Coles specification and its extension seams."""

    max_goals: int
    decay_half_life_days: float
    min_effective_share: float
    max_iter: int
    param_bounds: dict[str, tuple[float, float]]
    seams: dict[str, Any]
    gbm: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)

    def seams_are_inert(self) -> bool:
        """True when every seam is off — the configuration the byte-identity tests pin."""
        s = self.seams
        return (
            not s.get("covariates")
            and not (s.get("dynamics") or {}).get("enabled", False)
            and list((s.get("observation") or {}).get("channels", ["goals"])) == ["goals"]
            and not (s.get("ensemble") or {}).get("enabled", False)
            and (s.get("home_advantage") or {}).get("mode", "global") == "global"
            and list(s.get("tiers", ["E0"])) == ["E0"]
            and self._scoreline_spec().is_inert
            and not (s.get("decay") or {}).get("enabled", False)
            and not (s.get("promotion") or {}).get("enabled", False)
            and not (s.get("shrinkage") or {}).get("enabled", False)
        )

    def decay_spec(self, *, enabled: bool | None = None) -> DecaySpec | None:
        """The configured per-parameter decay, or None when the seam is off.

        None rather than an inert spec, for the same reason the scoreline family returns None:
        switching the seam off should take the block-cycling code out of the call graph entirely
        rather than route the production fit through it and trust the answer to come back the same.

        ``enabled`` lets a comparison arm ask for the seam without rewriting the config, exactly as
        ``covariate_spec``'s ``terms`` does. The tuned half-lives still come from here, so the arm
        and production can never disagree about what the values are -- only about whether they are
        switched on. The same split the dynamics seam uses: `enabled` says whether, the values
        beside it say what.
        """
        seam = self.seams.get("decay") or {}
        live = seam.get("enabled", False) if enabled is None else enabled
        if not live:
            return None
        spec = DecaySpec.from_seam(seam, fallback_half_life=self.decay_half_life_days)
        return None if spec.is_inert else spec

    def promotion_spec(self, *, enabled: bool | None = None) -> PromotionSpec | None:
        """The configured promotion prior, or None when the seam is off.

        None rather than a zero-shrinkage spec, and here that is load-bearing rather than stylistic:
        the seam has two independent sites, and at ``shrinkage = 0`` the penalty vanishes while a
        cold-start club is still scored at the prior instead of at league average. So "off" cannot
        be expressed as a value, only as absence, and this is the one place that decides it.

        ``enabled`` lets a comparison arm ask for the seam without rewriting the config, exactly as
        ``decay_spec`` does -- the tuned shrinkage still comes from here, so the arm and production
        can never disagree about what the value is, only about whether it is switched on.
        """
        seam = self.seams.get("promotion") or {}
        live = seam.get("enabled", False) if enabled is None else enabled
        if not live:
            return None
        return PromotionSpec(
            shrinkage=float(seam["shrinkage"]),
            min_prior_clubs=int(seam["min_prior_clubs"]),
        )

    def shrinkage_spec(self, *, enabled: bool | None = None) -> ShrinkageSpec | None:
        """The configured general shrinkage, or None when the seam is off.

        Unlike the promotion seam, a zero-strength spec here IS the baseline -- one site, nothing
        else to switch -- so returning None and returning ``ShrinkageSpec(0.0)`` describe the same
        model. None is still what an off seam returns, so the penalty stays out of the call graph
        rather than being built and then multiplied by zero.
        """
        seam = self.seams.get("shrinkage") or {}
        live = seam.get("enabled", False) if enabled is None else enabled
        if not live:
            return None
        spec = ShrinkageSpec(strength=float(seam["strength"]))
        return None if spec.is_inert else spec

    def covariate_spec(
        self, *, terms: tuple[str, ...] | None = None, mode: str | None = None
    ) -> CovariateSpec | None:
        """The configured context covariates, or None when the seam is off.

        None rather than an empty spec, for the same reason the scoreline family returns None:
        switching the seam off should remove the covariate code from the call graph rather than
        route the production path through it and rely on the answer coming back the same.

        ``terms`` and ``mode`` let a comparison arm ask for a specific combination without
        rewriting the config — the settings that say what each term *means* still come from here,
        so two arms can differ in which terms they carry and in nothing else.
        """
        settings = self.context or {}
        chosen = tuple(terms if terms is not None else (self.seams.get("covariates") or ()))
        if not chosen:
            return None
        window = settings.get("euro_window") or ["", ""]
        return CovariateSpec(
            terms=chosen,
            mode=str(mode if mode is not None else settings.get("mode", "diff")),
            rest_clip_days=int(settings["rest_clip_days"]),
            rest_reference_days=int(settings["rest_reference_days"]),
            congestion_window_days=int(settings["congestion_window_days"]),
            euro_top_k=int(settings["euro_top_k"]),
            euro_window=(str(window[0]), str(window[1])),
            sot_form_window=int(settings["sot_form_window"]),
            sot_form_recency_days=int(settings["sot_form_recency_days"]),
            sot_form_e1_min_promotions=int(settings["sot_form_e1_min_promotions"]),
        )

    def _scoreline_spec(self) -> CountSpec:
        return CountSpec(**(self.seams.get("scoreline") or {}))

    def scoreline_family(self) -> CountSpec | None:
        """The configured family, or None when it IS the production Poisson-and-tau path.

        None rather than an inert spec, so that switching the seam off does not merely produce the
        same numbers by a longer route -- it removes the family code from the call graph entirely.
        """
        spec = self._scoreline_spec()
        return None if spec.is_inert else spec


@dataclass(frozen=True)
class GoalMarketsConfig:
    """The goal-market yardstick (eval/goal_markets.py). Measurement only."""

    over_under_line: float
    total_goals_cap: int
    climatology_seasons: int
    consistency_tolerance: float


@dataclass(frozen=True)
class OddsRatingsConfig:
    """The market-informed `odds-ratings` arm: ratings fitted to earlier matches' prices."""

    families: tuple[str, ...]
    closing_families: tuple[str, ...]
    half_life_days: float
    level_half_life_days: float
    ridge: float
    lookback_days: float
    inversion_tolerance: float
    inversion_max_iter: int


@dataclass(frozen=True)
class EloRatingConfig:
    """Elo scheme parameters. Used by the elo-dc comparison arm only, never by production."""

    initial_rating: float
    k: float
    home_advantage: float
    gd_two_goal: float
    gd_slope_offset: float
    gd_slope_divisor: float
    decay_half_life_days: float

    def to_scheme(self):
        """The dataclass the replay itself takes."""
        from plmodel.ratings.elo import EloConfig

        return EloConfig(
            initial_rating=self.initial_rating,
            k=self.k,
            home_advantage=self.home_advantage,
            gd_two_goal=self.gd_two_goal,
            gd_slope_offset=self.gd_slope_offset,
            gd_slope_divisor=self.gd_slope_divisor,
        )


@dataclass(frozen=True)
class SeasonConfig:
    """The season Monte Carlo: how many replicates, which questions, how uncertainty propagates."""

    n_replicates: int
    validation_replicates: int
    chunk_size: int
    fixtures_per_week: int
    validation_weeks: tuple[int, ...]
    prob_floor: float
    questions: dict[str, tuple[str, int]]
    uncertainty: str
    drift: dict[str, float]
    points_deductions: dict[str, dict[str, int]]

    def question_specs(self) -> tuple[Any, ...]:
        from plmodel.season.table import Question

        return tuple(Question(name=n, end=end, places=places)
                     for n, (end, places) in self.questions.items())

    def spec(self, *, uncertainty: str | None = None, n_replicates: int | None = None,
             drift_sd: float | None = None):
        """A :class:`plmodel.season.simulate.SeasonSpec` for one uncertainty mode.

        ``drift_sd`` overrides both standard deviations at once. It exists for the calibration
        sweep, which has to try values the config does not yet hold; production reads the config.
        """
        from plmodel.season.simulate import UNCERTAINTY_DRIFT, DriftSpec, SeasonSpec

        mode = uncertainty if uncertainty is not None else self.uncertainty
        drift = None
        if mode == UNCERTAINTY_DRIFT:
            settings = dict(self.drift)
            if drift_sd is not None:
                settings["attack_sd"] = settings["defence_sd"] = float(drift_sd)
            drift = DriftSpec(
                attack_sd=float(settings["attack_sd"]),
                defence_sd=float(settings["defence_sd"]),
                correlation=float(settings["correlation"]),
                horizon_exponent=float(settings["horizon_exponent"]),
            )
        return SeasonSpec(
            n_replicates=int(n_replicates if n_replicates is not None else self.n_replicates),
            chunk_size=self.chunk_size,
            questions=self.question_specs(),
            uncertainty=mode,
            drift=drift,
        )


@dataclass(frozen=True)
class AuditConfig:
    """The calibration slices. Diagnostics, never gates."""

    calibration_bins: int
    big_six: tuple[str, ...]


@dataclass(frozen=True)
class Config:
    """The whole config.yaml, typed."""

    acceptance_rule: str
    seed: int
    cache_dir: Path
    static_dir: Path
    output_dir: Path
    data: DataConfig
    odds: OddsConfig
    backtest: BacktestConfig
    audit: AuditConfig
    model: ModelConfig
    elo: EloRatingConfig
    season: SeasonConfig
    # sha256 of the config file as loaded. Every hyperparameter this project has lives in that
    # file, so this one string identifies the whole specification — which is what lets a cached
    # walk prove it was produced by the same configuration rather than merely claim it.
    digest: str = ""
    # The market-informed track's model. Defaulted only so hand-built configs in tests need not
    # name it; load_config always sets it from config.yaml and refuses a file without it.
    odds_ratings: OddsRatingsConfig | None = None
    goal_markets: GoalMarketsConfig | None = None


def _require(raw: dict[str, Any], key: str) -> Any:
    if key not in raw:
        raise ConfigError(f"config.yaml missing required key: {key!r}")
    return raw[key]


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    """A config section, tolerating the `key: {}` and `key:` (null) spellings of 'empty'."""
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"config.yaml section {key!r} must be a mapping, got {type(value).__name__}")
    return value


def _span(raw: Any, key: str) -> SeasonSpan:
    if not isinstance(raw, dict) or {"first_season", "last_season"} - set(raw):
        raise ConfigError(f"config.yaml {key} needs first_season and last_season")
    first, last = str(raw["first_season"]), str(raw["last_season"])
    if first > last:
        raise ConfigError(f"config.yaml {key}: first_season {first} is after last_season {last}")
    return SeasonSpan(first_season=first, last_season=last)


def load_config(path: Path | str | None = None) -> Config:
    """Read config.yaml into a :class:`Config`.

    The acceptance rule is validated to be present and non-empty here rather than at its use
    sites: every harness report embeds it, so a missing rule must fail at load, not at write.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise ConfigError(f"config not found: {cfg_path}")
    source = cfg_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(source) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config.yaml must parse to a mapping, got {type(raw).__name__}")

    rule = str(_require(raw, "acceptance_rule")).strip()
    if not rule:
        raise ConfigError("acceptance_rule is empty; every harness report must embed it")

    paths = _section(raw, "paths")
    missing_paths = [k for k in ("cache_dir", "static_dir", "output_dir") if k not in paths]
    if missing_paths:
        raise ConfigError(f"config.yaml paths section missing: {missing_paths}")

    d = _section(raw, "data")
    missing_data = [
        k for k in ("base_url", "divisions", "first_season") if k not in d
    ]
    if missing_data:
        raise ConfigError(f"config.yaml data section missing: {missing_data}")

    o = _section(raw, "odds")
    odds_keys = ("devig_primary", "devig_sensitivity", "gate_benchmark", "sum_tolerance",
                 "informed_gate_benchmark")
    missing_odds = [k for k in odds_keys if k not in o]
    if missing_odds:
        raise ConfigError(f"config.yaml odds section missing: {missing_odds}")

    b = _section(raw, "backtest")
    backtest_keys = (
        "prediction_division", "test_span", "sensitivity_span", "tuning_span",
        "half_life_grid_days", "refit_every", "min_train_matches", "n_boot", "fdr_alpha",
        "tuning_stationarity_ratio", "tuning_min_train_matches",
    )
    missing_backtest = [k for k in backtest_keys if k not in b]
    if missing_backtest:
        raise ConfigError(f"config.yaml backtest section missing: {missing_backtest}")

    a = _section(raw, "audit")
    missing_audit = [k for k in ("calibration_bins", "big_six") if k not in a]
    if missing_audit:
        raise ConfigError(f"config.yaml audit section missing: {missing_audit}")

    m = _section(raw, "model")
    model_keys = ("max_goals", "decay_half_life_days", "min_effective_share", "max_iter",
                  "param_bounds", "seams")
    missing_model = [k for k in model_keys if k not in m]
    if missing_model:
        raise ConfigError(f"config.yaml model section missing: {missing_model}")
    required_bounds = ("intercept", "home_advantage", "rho", "strength", "elo_slope")
    missing_bounds = [k for k in required_bounds if k not in m["param_bounds"]]
    if missing_bounds:
        raise ConfigError(f"config.yaml model.param_bounds missing: {missing_bounds}")

    se = _section(raw, "season")
    season_keys = ("n_replicates", "validation_replicates", "chunk_size", "fixtures_per_week",
                   "validation_weeks", "prob_floor", "questions", "uncertainty", "drift")
    missing_season = [k for k in season_keys if k not in se]
    if missing_season:
        raise ConfigError(f"config.yaml season section missing: {missing_season}")
    drift_keys = ("attack_sd", "defence_sd", "correlation", "horizon_exponent")
    missing_drift = [k for k in drift_keys if k not in (se["drift"] or {})]
    if missing_drift:
        raise ConfigError(f"config.yaml season.drift missing: {missing_drift}")

    gmk = _section(raw, "goal_markets")
    gm_keys = ("over_under_line", "total_goals_cap", "climatology_seasons", "consistency_tolerance")
    missing_gm = [k for k in gm_keys if k not in gmk]
    if missing_gm:
        raise ConfigError(f"config.yaml goal_markets section missing: {missing_gm}")

    orr = _section(raw, "odds_ratings")
    missing_orr = [k for k in ("families", "closing_families", "half_life_days",
                                         "level_half_life_days", "ridge",
                                         "lookback_days",
                                         "inversion_tolerance", "inversion_max_iter") if k not in orr]
    if missing_orr:
        raise ConfigError(f"config.yaml odds_ratings section missing: {missing_orr}")

    e = _section(raw, "elo")
    elo_keys = ("initial_rating", "k", "home_advantage", "gd_two_goal", "gd_slope_offset",
                "gd_slope_divisor", "decay_half_life_days")
    missing_elo = [k for k in elo_keys if k not in e]
    if missing_elo:
        raise ConfigError(f"config.yaml elo section missing: {missing_elo}")

    return Config(
        acceptance_rule=rule,
        seed=int(_require(raw, "seed")),
        cache_dir=REPO_ROOT / str(paths["cache_dir"]),
        static_dir=REPO_ROOT / str(paths["static_dir"]),
        output_dir=REPO_ROOT / str(paths["output_dir"]),
        data=DataConfig(
            base_url=str(d["base_url"]).rstrip("/"),
            divisions=tuple(str(x) for x in d["divisions"]),
            first_season=str(d["first_season"]),
            min_expected_rows={str(k): int(v) for k, v in (d.get("min_expected_rows") or {}).items()},
        ),
        odds=OddsConfig(
            devig_primary=str(o["devig_primary"]),
            devig_sensitivity=str(o["devig_sensitivity"]),
            gate_benchmark=str(o["gate_benchmark"]),
            diagnostic_benchmarks=tuple(str(x) for x in (o.get("diagnostic_benchmarks") or ())),
            sum_tolerance=float(o["sum_tolerance"]),
            informed_gate_benchmark=str(o["informed_gate_benchmark"]),
        ),
        backtest=BacktestConfig(
            prediction_division=str(b["prediction_division"]),
            test_span=_span(b["test_span"], "test_span"),
            sensitivity_span=_span(b["sensitivity_span"], "sensitivity_span"),
            tuning_span=_span(b["tuning_span"], "tuning_span"),
            half_life_grid_days=tuple(float(x) for x in b["half_life_grid_days"]),
            refit_every=int(b["refit_every"]),
            min_train_matches=int(b["min_train_matches"]),
            n_boot=int(b["n_boot"]),
            fdr_alpha=float(b["fdr_alpha"]),
            tuning_stationarity_ratio=float(b["tuning_stationarity_ratio"]),
            tuning_min_train_matches=int(b["tuning_min_train_matches"]),
        ),
        audit=AuditConfig(
            calibration_bins=int(a["calibration_bins"]),
            big_six=tuple(str(x) for x in a["big_six"]),
        ),
        model=ModelConfig(
            max_goals=int(m["max_goals"]),
            decay_half_life_days=float(m["decay_half_life_days"]),
            min_effective_share=float(m["min_effective_share"]),
            max_iter=int(m["max_iter"]),
            param_bounds={
                k: (float(v[0]), float(v[1])) for k, v in m["param_bounds"].items()
            },
            seams=dict(m["seams"] or {}),
            gbm=dict(m.get("gbm") or {}),
            context=dict(m.get("context") or {}),
        ),
        elo=EloRatingConfig(**{k: float(e[k]) for k in elo_keys}),
        season=SeasonConfig(
            n_replicates=int(se["n_replicates"]),
            validation_replicates=int(se["validation_replicates"]),
            chunk_size=int(se["chunk_size"]),
            fixtures_per_week=int(se["fixtures_per_week"]),
            validation_weeks=tuple(int(w) for w in se["validation_weeks"]),
            prob_floor=float(se["prob_floor"]),
            questions={str(k): (str(v[0]), int(v[1])) for k, v in (se["questions"] or {}).items()},
            uncertainty=str(se["uncertainty"]),
            drift={k: float(v) for k, v in (se["drift"] or {}).items()},
            points_deductions={
                str(season): {str(t): int(p) for t, p in (block or {}).items()}
                for season, block in (se.get("points_deductions") or {}).items()
            },
        ),
        digest=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        odds_ratings=OddsRatingsConfig(
            families=tuple(str(f) for f in orr["families"]),
            closing_families=tuple(str(f) for f in orr["closing_families"]),
            half_life_days=float(orr["half_life_days"]),
            level_half_life_days=float(orr["level_half_life_days"]),
            ridge=float(orr["ridge"]),
            lookback_days=float(orr["lookback_days"]),
            inversion_tolerance=float(orr["inversion_tolerance"]),
            inversion_max_iter=int(orr["inversion_max_iter"]),
        ),
        goal_markets=GoalMarketsConfig(
            over_under_line=float(gmk["over_under_line"]),
            total_goals_cap=int(gmk["total_goals_cap"]),
            climatology_seasons=int(gmk["climatology_seasons"]),
            consistency_tolerance=float(gmk["consistency_tolerance"]),
        ),
    )
