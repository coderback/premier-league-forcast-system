"""The live ledger: forecasts frozen before kickoff, scored after the result lands.

A backtest can always be re-run; a live forecast cannot. Writing the probabilities to a dated file
*before* the matches are played is what makes the running record a pre-registration rather than a
reconstruction.

An honest note on how much that buys, for the model-free arms specifically. Uniform, home-always
and the de-vigged market have no fitted parameters, and football-data.co.uk publishes closing odds
in the season file after the fact — so a ledger rebuilt in September is numerically identical to
one frozen in August. There is nothing to peek at yet. The discipline becomes load-bearing the
moment a *fitted* model is added, because then the frozen file is the only evidence of what the
model believed before it saw the result. Building it now is operational rehearsal, and it means
the habit exists before it matters.

The barrier is the same one the backtest uses: the next unplayed match date. Forecasts are made
from data strictly before it.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from plmodel.config import Config

LEDGER_SUFFIX = ".json"

# Seconds allowed for each git call. A freeze happens with a match about to kick off, so the
# commit must never be the thing that hangs; failing loudly and leaving the file on disk is
# strictly better than blocking.
_GIT_TIMEOUT = 30


def split_past_fixtures(
    fixtures: pd.DataFrame, today: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fixtures dated today or later, fixtures dated before today).

    A fixture still unplayed in the corpus after its date has either been postponed or been played
    without the corpus knowing. Neither can be frozen: a forecast written after kickoff is not a
    forecast. Left in, the earliest of them would become the barrier and the freeze would go back in
    time, so they are set aside and named instead.
    """
    past = fixtures["date"] < pd.Timestamp(today).normalize()
    return fixtures[~past], fixtures[past]


def corpus_staleness(
    history: pd.DataFrame, latest_published: pd.Timestamp | None
) -> str | None:
    """Why the corpus is behind the source, or None when it is not.

    ``latest_published`` is the last result date in the source's current season file. Any result
    after the corpus's last one means a freeze now would train without it, while the backtest it is
    validated by always had every earlier result. That asymmetry is the defect, so it refuses.
    """
    if latest_published is None:
        return None
    corpus_last = pd.Timestamp(history["date"].max()) if len(history) else None
    if corpus_last is None or pd.Timestamp(latest_published) > corpus_last:
        return (
            f"the source has results through {pd.Timestamp(latest_published).date()} but the "
            f"corpus ends {corpus_last.date() if corpus_last is not None else '(empty)'}; "
            "run `pl ingest` first"
        )
    return None


def round_dates(fixtures: pd.DataFrame) -> list[pd.Timestamp]:
    """The dates of the coming round: from the earliest unplayed date, every following date until
    one would bring back a club already in the round.

    One run freezes all of them, so a round spread over Friday to Monday is not lost to a missed
    Sunday run. Stopping where a club reappears keeps the cost of freezing early small and
    bounded: a Sunday forecast made on Friday lacks Saturday's results, but none of them is the
    Sunday club's own previous match. Each frozen file records how many such fixtures were pending.
    """
    if len(fixtures) == 0:
        return []
    dates: list[pd.Timestamp] = []
    clubs: set[str] = set()
    for date, day in fixtures.groupby("date", sort=True):
        playing = set(day["home_team"]) | set(day["away_team"])
        if clubs & playing:
            break
        dates.append(pd.Timestamp(date))
        clubs |= playing
    return dates


def next_barrier(fixtures: pd.DataFrame) -> pd.Timestamp | None:
    """The earliest unplayed match date, or None when the fixture list is empty."""
    if len(fixtures) == 0:
        return None
    return pd.Timestamp(fixtures["date"].min())


def freeze_matchday(
    fixtures: pd.DataFrame,
    history: pd.DataFrame,
    cfg: Config,
    ledger_dir: Path,
    *,
    arm_names: list[str],
    staleness_check: dict | None = None,
    barrier: pd.Timestamp | None = None,
) -> tuple[Path, dict] | None:
    """Write the next unplayed matchday's forecasts to a dated file.

    ``staleness_check`` is what the caller verified about the corpus before freezing (the source's
    last result date, or why it was not checked). It is written into the file so the ledger says
    what the forecast knew, not only when it was made.

    Returns ``(path, block)``, or None when there is nothing to freeze. Refuses to overwrite an
    existing file for the same barrier: a frozen forecast that can be rewritten after the fact is
    not frozen, and silently replacing one would destroy the only thing this file is for.
    """
    from plmodel.eval.backtest import Split
    from plmodel.eval.compare import ArmContext, ArmSpec, _REGISTRY, arm_track

    barrier = next_barrier(fixtures) if barrier is None else pd.Timestamp(barrier)
    if barrier is None:
        return None
    # Fixtures of this division dated before this barrier and not yet played: results this
    # forecast could not know, which the backtest at the same barrier would have had.
    n_pending = int((fixtures["date"] < barrier).sum())

    day = fixtures[fixtures["date"] == barrier].sort_values("home_team", kind="stable")
    # Strictly before the barrier, exactly as the backtest splits. Same-day results are excluded
    # even when they exist: with date-granular barriers (kickoff times only exist from 2019/20)
    # an early kickoff cannot inform a later one on the same day without breaking the symmetry
    # between the live path and the backtest it is validated by. The count is recorded rather than
    # asserted away — asserting on the *filtered* frame would be vacuous, since the filter is what
    # makes the assertion true.
    train = history[history["date"] < barrier]
    n_excluded_same_day = int((history["date"] == barrier).sum())

    # The live barrier expressed as a Split, so forecasters take exactly the same path here as in
    # the backtest. Indices describe `train` followed by `day`; `is_refit` is always True because
    # a live forecast has no earlier fit in this process to reuse.
    split = Split(
        index=0, barrier=barrier, fit_barrier=barrier,
        train_end=len(train), test_start=len(train), test_stop=len(train) + len(day),
        is_refit=True,
    )
    specs = [ArmSpec.parse(name) for name in arm_names]
    forecasts: dict[str, np.ndarray] = {}
    arm_errors: dict[str, str] = {}
    for spec in specs:
        # Each arm gets its own state, exactly as `run_arm` gives each arm its own walk. A shared
        # dict let `dixon-coles` warm-start from the fit `dc+sot-form` had just left in
        # `state["fit"]`, which moved its frozen forecasts by up to 0.0006 (2026-12-14).
        state: dict = {}
        try:
            probs = np.asarray(
                _REGISTRY[spec.forecaster](ArmContext(split, day, train, cfg, state)), dtype=float
            )
        except Exception as exc:  # noqa: BLE001 -- recorded, and re-raised for independent arms
            # A market-informed arm depends on prices the source may not have published yet. Its
            # failure is written into the file and the freeze goes on: it must never cost the
            # production forecast. An independent arm failing is a real fault and still stops it.
            if arm_track(spec.name).track == "independent":
                raise
            arm_errors[spec.name] = f"{type(exc).__name__}: {exc}"
            continue
        forecasts[spec.name] = probs
    markets = _markets_at_freeze(day, cfg)

    block = {
        "barrier": str(barrier.date()),
        "frozen_at": pd.Timestamp.now("UTC").isoformat(),
        "division": cfg.backtest.prediction_division,
        "n_fixtures": int(len(day)),
        "n_train_matches": int(len(train)),
        "n_excluded_same_day": n_excluded_same_day,
        "n_pending_before_barrier": n_pending,
        "train_last_date": str(pd.Timestamp(train["date"].max()).date()) if len(train) else None,
        "staleness_check": staleness_check,
        "arms": list(forecasts),
        "tracks": {name: arm_track(name).track for name in forecasts},
        "arm_errors": arm_errors,
        "acceptance_rule": cfg.acceptance_rule,
        "fixtures": [
            {
                "date": str(pd.Timestamp(row.date).date()),
                "home_team": row.home_team,
                "away_team": row.away_team,
                "forecasts": {
                    arm: [float(x) for x in probs[i]] for arm, probs in forecasts.items()
                },
                "market_at_freeze": {
                    family: value[i] for family, value in markets.items() if value[i] is not None
                },
            }
            for i, row in enumerate(day.itertuples(index=False))
        ],
    }

    ledger_dir.mkdir(parents=True, exist_ok=True)
    path = ledger_dir / f"{barrier.date()}{LEDGER_SUFFIX}"
    if path.exists():
        raise FileExistsError(
            f"{path} already exists; a frozen forecast is not rewritten. Delete it deliberately "
            "if it was written in error, and record why."
        )
    path.write_text(json.dumps(block, indent=2), encoding="utf-8")
    return path, block


def _markets_at_freeze(day: pd.DataFrame, cfg: Config) -> dict[str, list[dict | None]]:
    """The pre-close prices the feed carried for each fixture when it was frozen, de-vigged.

    The gate benchmark is the Friday line, and the only Friday line that matches a live forecast
    exactly is the one that existed when the forecast was frozen: the season file is published
    later and its pre-close columns may be a different snapshot. So the prices are written into the
    frozen file beside the forecasts, raw and de-vigged, and the ledger is scored against them.
    Families the feed does not carry, or did not price, are left out rather than filled.
    """
    from plmodel.data.odds import FAMILIES, OddsError, market_probabilities

    names = [cfg.odds.gate_benchmark, *cfg.odds.diagnostic_benchmarks]
    out: dict[str, list[dict | None]] = {}
    for name in dict.fromkeys(names):
        family = FAMILIES.get(name)
        if family is None or family.is_closing or not set(family.columns) <= set(day.columns):
            continue
        try:
            probs = market_probabilities(day, name, cfg.odds.devig_primary,
                                         sum_tolerance=cfg.odds.sum_tolerance)
        except OddsError:
            continue
        raw = day.loc[:, list(family.columns)].to_numpy(dtype=float)
        out[name] = [
            None if np.isnan(probs["p_home"].iloc[i]) else {
                "odds": [float(x) for x in raw[i]],
                "probs": [float(probs[c].iloc[i]) for c in ("p_home", "p_draw", "p_away")],
            }
            for i in range(len(day))
        ]
    return out


def commit_frozen(path: Path) -> dict[str, object]:
    """Commit one frozen ledger file, and nothing else.

    **What this buys, stated precisely.** A file sitting in a gitignored directory supports no
    claim at all about when it was written: the filename is chosen by whoever wrote it, so any
    file could be created at any moment with any date in its name. Committing puts the file in a
    hash chain, so altering it afterwards means rewriting history rather than editing a file.

    **What it does not buy.** A local commit is not a trusted timestamp — ``GIT_COMMITTER_DATE``
    will set a commit's date to anything you like. What completes the guarantee is *pushing*, at
    which point a third party has recorded when it received the object. This function therefore
    reports whether the branch is ahead of its upstream, and the caller says so; it deliberately
    does not push, because that is an outward-facing act and belongs to whoever is running it.

    **Scoped to the one file, on purpose.** ``git commit -- <path>`` commits that path regardless
    of what else is staged, so someone mid-refactor who freezes a matchday does not get their
    work-in-progress swept into the commit.

    Never raises. The freeze is already on disk by the time this runs, and losing it to a failed
    commit -- no git binary, no repository, a rejecting hook -- would be a far worse outcome than
    an uncommitted file plus an honest message.
    """
    path = Path(path)

    def git(*args: str) -> subprocess.CompletedProcess | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=path.parent, capture_output=True, text=True,
                timeout=_GIT_TIMEOUT, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    root = git("rev-parse", "--show-toplevel")
    if root is None or root.returncode != 0:
        return {"committed": False, "reason": "not a git repository (or git is unavailable)"}

    added = git("add", "--", str(path))
    if added is None or added.returncode != 0:
        detail = (added.stderr or "").strip() if added else "git add could not be run"
        return {"committed": False, "reason": f"git add failed: {detail}"}

    message = f"chore: freeze live forecasts for {path.stem}"
    done = git("commit", "-m", message, "--", str(path))
    if done is None or done.returncode != 0:
        detail = (done.stdout or done.stderr or "").strip() if done else "git commit not run"
        return {"committed": False, "reason": f"git commit failed: {detail.splitlines()[0] if detail else 'unknown'}"}

    sha = git("rev-parse", "--short", "HEAD")
    ahead = git("rev-list", "--count", "@{upstream}..HEAD")
    unpushed = None
    if ahead is not None and ahead.returncode == 0 and ahead.stdout.strip().isdigit():
        unpushed = int(ahead.stdout.strip())
    return {
        "committed": True,
        "commit": (sha.stdout.strip() if sha and sha.returncode == 0 else None),
        "message": message,
        # None means there is no upstream to compare against, which is itself worth reporting:
        # a ledger on a branch nobody has ever pushed has no external witness.
        "unpushed_commits": unpushed,
    }


def load_ledger(ledger_dir: Path) -> list[dict]:
    """Every frozen block, oldest first."""
    if not ledger_dir.exists():
        return []
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(ledger_dir.glob(f"*{LEDGER_SUFFIX}"))
    ]


def score_ledger(ledger_dir: Path, results: pd.DataFrame) -> pd.DataFrame:
    """Score every frozen forecast whose match now has a result.

    Fixtures still unplayed are skipped rather than dropped from the ledger — they are simply not
    scorable yet, and will be next time this runs.
    """
    from plmodel.eval import metrics

    played = {
        (str(pd.Timestamp(r.date).date()), r.home_team, r.away_team): r.result
        for r in results.itertuples(index=False)
    }
    codes = {"H": metrics.HOME, "D": metrics.DRAW, "A": metrics.AWAY}

    rows: list[dict[str, object]] = []
    for block in load_ledger(ledger_dir):
        for fixture in block["fixtures"]:
            key = (fixture["date"], fixture["home_team"], fixture["away_team"])
            if key not in played:
                continue
            outcome = np.array([codes[played[key]]])
            for arm, probs in fixture["forecasts"].items():
                p = np.asarray([probs], dtype=float)
                rows.append(
                    {
                        "barrier": block["barrier"],
                        "home_team": fixture["home_team"],
                        "away_team": fixture["away_team"],
                        "result": played[key],
                        "arm": arm,
                        "rps": float(metrics.rps(p, outcome)[0]),
                    }
                )
            # The Friday market as it stood at the freeze, scored on the same footing: the
            # information-matched yardstick for every arm in the file.
            for family, priced in (fixture.get("market_at_freeze") or {}).items():
                p = np.asarray([priced["probs"]], dtype=float)
                rows.append(
                    {
                        "barrier": block["barrier"],
                        "home_team": fixture["home_team"],
                        "away_team": fixture["away_team"],
                        "result": played[key],
                        "arm": f"market:{family} (at freeze)",
                        "rps": float(metrics.rps(p, outcome)[0]),
                    }
                )
    if not rows:
        return pd.DataFrame()

    scored = pd.DataFrame(rows)
    return (
        scored.groupby("arm", sort=True)
        .agg(n=("rps", "size"), rps=("rps", "mean"))
        .reset_index()
    )


def ledger_resolution(
    ledger_dir: Path, results: pd.DataFrame, today: pd.Timestamp
) -> dict[str, object]:
    """What became of every frozen fixture: scored, still to come, or past its date unresolved.

    A frozen fixture is scored only on the date it was frozen for. A postponed match never meets
    its key, so without this count it would vanish from the ledger in silence, and a ledger that
    loses its awkward entries quietly is not one. For each fixture past its date with no result,
    it says whether the same pairing was played later (rescheduled) or has no result at all yet
    (postponed and not yet replayed, or played and not yet ingested).
    """
    on_date = {
        (str(pd.Timestamp(r.date).date()), r.home_team, r.away_team)
        for r in results.itertuples(index=False)
    }
    by_pair: dict[tuple[str, str], list[pd.Timestamp]] = {}
    for r in results.itertuples(index=False):
        by_pair.setdefault((r.home_team, r.away_team), []).append(pd.Timestamp(r.date))

    today = pd.Timestamp(today).normalize()
    n_frozen = n_scored = n_to_come = 0
    unresolved: list[dict[str, object]] = []
    for block in load_ledger(ledger_dir):
        for fixture in block["fixtures"]:
            n_frozen += 1
            date = pd.Timestamp(fixture["date"])
            if (fixture["date"], fixture["home_team"], fixture["away_team"]) in on_date:
                n_scored += 1
            elif date >= today:
                n_to_come += 1
            else:
                later = sorted(d for d in by_pair.get((fixture["home_team"], fixture["away_team"]), [])
                               if d > date)
                unresolved.append({
                    "date": fixture["date"],
                    "home_team": fixture["home_team"],
                    "away_team": fixture["away_team"],
                    "status": (f"rescheduled: played {later[0].date()}, not scored" if later
                               else "no result yet: postponed, or played and not yet ingested"),
                })
    return {
        "n_frozen": n_frozen,
        "n_scored": n_scored,
        "n_to_come": n_to_come,
        "unresolved": unresolved,
    }
