# Alpha-search framework for WorldQuant BRAIN

A genetic-algorithm framework that searches over formulaic-alpha templates, scores candidates, and
screens them **before** they reach BRAIN's submission checks — including two checks BRAIN's own
in-sample metrics do not provide:

- **Self-correlation on date-aligned daily PnL** against your own ACTIVE alphas, which works even
  when two PnL histories end on different dates.
- **A public proxy for platform-wide crowding** (PROD_CORRELATION risk), based on how many existing
  alphas already use each field (`alphaCount`), with grouping and normaliser fields excluded.

The whole pipeline runs offline against a `FakeWorker` (no API calls, no simulation quota), so the
search, scoring and bookkeeping can be tested before spending real simulations.

## Architecture

```
template + placeholder space ──► GeneticAlgorithmProcess (selection / crossover / mutation / elitism)
                                        │  candidates
                                        ▼
                         Worker ── BrainSession (retry on 401 / 429 / connection errors)
                         FakeWorker (offline, synthetic results)
                                        │  IS metrics + PnL
                                        ▼
        Scorer = CombinedPiecewiseScorer (Sharpe vs turnover)
                 ∘ CorrelationPenaltyScorer (own ACTIVE alphas, daily-PnL correlation)
                 ∘ NoveltyPenaltyScorer     (field alphaCount as a crowding proxy)
```

The scorers are decorators: any base fitness can be wrapped with either penalty.

## Quick start

```bash
uv sync
uv run pytest -q                                                    # 19 unit tests
uv run python scripts/run_ga_search.py --generations 2 --population 6   # offline dry run
```

A live run (`--live`) needs a BRAIN account. Set the credentials as environment variables, never in files:

```bash
export WQ_BRAIN_USERNAME=...
export WQ_BRAIN_PASSWORD=...
uv run python scripts/fetch_data_fields.py      # cache field metadata under references/ (gitignored)
uv run python scripts/run_ga_search.py --live
```

The search space in `scripts/run_ga_search.py` is illustrative: replace the `FIELD_*` placeholders
with fields chosen from your own field search (`scripts/find_candidates.py`).

## Lessons encoded in the code

- **Self-correlation should be measured on daily PnL changes, by date-aligned overlap.** Comparing
  cumulative curves, or requiring equal-length series, silently skips the check.
- **Low self-correlation does not imply low PROD_CORRELATION.** The platform-wide pool has no API;
  `alphaCount` is the best public proxy.
- **Session validity is decided by the server, not by a hard-coded timeout.** The cached session is
  reused until BRAIN returns 401.
- **Failures should carry their cause.** Failed tasks store the HTTP status and exception text
  instead of a bare `False`.

See [`doc/PROJECT_OVERVIEW.md`](doc/PROJECT_OVERVIEW.md) for the module-by-module description.

## Scope

This repository contains the framework only. Account-specific material is not distributed: the
field database, discovered alpha expressions, PnL series and research notes.

## License and attribution

Licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The project began
from the `wq-alpha-research` skill template by QuantML-Research
(<https://github.com/QuantML-Research/wq-alpha-research>, CC BY-NC 4.0). The GA framework,
correlation and novelty scoring, worker and session handling, tests, and scripts were written for
this repository.
