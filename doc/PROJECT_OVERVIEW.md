# Project Overview

This is a personal WorldQuant BRAIN alpha-research toolkit: a local field database, a set of
research/backtest driver scripts, and a genetic-algorithm search framework (`src/`) that mines,
scores, and screens alpha candidates before they ever reach BRAIN's own submission checks.

## Directory Layout

```
wq-alpha-research/
├── README.md                 Setup + quick-start guide
├── doc/                       Documentation (this file, and future module-level docs).
├── test/                      Unit tests for src/.
├── references/                Local cache of BRAIN's field metadata, created by
│                              scripts/fetch_data_fields.py (gitignored, not distributed).
├── src/                       Core research infrastructure (see below).
├── scripts/                   Executable entry points that use src/.
└── DB/                        Runtime data — gitignored, regenerated on every run.
    ├── session_cache.pkl      Cached BrainSession, reused until BRAIN itself says 401.
    ├── AlphaDB/               Per-alpha task state: pending/ complete/ error/.
    └── ResearchDB/
        └── results/           CSV/JSON output from GA searches and batch backtests.
```

## `src/` modules

| Module | Responsibility |
|---|---|
| `paths.py` | Single source of truth for every path constant (`DB/`, `references/`, etc.). All other modules import from here instead of computing `Path(__file__)...` themselves. |
| `alpha.py` | The `Alpha` data class and `AlphaStage` enum (pending/complete/error), persisted as JSON files under `DB/AlphaDB/`. |
| `alpha_list.py` | A batch of `Alpha`s submitted and polled together. |
| `worker.py` | `BrainSession` (authenticated HTTP client with 401/429/connection-error retry) and `Worker`/`FakeWorker` (the background loop that submits pending alphas to BRAIN, polls for completion, and marks them complete/error). `FakeWorker` fabricates results with zero network calls, so the whole pipeline can be exercised for free before spending real simulation quota. |
| `research_process.py` | `GeneticAlgorithmProcess`: a standard truncation-selection / uniform-crossover / per-gene-mutation GA over a template + placeholder search space, with elitism (the top-`elite_count` genes per generation carry over unmutated). |
| `scorer.py` | Fitness functions for the GA. `CombinedPiecewiseScorer` rewards Sharpe while penalizing high turnover. `CorrelationPenaltyScorer` and `NoveltyPenaltyScorer` wrap any base scorer (decorator pattern) to additionally penalize candidates that look too similar to your own ACTIVE alphas, or that lean on fields so heavily-mined platform-wide that PROD_CORRELATION is likely — see Design principle 1 below. |
| `correlation.py` | Date-aligned daily-return correlation between two alphas' PnL histories. Deliberately does **not** require equal-length series — two alphas simulated at different times will have PnL histories ending on different dates, and truncation-selection-league correlation checks must still work correctly. |
| `field_novelty.py` | Looks up a field's `alphaCount` (how many already-submitted alphas across the whole platform use it) from the local field database, as a public proxy for PROD_CORRELATION risk. Excludes common normalizer/utility fields (`cap`, `close`, `assets`, ..., and the `industry`/`sector`/`subindustry`/`market` grouping keywords, which are themselves field IDs with enormous `alphaCount`) so novelty scoring reflects "is this field's *economic idea* common," not "did this alpha use `group_rank`." |

## `scripts/` entry points

- `run_ga_search.py` — GA-driven search over a template + placeholder space (the space shipped here is illustrative). Defaults to a `FakeWorker` dry run; pass `--live` to actually spend BRAIN simulation quota.
- `find_candidates.py` — search the local field database by category/coverage/`alphaCount` without touching the network.
- `fetch_data_fields.py` / `fetch_operators.py` — (re-)download the field metadata and the operator list available to your account into `references/`.
- `brain_login.py` — standalone login helper, useful for completing a pending biometric verification.

## Design principles this project has learned the hard way

1. **A scorer that "passes" locally is not the same as BRAIN approving it.** `CorrelationPenaltyScorer` only sees your own ACTIVE alphas (the only list the API exposes); PROD_CORRELATION checks against the whole platform's alphas, which no API exposes. `NoveltyPenaltyScorer` exists because `alphaCount` is the best available public proxy for that invisible risk.
2. **Session validity is BRAIN's call, not ours.** `BrainSession.login()` does not guess a TTL for the cached session; it loads the cache unconditionally and lets a real 401 response trigger re-login. No hardcoded timeout to re-tune every time BRAIN's policy changes.
3. **Every retry/fallback path should say why it retried.** Silent `except: return False` swallows exactly the information you need to diagnose a live failure — see `worker.py`'s `_mark_error()`, which stores the actual HTTP status/exception text onto the failed `Alpha` instead of discarding it.
