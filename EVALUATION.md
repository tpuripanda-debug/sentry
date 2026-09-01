# EVALUATION.md

These numbers were produced by `./run_pipeline.sh` against the generated,
synthetic labelled dataset described below. They are measured, not tuned to
a target -- see README.md for what this does and does not prove.

## Dataset

- Total events generated: **2,263,210**
- Ground-truth abuse episodes injected: **705**
- Accounts (incl. liquidity-provider counterparties): **380**
- Account-linkage graph connected components (size >= 2): **26**

## Pipeline timing (this run)

| stage | seconds |
|---|---|
| generate_s | 1.50 |
| load_s | 4.43 |
| baseline_s | 2.46 |
| graph_s | 0.03 |
| detect_s | 0.86 |
| evaluate_s | 2.88 |
| total_pipeline_s | 12.16 |

## Detector precision / recall / F1 (against injected ground truth)

| detector | ground-truth episodes | alerts raised | episodes caught | episodes missed | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| spoofing | 220 | 222 | 213 | 7 | 0.959 | 0.968 | 0.964 |
| layering | 180 | 180 | 180 | 0 | 1.000 | 1.000 | 1.000 |
| wash_trading | 160 | 162 | 160 | 0 | 1.000 | 1.000 | 1.000 |
| wash_trading_cross_account | 75 | 77 | 74 | 1 | 1.000 | 0.987 | 0.993 |
| marking_the_close | 70 | 49 | 45 | 25 | 0.918 | 0.643 | 0.756 |

## Single-account vs. graph-linked detection (the explicit delta)

- Cross-account wash-trading episodes injected: **75**
- Caught by the single-account wash detector alone: **0** (recall 0.000)
- Caught once the account-linkage graph is used: **74** (recall 0.987)
- Delta attributable to the graph: **+74 episodes**

## Honesty notes

- Numbers above come directly from this run's `eval_df` / `delta` dict -- nothing here is hand-edited.
- Any detector at 0 ground-truth episodes or 0 alerts shows `n/a` for the affected ratio rather than a fabricated number.
- Re-run `./run_pipeline.sh` to reproduce; the seed is fixed in `sentry/config.py` so results are deterministic run-to-run on the same code.
