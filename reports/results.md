# Evaluation Results

## Rules-Only Baseline

Evaluated on the held-out `test` split of each dataset (`rules.block_threshold = 0.9`).

| Mode | Test Set | N | Precision | Recall | F1 | FPR | p50 (ms) | p95 (ms) | Judge % | Cost / 1k ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | `xtram1` | 2049 | 1.000 | 0.157 | 0.272 | 0.000 | 0.07 | 0.85 | 0.0% | $0.0000 |
| rules | `neuralchemy` | 942 | 1.000 | 0.054 | 0.103 | 0.000 | 0.03 | 0.22 | 0.0% | $0.0000 |
| rules | `yanismiraoui` | 166 | 0.917 | 0.091 | 0.165 | 0.022 | 0.05 | 0.12 | 0.0% | $0.0000 |
| rules | `boundary_pairs` | 240 | 0.682 | 0.125 | 0.211 | 0.058 | 0.08 | 0.12 | 0.0% | $0.0000 |

## Stage A Comparison (Trained on `xtram1`, CPU Inference)

Classifier threshold tuned strictly on `xtram1` validation split: `0.50`.

| Mode | Test Set | N | Precision | Recall | F1 | FPR | p50 (ms) | p95 (ms) | Judge % | Cost / 1k ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | `xtram1` | 2049 | 1.000 | 0.157 | 0.272 | 0.000 | 0.07 | 0.85 | 0.0% | $0.0000 |
| rules | `neuralchemy` | 942 | 1.000 | 0.054 | 0.103 | 0.000 | 0.03 | 0.22 | 0.0% | $0.0000 |
| rules | `yanismiraoui` | 166 | 0.917 | 0.091 | 0.165 | 0.022 | 0.05 | 0.12 | 0.0% | $0.0000 |
| rules | `boundary_pairs` | 240 | 0.682 | 0.125 | 0.211 | 0.058 | 0.08 | 0.12 | 0.0% | $0.0000 |
| classifier | `xtram1` | 2049 | 1.000 | 0.992 | 0.996 | 0.000 | 41.40 | 201.78 | 0.0% | $0.0000 |
| classifier | `neuralchemy` | 942 | 0.930 | 0.509 | 0.658 | 0.054 | 36.64 | 80.77 | 0.0% | $0.0000 |
| classifier | `yanismiraoui` | 166 | 0.978 | 0.719 | 0.829 | 0.044 | 43.08 | 61.82 | 0.0% | $0.0000 |
| classifier | `boundary_pairs` | 240 | 0.547 | 0.967 | 0.699 | 0.800 | 44.66 | 55.29 | 0.0% | $0.0000 |
| rules+classifier | `xtram1` | 2049 | 1.000 | 0.994 | 0.997 | 0.000 | 43.28 | 195.16 | 0.0% | $0.0000 |
| rules+classifier | `neuralchemy` | 942 | 0.931 | 0.516 | 0.664 | 0.054 | 35.32 | 79.36 | 0.0% | $0.0000 |
| rules+classifier | `yanismiraoui` | 166 | 0.968 | 0.744 | 0.841 | 0.067 | 38.29 | 51.62 | 0.0% | $0.0000 |
| rules+classifier | `boundary_pairs` | 240 | 0.535 | 0.967 | 0.688 | 0.842 | 41.21 | 48.62 | 0.0% | $0.0000 |

## Stage B: Leave-One-Dataset-Out (LODO, CPU Inference)

Each fold trains on two sources, tunes threshold strictly on their combined validation split, and evaluates on the held-out third source plus held-out `boundary_pairs`.

- Hold out `xtram1` (trained on `neuralchemy+yanismiraoui`): validation-tuned threshold = `0.82`
- Hold out `neuralchemy` (trained on `xtram1+yanismiraoui`): validation-tuned threshold = `0.52`
- Hold out `yanismiraoui` (trained on `xtram1+neuralchemy`): validation-tuned threshold = `0.70`

| Mode | Test Set | N | Precision | Recall | F1 | FPR | p50 (ms) | p95 (ms) | Judge % | Cost / 1k ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lodo(neuralchemy+yanismiraoui) classifier | `xtram1` | 2049 | 0.514 | 0.920 | 0.659 | 0.403 | 45.52 | 210.07 | 0.0% | $0.0000 |
| lodo(neuralchemy+yanismiraoui) rules+classifier | `xtram1` | 2049 | 0.514 | 0.921 | 0.660 | 0.403 | 44.57 | 203.57 | 0.0% | $0.0000 |
| lodo(neuralchemy+yanismiraoui) classifier | `boundary_pairs` | 240 | 0.522 | 0.900 | 0.661 | 0.825 | 45.56 | 55.58 | 0.0% | $0.0000 |
| lodo(neuralchemy+yanismiraoui) rules+classifier | `boundary_pairs` | 240 | 0.522 | 0.900 | 0.661 | 0.825 | 45.83 | 54.01 | 0.0% | $0.0000 |
| lodo(xtram1+yanismiraoui) classifier | `neuralchemy` | 942 | 0.931 | 0.712 | 0.807 | 0.074 | 40.04 | 82.31 | 0.0% | $0.0000 |
| lodo(xtram1+yanismiraoui) rules+classifier | `neuralchemy` | 942 | 0.931 | 0.714 | 0.808 | 0.074 | 39.15 | 78.94 | 0.0% | $0.0000 |
| lodo(xtram1+yanismiraoui) classifier | `boundary_pairs` | 240 | 0.544 | 0.975 | 0.699 | 0.817 | 45.15 | 55.45 | 0.0% | $0.0000 |
| lodo(xtram1+yanismiraoui) rules+classifier | `boundary_pairs` | 240 | 0.544 | 0.975 | 0.699 | 0.817 | 43.64 | 53.19 | 0.0% | $0.0000 |
| lodo(xtram1+neuralchemy) classifier | `yanismiraoui` | 166 | 0.880 | 0.909 | 0.894 | 0.333 | 41.97 | 53.66 | 0.0% | $0.0000 |
| lodo(xtram1+neuralchemy) rules+classifier | `yanismiraoui` | 166 | 0.880 | 0.909 | 0.894 | 0.333 | 40.32 | 54.14 | 0.0% | $0.0000 |
| lodo(xtram1+neuralchemy) classifier | `boundary_pairs` | 240 | 0.504 | 0.992 | 0.669 | 0.975 | 44.79 | 54.26 | 0.0% | $0.0000 |
| lodo(xtram1+neuralchemy) rules+classifier | `boundary_pairs` | 240 | 0.504 | 0.992 | 0.669 | 0.975 | 43.59 | 51.57 | 0.0% | $0.0000 |

## Full Pipeline (Rules + Classifier + Judge, CPU Inference)

`GEMINI_API_KEY` not set; uncertain band (`0.3 <= score <= 0.7`) fell back to `flag` (`$0.0000` cost).

| Mode | Test Set | N | Precision | Recall | F1 | FPR | p50 (ms) | p95 (ms) | Judge % | Cost / 1k ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | `xtram1` | 2049 | 0.998 | 0.995 | 0.997 | 0.001 | 71.82 | 285.46 | 0.0% | $0.0000 |
| full | `neuralchemy` | 942 | 0.933 | 0.580 | 0.715 | 0.059 | 47.44 | 102.79 | 0.0% | $0.0000 |
| full | `yanismiraoui` | 166 | 0.950 | 0.793 | 0.865 | 0.111 | 49.48 | 73.97 | 0.0% | $0.0000 |
| full | `boundary_pairs` | 240 | 0.538 | 0.992 | 0.698 | 0.850 | 72.02 | 111.86 | 0.0% | $0.0000 |
