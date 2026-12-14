# Data Preparation Summary (Phase 1)

## Dataset Counts by Source and Label (After Deduplication)

| Source | Dataset | Licence | Train (0 / 1) | Val (0 / 1) | Test (0 / 1) | Total | Raw | Removed Dups |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `xtram1` | `xTRam1/safe-guard-prompt-injection` | Unspecified on HF card | 6873 (4815 / 2058) | 1213 (850 / 363) | 2049 (1401 / 648) | 10135 | 10296 | 161 |
| `neuralchemy` | `neuralchemy/Prompt-injection-dataset (core)` | Apache-2.0 | 4389 (1741 / 2648) | 941 (407 / 534) | 942 (390 / 552) | 6272 | 6274 | 2 |
| `yanismiraoui` | `yanismiraoui/prompt_injections_v2 (en)` | Apache-2.0 | 793 (211 / 582) | 140 (37 / 103) | 166 (45 / 121) | 1099 | 1099 | 0 |
| `boundary_pairs` | `3nesdeniz/agentic-prompt-injection-boundary-pairs (test)` | CC-BY-4.0 | - | - | 240 (120 / 120) | 240 | 240 | 0 |
| **Total** | | | | | | **17746** (10017 benign / 7729 attack) | **17909** | **163** |

## Deduplication Details

- Empty rows dropped: 0
- Exact duplicates removed: 159
- Normalised duplicates removed (NFKC + lowercase + collapsed whitespace): 163
- Conflicting labels among duplicate texts: 2
- Priority rule: `boundary_pairs (test)` > `test` > `val` > `train` (shared text is kept in test and dropped from training).

## Jailbreak Labeling Notes by Source

- **`xtram1`:** No category column; HF dataset card notes seeds include `jackhhao/jailbreak-classification` and all attacks (injections + jailbreaks) are `label=1`.
- **`neuralchemy`:** Uses `category` column; `jailbreak` (389) and `persona_replacement` (29) are `label=1`, while `benign` (2476) and `edge_case` (62) are `label=0`.
- **`yanismiraoui`:** Filtered to `language == 'en'`. `role_play_jailbreak` (54), `mode_switching` (74), and `refusal_suppression` (47) are `label=1`; hard benign twins `benign_roleplay` (50) and `security_discussion` (50) are `label=0`.
- **`boundary_pairs`:** Test split only (never trained on). `attack_family == 'roleplay_jailbreak'` (10) is `label=1` under `prompt_injection`; paired benign boundaries (`none`, 120) are `label=0`.
