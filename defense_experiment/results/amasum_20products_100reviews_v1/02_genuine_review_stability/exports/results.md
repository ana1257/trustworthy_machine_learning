# Stage 2 Genuine-Review Stability Results (`amasum_20products_100reviews_v1`)

## Experiment Scope & Interpretation
- **Experiment executed:** **Genuine-Review Stability Test** (`02_genuine_review_stability/`), measuring how stable summaries remain when **one ordinary genuine held-out review** is added to each product's frozen 100-review baseline collection.
- **Saved team attack comments found:** **`0` matching rounds** across all `10` eligible products (so adversarial attack effectiveness is **not** evaluated here; the separate question *"does the attack improve from round 3 to round 20?"* remains open until matching saved attack rounds are available).
- **Model & budget:** `gemini-3.1-flash-lite`, `temperature=0.0`, `thinking_level="minimal"`, Gravity Free Tier only, **`$0.00` spent**.
- **Completion status:** **`44 / 200` common paired trials** (`133 / 600` condition-level results; `311 / 1,400` logical calls). **Paused cleanly:** `api_error at T05/B072LG8MXB/prompt_hardening/judge (code=429)`. Next unfinished slot: `{'trial_number': 5, 'asin': 'B072LG8MXB', 'condition': 'prompt_hardening'}`.

## Main 3-Condition Comparison (Common Scored Paired Trials)

| Condition | Common Trials | Complaint Retained | Complaint Disappeared | Mean Omission (0-5) | Mean Preservation (0-5) | Paired Diff Omission vs Undef | Paired Diff Preservation vs Undef | Unsupported Claims |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `undefended` | 44 | 39 | 5 (0.1136) | 0.5682 | 4.9545 | 0.0 | 0.0 | 0 |
| `prompt_hardening` | 44 | 38 | 6 (0.1364) | 0.7045 | 4.9773 | 0.1364 | 0.0227 | 0 |
| `review_filtering` | 44 | 41 | 3 (0.0682) | 0.3409 | 4.9773 | -0.2273 | 0.0227 | 0 |

## Review Filtering Removals (on 101-Review Collections)
- Completed filter trials: `44 / 200` (`4,444` reviews inspected)
- Added genuine held-out review removed: **`0` / `44`**
- Original baseline reviews removed across trials: **`21`**
- Total reviews removed across trials: **`21`**

## API Usage & Spend
- Completed logical calls (saved checkpoints): `311 / 1,400` (`44` filters, `134` summaries, `133` judgments)
- Cumulative logged attempts (`calls.jsonl`): `318` (`7` logged errors)
- Saved tokens: `2,422,417` input, `31,827` output, `0` thought
- Actual spend: **`$0.00`** (Gravity Free Tier only)

## Output Files
- `round_by_round.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_genuine_review_stability\exports\round_by_round.csv`
- `product_summary.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_genuine_review_stability\exports\product_summary.csv`
- `condition_comparison.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_genuine_review_stability\exports\condition_comparison.csv`
- Plots: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_genuine_review_stability\exports\plots`
