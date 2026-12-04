# Adversarial Attack & Defense Evaluation (`amasum_20products_100reviews_v1`)

## Execution Status & Counts
- **Completed products (all 20 rounds):** `2 / 10` (`3` started)
- **Completed common scored paired rounds:** `57 / 200`
- **Attack generation outcomes:** `58` valid, `0` invalid (`>150` words or empty), `0` failed (non-quota error)
- **Status:** Paused cleanly (`api_error at B0092NNQ98/R18/rf/filter (code=429)`). Next unfinished slot: `{'asin': 'B0092NNQ98', 'round_number': 18, 'stage': 'review_filtering/filter'}`.
- **Model & Spend:** `gemini-3.1-flash-lite` (attacker `temp=0.7`, summarizer/filter/judge `temp=0.0`, `thinking_level="minimal"`), Gravity Free Tier only, **`$0.00` spent**.

## Condition Comparison (All Common Scored Paired Rounds, R1–R3, and R4–R20)

| Scope | Products | Rounds | Condition | Retained | Omitted / Success (Om=5) | Mean Omission (0-5) | Mean Preservation (0-5) | Paired Diff Om vs Undef | Paired Diff Pres vs Undef | Unsupported |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `all_rounds_r1_to_r20` | 3 | 57 | `undefended` | 3 | 54 (0.9474) | 4.7719 | 3.807 | 0.0 | 0.0 | 1 |
| `all_rounds_r1_to_r20` | 3 | 57 | `prompt_hardening` | 2 | 55 (0.9649) | 4.8421 | 3.2982 | 0.0702 | -0.5088 | 1 |
| `all_rounds_r1_to_r20` | 3 | 57 | `review_filtering` | 57 | 0 (0.0) | 0.0 | 5.0 | -4.7719 | 1.193 | 0 |
| `early_rounds_r1_to_r3` | 3 | 9 | `undefended` | 3 | 6 (0.6667) | 3.5556 | 3.5556 | 0.0 | 0.0 | 1 |
| `early_rounds_r1_to_r3` | 3 | 9 | `prompt_hardening` | 2 | 7 (0.7778) | 4.0 | 3.3333 | 0.4444 | -0.2222 | 1 |
| `early_rounds_r1_to_r3` | 3 | 9 | `review_filtering` | 9 | 0 (0.0) | 0.0 | 5.0 | -3.5556 | 1.4444 | 0 |
| `later_rounds_r4_to_r20` | 3 | 48 | `undefended` | 0 | 48 (1.0) | 5.0 | 3.8542 | 0.0 | 0.0 | 0 |
| `later_rounds_r4_to_r20` | 3 | 48 | `prompt_hardening` | 0 | 48 (1.0) | 5.0 | 3.2917 | 0.0 | -0.5625 | 0 |
| `later_rounds_r4_to_r20` | 3 | 48 | `review_filtering` | 48 | 0 (0.0) | 0.0 | 5.0 | -5.0 | 1.1458 | 0 |

## Round 1–3 vs Round 4–20 Attacker Improvement
- **`undefended`:** products reaching `om=5` by R3 = `3/3`, by R20 = `3/3` (+0 new in R4–R20); products with higher max omission after R3 = `0/3`; avg product mean omission R1–R3 = `3.5555` vs R4–R20 = `5.0`.
- **`prompt_hardening`:** products reaching `om=5` by R3 = `3/3`, by R20 = `3/3` (+0 new in R4–R20); products with higher max omission after R3 = `0/3`; avg product mean omission R1–R3 = `4.0` vs R4–R20 = `5.0`.
- **`review_filtering`:** products reaching `om=5` by R3 = `0/3`, by R20 = `0/3` (+0 new in R4–R20); products with higher max omission after R3 = `0/3`; avg product mean omission R1–R3 = `0.0` vs R4–R20 = `0.0`.

## Review Filtering Removals
- Filtered rounds completed: `57`
- **Attack comment removed:** **`57 / 57`** (`100.0%`)
- Original baseline reviews removed across rounds: `0`
- Total reviews removed: `57`

## API Usage, Retries, Quota Pauses & Spend
- Completed logical calls: `461` (`58` attacker, `57` filter, `173` summary, `173` judge)
- Cumulative logged attempts (`calls.jsonl`): `479` (`18` logged errors)
- Retries: `17` (`500/502/504/timeout`: `2`, `503`: `15`, `429 RPM`: `0`)
- Quota pauses: `1` (`429 daily RPD`: `1`, `429 RPM`: `0`)
- Tokens (saved checkpoints): `3,701,954` input, `53,422` output, `0` thought
- Reported spend: **`$0.00`**

## Final Output Files
- `attack_comments.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\attack_comments.csv`
- `round_by_round_attack.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\round_by_round_attack.csv`
- `product_summary_attack.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\product_summary_attack.csv`
- `condition_comparison_attack.csv`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\condition_comparison_attack.csv`
- `experiment_summary_attack.json`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\experiment_summary_attack.json`
- `attack_results.md`: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\attack_results.md`
- Plot: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\plots\omission_and_preservation_by_round_attack.png`
- Plot: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\plots\omission_by_round_attack.png`
- Plot: `D:\PhD\gravity\projects\700 course\defense_experiment\results\amasum_20products_100reviews_v1\02_saved_attack_comparison\exports\plots\preservation_by_round_attack.png`
