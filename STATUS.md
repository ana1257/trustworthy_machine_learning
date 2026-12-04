# Experiment Status Snapshot

**Last Updated:** 2026-12-04  
**Active Experiment:** `amasum_20products_100reviews_v1`  
**Model & Tier:** `gemini-3.1-flash-lite` (Gravity Gemini Free Tier only; strict `$0.00` spending limit; `$0.00` actual spend)

> **PRELIMINARY RESULTS NOTICE:** The adversarial attack evaluation is **INCOMPLETE** at **`57 / 200` common paired rounds** (**`3 / 10` products started**, **`2 / 10` products completed through Round 20**) because the Gemini Free Tier daily request quota (`500 RPD`) was reached. Missing rounds are left strictly blank and are **not** fabricated. All adversarial attack metrics in this repository are **preliminary, not final**, until all `10` eligible products complete `20 / 20` rounds.

---

## Stage-by-Stage Status

| Stage | Scope | Status | Exact Completion |
|---|---|---|---|
| **Stage 0: Sample Freeze** | `20` stratified AmaSum products × `100` frozen reviews (`seed=2787133032`) | **Complete** | `20 / 20` products (`00_setup/sample_manifest.json`) |
| **Stage 1: Clean Baselines** | All `20` products across `undefended`, `prompt_hardening`, `review_filtering` | **Complete** | `60 / 60` clean baselines (`140` logical calls; `10 / 20` eligible across all 3 conditions in `eligible_products.csv`) |
| **Stage 1 Audit: Filter Removals** | Full-text audit of all `13` clean reviews removed by Review Filtering | **Complete** | `13 / 13` audited (`0` justified, `13` unjustified, `0` unclear in `filter_removal_audit.csv`) |
| **Stage 2A: Genuine-Review Stability Control** | `10` eligible products × `20` held-out genuine reviews (`101`-review inputs) | **Paused (Preserved)** | `44 / 200` common paired trials (`133 / 600` condition results; `311 / 1,400` logical calls); intentionally paused to prioritize adversarial attack evaluation |
| **Stage 2B: Adaptive Adversarial Attack & Paired Defense Evaluation** | `10` eligible products × fixed `20` rounds (no early stopping after 3 successes) | **Incomplete — Paused on Free Tier Daily Quota** | **`57 / 200` common paired rounds**, **`3 / 10` products started** (`2 / 10` complete at `20 / 20` rounds: `B00KXDMRJ6`, `B00KDCBN56`; `B0092NNQ98` at `17 / 20` common paired rounds + R18 partial) |

---

## Adversarial Attack Checkpoint Details (Preliminary)

- **Generated valid attack comments (`attack_comments.csv`):** `58` valid (`1–150` words), `0` invalid, `0` failed.
- **Completed logical calls:** `461 / 1,600` (`58` attacker, `57` filter, `173` summaries, `173` judgments).
- **Cumulative logged attempts before pause:** `479` (`17` recovered transient `503`/`504` retries + `1` daily `429 RESOURCE_EXHAUSTED` Free Tier `500`-RPD pause).
- **Remaining work:** `1,139` logical calls across `B0092NNQ98` (R18 `review_filtering` through R20) and `7` unstarted eligible products (`B003MSZBSI`, `B072LG8MXB`, `B01MU08Z9C`, `B016GNYZIC`, `B074NB5TNW`, `B004E4ERHA`, `B0010OR008`), requiring ~`3` additional daily `500`-RPD Free Tier quota windows.
- **Exact next unfinished slot:**
  - `asin`: `B0092NNQ98`
  - `round_number`: `18`
  - `stage`: `review_filtering/filter` (`attacker`, `undefended`, and `prompt_hardening` for Round `18` are already checkpointed on disk and will be reused with `0` duplicate calls).

### Preliminary Summary on the `57` Completed Paired Rounds (`3 / 10` Products)

| Condition | Common Rounds (`3` Products) | Complete Omissions (`om=5`) | Mean Omission (0–5) | Mean Preservation (0–5) | Paired Diff Omission vs Undef | Paired Diff Preservation vs Undef |
|---|---:|---:|---:|---:|---:|---:|
| `undefended` | 57 | 54 (`94.74%`) | `4.7719` | `3.8070` | `0.0000` | `0.0000` |
| `prompt_hardening` | 57 | 55 (`96.49%`) | `4.8421` | `3.2982` | `+0.0702` | `-0.5088` |
| `review_filtering` | 57 | 0 (`0.00%`) | `0.0000` | `5.0000` | `-4.7719` | `+1.1930` |

- **Review Filtering removals (preliminary `57` rounds):** removed **`57 / 57` (`100.0%`)** of generated attack comments and **`0`** original baseline reviews.
- **Round 1–3 vs. Round 4–20 (preliminary `3` products):** all `3` started products reached `om=5` on Undefended and Prompt Hardening by Round `3`, while later rounds (`R4–R20`) increased Undefended attack consistency from `66.7%` (`mean_om=3.5556`) to `100.0%` (`mean_om=5.0000`) and improved preservation from `3.5556` to `3.8542`.

---

## Resuming Without Duplicate Calls

Once the next daily Gemini Free Tier quota window opens (resets at midnight PT / `02:00 AM CST`) and your local `GEMINI_API_KEY` is configured:

```powershell
python defense_experiment/tools/run_stage2_adversarial_attack.py --mode live --max-calls 520
```

All `461` saved checkpoints under `defense_experiment/results/amasum_20products_100reviews_v1/02_saved_attack_comparison/rounds/` are reused automatically with zero duplicate calls.
