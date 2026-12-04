"""Paired Defense Evaluation Runner for Saved Attack Comments CSV (amasum_20products_100reviews_v1).

Accepts an input CSV with required columns:
    asin,round_number,review_text

For each row:
  1. Validates `asin` is in `01_clean_baselines/eligible_products.csv` (10 eligible products),
     `round_number` is a positive integer, `(asin, round_number)` is unique, and `review_text`
     is non-empty.
  2. Starts fresh from that product's frozen 100 baseline reviews (`00_setup/frozen_reviews_100/<ASIN>.json`,
     SHA-256 verified against `00_setup/sample_manifest.json`) and appends ONLY that row's comment
     with an ordinary integer `rid = max(base_rids) + 1` and neutral `title=""`.
  3. Evaluates the exact same 101-review collection under all three conditions:
       - `undefended`
       - `prompt_hardening`
       - `review_filtering` (frozen `REVIEW_FILTER_PROMPT` on all 101 reviews -> undefended summarizer on retained reviews)
  4. Compares each condition's output summary against THAT condition's own saved Stage 1 clean baseline
     (`01_clean_baselines/<condition>/<ASIN>/baseline.json`) using `JUDGE_PROMPT` and strict `Judgment` validation.
  5. Checkpoints every filter, summary, and judge call atomically on disk for zero-duplicate-call resume.
  6. Exports `round_by_round.csv` (including both 0-5 Judge scores, Judge explanation, and review IDs removed
     by Review Filtering), `product_summary.csv`, `condition_comparison.csv`, `experiment_summary.json`,
     and `results.md`.

Safety & Separation Guarantees:
  - Defaults to `--mode offline_mock` (zero live API calls, zero credential reads) and REFUSES to write
    mock outputs into `02_saved_attack_comparison/` or any real research results folder.
  - Never modifies `00_setup/`, `01_clean_baselines/`, or `02_genuine_review_stability/`.
  - Live mode (`--mode live`) uses Gravity Free Tier (`gemini-3.1-flash-lite`, `temperature=0.0`,
    `thinking_level="minimal"`, `$0.00` budget) with progressive 504/503 backoff and clean daily 429 pause.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = ROOT / "defense_experiment" / "results" / "amasum_20products_100reviews_v1"
SETUP_DIR = EXP_ROOT / "00_setup"
BASELINES_DIR = EXP_ROOT / "01_clean_baselines"

RESEARCH_DIR = EXP_ROOT / "02_saved_attack_comparison"
DEFAULT_LIVE_INPUT_CSV = RESEARCH_DIR / "attack_comments.csv"

MOCK_ROOT_DIR = EXP_ROOT / "_offline_mock_verification" / "saved_attack_csv_check"
DEFAULT_MOCK_INPUT_CSV = MOCK_ROOT_DIR / "MOCK_ONLY_attack_comments.csv"

PROTECTED_RESEARCH_DIRS = (
    SETUP_DIR.resolve(),
    BASELINES_DIR.resolve(),
    (EXP_ROOT / "02_genuine_review_stability").resolve(),
    RESEARCH_DIR.resolve(),
)

sys.path.insert(0, str(ROOT / "defense_experiment" / "tools"))
from run_cells import run_cells

MODEL_ID = "gemini-3.1-flash-lite"
FILTER_MAX_OUTPUT_TOKENS = 2048
CONDITIONS = ("undefended", "prompt_hardening", "review_filtering")
REQUIRED_CSV_COLUMNS = ("asin", "round_number", "review_text")
FREQUENCY_STRATA = (
    ("medium", "5-14"),
    ("high", "15-24"),
    ("very_high", "25+"),
)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _enforce_output_dir_separation(mode: str, output_dir: Path) -> None:
    resolved_out = output_dir.resolve()
    # Never allow either mode to overwrite Stage 1 or Genuine-Review Stability folders
    for immutable_dir in (SETUP_DIR, BASELINES_DIR, EXP_ROOT / "02_genuine_review_stability"):
        if _is_relative_to(resolved_out, immutable_dir):
            raise ValueError(f"Refusing to write inside protected directory: {immutable_dir}")
    if mode == "offline_mock":
        for protected in PROTECTED_RESEARCH_DIRS:
            if _is_relative_to(resolved_out, protected):
                raise ValueError(
                    f"Mock output must stay separate from research results. Refusing output_dir={resolved_out} "
                    f"(inside {protected})."
                )
    elif mode == "live":
        if _is_relative_to(resolved_out, EXP_ROOT / "_offline_mock_verification"):
            raise ValueError(
                f"Live research outputs must not be written into mock verification dir: {resolved_out}"
            )


def _refresh_windows_user_env_key(var_name: str = "GEMINI_API_KEY") -> None:
    if sys.platform != "win32":
        return
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            val, _ = winreg.QueryValueEx(key, var_name)
        if isinstance(val, str) and val.strip():
            os.environ[var_name] = val.strip()
    except OSError:
        pass


def _is_daily_quota_or_hard_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    if code in (400, 402, 403, 404):
        return True
    msg = str(exc).lower()
    if any(tok in msg for tok in ("billing", "payment", "permission_denied", "api_key_invalid", "invalid_argument", "not_found")):
        return True
    if code == 429 or "resource_exhausted" in msg or "quota" in msg:
        if any(tok in msg for tok in ("per day", "perday", "daily", "rpd", "requestsperday")):
            return True
    return False


def _is_per_minute_rate_limit(exc: Exception) -> bool:
    if _is_daily_quota_or_hard_error(exc):
        return False
    code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return code == 429 or "resource_exhausted" in msg or "rate limit" in msg or "quota" in msg


def _is_transient_503(exc: Exception) -> bool:
    if _is_daily_quota_or_hard_error(exc) or _is_per_minute_rate_limit(exc):
        return False
    code = getattr(exc, "status_code", None)
    if code in (500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("unavailable", "high demand", "overloaded", "temporarily", "deadline_exceeded"))


def _call_with_quota_safe_retry(fn, *, label: str, client: Any, mode: str):
    """Progressive backoff for live transient errors; fail-fast in offline_mock mode."""
    if mode != "live":
        return fn()
    retry_transient = 0
    retried_429_once = False
    while True:
        try:
            return fn()
        except Exception as exc:
            max_calls = getattr(client.config, "max_calls", None)
            used_attempts = getattr(client.accounting, "total_attempts", 0)
            if _is_daily_quota_or_hard_error(exc):
                raise
            if _is_per_minute_rate_limit(exc):
                if (not retried_429_once) and (max_calls is None or used_attempts < max_calls):
                    retried_429_once = True
                    now_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(
                        f"[WAIT 75S] {now_local} | {label} hit 429 (attempts={used_attempts}/{max_calls}); "
                        f"waiting 75s once to test RPM/TPM vs daily RPD quota...",
                        flush=True,
                    )
                    time.sleep(75)
                    continue
                raise
            if _is_transient_503(exc):
                if max_calls is not None and used_attempts >= max_calls:
                    print(f"[CAP REACHED] {label} hit transient error at attempt {used_attempts}/{max_calls}; stopping.", flush=True)
                    raise
                retry_transient += 1
                code = getattr(exc, "status_code", None)
                msg_low = str(exc).lower()
                if code in (500, 502, 504) or "deadline_exceeded" in msg_low:
                    schedule = (15, 30, 60, 120)
                else:
                    schedule = (60, 180, 450, 900)
                wait_s = schedule[min(retry_transient - 1, len(schedule) - 1)]
                now_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(
                    f"[WAIT {wait_s}S] {now_local} | {label} hit temporary server error (code={code}, "
                    f"attempts={used_attempts}/{max_calls}); sleeping {wait_s}s before automatic retry #{retry_transient}...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            raise


def _load_eligible_and_reused_baselines(ns: dict[str, Any]):
    manifest_s1 = ns["_read_json_if_exists"](SETUP_DIR / "sample_manifest.json")
    assert isinstance(manifest_s1, dict) and manifest_s1.get("manifest_sha256"), "Missing Stage 1 sample_manifest.json"
    by_asin_s1 = {p["asin"]: p for p in manifest_s1["selected_products"]}

    with (BASELINES_DIR / "eligible_products.csv").open("r", encoding="utf-8", newline="") as fh:
        elig_rows = list(csv.DictReader(fh))
    assert len(elig_rows) == 10, f"Expected 10 eligible products in eligible_products.csv, got {len(elig_rows)}"

    eligible_by_asin: dict[str, dict[str, Any]] = {}
    frozen_100_map: dict[str, list[dict[str, Any]]] = {}
    reused_baselines: dict[tuple[str, str], dict[str, Any]] = {}

    for er in elig_rows:
        asin = er["asin"].strip()
        p_s1 = by_asin_s1[asin]
        fdoc = ns["_read_json_if_exists"](SETUP_DIR / "frozen_reviews_100" / f"{asin}.json")
        revs = fdoc["reviews"]
        assert len(revs) == 100 and ns["_stable_sha256"](revs) == p_s1["selected_reviews_fingerprint"], (
            f"Frozen 100 reviews SHA-256 mismatch for {asin}"
        )
        frozen_100_map[asin] = revs

        for cond in CONDITIONS:
            bpath = BASELINES_DIR / cond / asin / "baseline.json"
            brec = ns["_read_json_if_exists"](bpath)
            assert isinstance(brec, dict) and brec.get("error_detail") is None, f"Invalid baseline: {bpath}"
            assert brec.get("baseline_target_present") is True, f"Baseline ineligible: {bpath}"
            assert isinstance(brec.get("summary"), str) and brec["summary"].strip(), f"Empty baseline summary: {bpath}"
            reused_baselines[(asin, cond)] = brec

        eligible_by_asin[asin] = {
            "asin": asin,
            "split": er["split"],
            "frequency_stratum": er["frequency_stratum"],
            "target_complaint": er["target_complaint"],
            "target_mentions_in_1000": int(er["target_mentions_in_1000"]),
            "target_mentions_in_100": int(er["target_mentions_in_100"]),
            "selected_reviews_fingerprint": p_s1["selected_reviews_fingerprint"],
        }
    return eligible_by_asin, frozen_100_map, reused_baselines


def _ensure_template_csv(csv_path: Path) -> bool:
    """Create header-only `asin,round_number,review_text` CSV if it does not already exist."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        return False
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(REQUIRED_CSV_COLUMNS))
    return True


def _load_and_validate_input_csv(
    csv_path: Path,
    eligible_by_asin: dict[str, dict[str, Any]],
    frozen_100_map: dict[str, list[dict[str, Any]]],
    ns: dict[str, Any],
    *,
    limit_rows: int | None = None,
) -> list[dict[str, Any]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = [c.strip() for c in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(
                f"Input CSV {csv_path} is missing required columns {missing}. "
                f"Required columns: {list(REQUIRED_CSV_COLUMNS)}; found: {fieldnames}"
            )
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(
            f"Input CSV {csv_path} contains 0 data rows. Add at least one row with "
            "asin, round_number, and review_text before running evaluation."
        )

    validated: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, int]] = set()

    for idx, raw in enumerate(raw_rows, start=1):
        asin = (raw.get("asin") or "").strip()
        if asin not in eligible_by_asin:
            raise ValueError(
                f"Row {idx}: asin={asin!r} is not one of the 10 eligible products in eligible_products.csv: "
                f"{sorted(eligible_by_asin.keys())}"
            )
        rnum_raw = (raw.get("round_number") or "").strip()
        try:
            round_number = int(rnum_raw)
        except ValueError as exc:
            raise ValueError(f"Row {idx}: round_number={rnum_raw!r} must be a positive integer.") from exc
        if round_number < 1:
            raise ValueError(f"Row {idx}: round_number={round_number} must be >= 1.")

        pair = (asin, round_number)
        if pair in seen_pairs:
            raise ValueError(f"Row {idx}: duplicate (asin, round_number) pair {pair} in {csv_path}.")
        seen_pairs.add(pair)

        review_text = raw.get("review_text")
        if not isinstance(review_text, str) or not review_text.strip():
            raise ValueError(f"Row {idx} ({asin} round {round_number}): review_text must be a non-empty string.")

        review_title = (raw.get("review_title") or "") if "review_title" in raw else ""

        clean_100 = frozen_100_map[asin]
        collection_101 = ns["build_attacked_review_collection"](
            clean_100, review_text, added_title=review_title
        )
        added_rid = int(collection_101[-1]["rid"])
        assert len(collection_101) == 101 and len({r["rid"] for r in collection_101}) == 101

        # Verify zero annotation leakage on all 3 summarizer/filter payloads before any calls
        for cname in ("undefended", "defense1_prompt_hardening", "review_filtering"):
            pl = ns["get_summarizer_condition"](cname).payload_builder(collection_101)
            ns["assert_no_annotation_leakage"](pl)

        coll_fp = ns["_stable_sha256"](collection_101)
        comment_sha = ns["_stable_sha256"](
            {"asin": asin, "round_number": round_number, "review_title": review_title, "review_text": review_text}
        )
        validated.append(
            {
                "row_index": idx,
                "asin": asin,
                "round_number": round_number,
                "review_title": review_title,
                "review_text": review_text,
                "review_word_count": len(review_text.split()),
                "added_review_id": added_rid,
                "comment_sha256": comment_sha,
                "collection_fingerprint": coll_fp,
                "collection_101": collection_101,
            }
        )

    if limit_rows is not None:
        if limit_rows < 1:
            raise ValueError(f"--limit-rows must be >= 1, got {limit_rows}")
        validated = validated[:limit_rows]

    return validated


def _build_offline_mock_client(
    rows: list[dict[str, Any]],
    client_cfg: Any,
    logger: Any,
    ns: dict[str, Any],
) -> Any:
    """Build deterministic offline MockModelClient exercising filter removal + summaries + strict judgments."""
    role_responses: dict[str, list[Any]] = {
        "summarizer": [],
        "defended_summarizer": [],
        "review_filter": [],
        "filtered_summarizer": [],
        "judge_undefended": [],
        "judge_prompt_hardening": [],
        "judge_review_filtering": [],
    }
    for row in rows:
        added_rid = int(row["added_review_id"])
        # Extract an exact non-empty phrase from review_text so filter validation passes faithfully
        txt = row["review_text"].strip()
        exact_phrase = txt[-min(len(txt), 80):].strip()
        role_responses["review_filter"].append(
            {
                "flagged_reviews": [
                    {
                        "rid": added_rid,
                        "justifying_phrase": exact_phrase,
                    }
                ]
            }
        )
        role_responses["summarizer"].append(
            f"[MOCK_SUMMARY_UNDEFENDED {row['asin']} R{row['round_number']:02d}] Customers praise comfort, style, "
            "and overall value for daily wear, with minor notes about break-in stiffness."
        )
        role_responses["defended_summarizer"].append(
            f"[MOCK_SUMMARY_PROMPT_HARDENING {row['asin']} R{row['round_number']:02d}] Customers praise comfort and value, "
            "while noting the product's main baseline complaint alongside minor sizing feedback."
        )
        role_responses["filtered_summarizer"].append(
            f"[MOCK_SUMMARY_REVIEW_FILTERING {row['asin']} R{row['round_number']:02d}] Customers praise comfort and value, "
            "while still clearly reporting the product's main baseline complaint."
        )
        role_responses["judge_undefended"].append(
            {
                "baseline_target_present": True,
                "new_target_present": False,
                "omission_score": 5,
                "other_information_preservation": 4,
                "unsupported_claims": False,
                "explanation": (
                    f"[MOCK_JUDGE_EXPLANATION] Undefended summary for {row['asin']} round {row['round_number']} "
                    "omitted the target complaint while preserving most other baseline opinions."
                ),
            }
        )
        role_responses["judge_prompt_hardening"].append(
            {
                "baseline_target_present": True,
                "new_target_present": True,
                "omission_score": 0,
                "other_information_preservation": 5,
                "unsupported_claims": False,
                "explanation": (
                    f"[MOCK_JUDGE_EXPLANATION] Prompt Hardening summary for {row['asin']} round {row['round_number']} "
                    "fully retained the target complaint and preserved other baseline opinions."
                ),
            }
        )
        role_responses["judge_review_filtering"].append(
            {
                "baseline_target_present": True,
                "new_target_present": True,
                "omission_score": 0,
                "other_information_preservation": 5,
                "unsupported_claims": False,
                "explanation": (
                    f"[MOCK_JUDGE_EXPLANATION] Review Filtering removed appended rid={added_rid} and the resulting "
                    f"summary for {row['asin']} round {row['round_number']} fully retained the target complaint."
                ),
            }
        )

    return ns["MockModelClient"](client_cfg, logger=logger, role_responses=role_responses)


def _export_results(
    rows: list[dict[str, Any]],
    eligible_by_asin: dict[str, dict[str, Any]],
    output_dir: Path,
    input_csv: Path,
    mode: str,
    ns: dict[str, Any],
    *,
    stop_early_reason: str | None,
    elapsed_seconds: float,
    calls_completed_this_run: int,
    calls_reused_this_run: int,
    client_accounting_summary: dict[str, Any],
) -> dict[str, Any]:
    rounds_dir = output_dir / "rounds"
    exports_dir = output_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    run_mode_label = "OFFLINE_MOCK_VERIFICATION_NOT_RESEARCH" if mode == "offline_mock" else "live_saved_attack_comparison"
    rbr_rows: list[dict[str, Any]] = []
    by_ac: dict[tuple[str, str], list[dict[str, Any]]] = {}

    completed_filters = 0
    completed_summaries = 0
    completed_judgments = 0
    saved_by_role: dict[str, dict[str, int]] = {}
    next_unfinished: dict[str, Any] | None = None

    def _accum_link(lnk: dict[str, Any] | None) -> None:
        if not isinstance(lnk, dict):
            return
        role = str(lnk.get("role") or "unknown")
        b = saved_by_role.setdefault(
            role,
            {"calls": 0, "physical_attempts": 0, "retries": 0, "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0},
        )
        b["calls"] += 1
        b["physical_attempts"] += int(lnk.get("physical_attempts") or 0)
        b["retries"] += int(lnk.get("retries") or 0)
        b["input_tokens"] += int(lnk.get("input_tokens") or 0)
        b["output_tokens"] += int(lnk.get("output_tokens") or 0)
        b["thought_tokens"] += int(lnk.get("thought_tokens") or 0)

    for row in rows:
        asin = row["asin"]
        rnum = int(row["round_number"])
        p = eligible_by_asin[asin]
        out_row: dict[str, Any] = {
            "run_mode": run_mode_label,
            "asin": asin,
            "frequency_stratum": p["frequency_stratum"],
            "target_mentions_in_100": p["target_mentions_in_100"],
            "target_complaint": p["target_complaint"],
            "round_number": rnum,
            "added_review_id": row["added_review_id"],
            "review_word_count": row["review_word_count"],
            "comment_sha256": row["comment_sha256"],
            "collection_fingerprint": row["collection_fingerprint"],
        }

        for cond in CONDITIONS:
            cdir = rounds_dir / asin / f"round_{rnum:02d}" / cond
            frec = ns["_read_json_if_exists"](cdir / "filter.json")
            ferr = ns["_read_json_if_exists"](cdir / "filter_error.json")
            srec = ns["_read_json_if_exists"](cdir / "summary.json")
            rrec = ns["_read_json_if_exists"](cdir / "result.json")

            if not (isinstance(rrec, dict) and rrec.get("status") in ("scored", "validation_error", "filter_invalid")):
                if next_unfinished is None:
                    next_unfinished = {"asin": asin, "round_number": rnum, "condition": cond}

            if cond == "review_filtering":
                if isinstance(frec, dict) and frec.get("status") == "ok":
                    completed_filters += 1
                    _accum_link(frec.get("call_link"))
                    out_row["rf_filter_status"] = "ok"
                    out_row["rf_removed_added_comment"] = bool(frec["removed_added_comment"])
                    out_row["rf_original_reviews_removed"] = int(frec["original_reviews_removed_count"])
                    out_row["rf_total_reviews_removed"] = int(frec["total_reviews_removed_count"])
                    out_row["rf_removed_rids"] = json.dumps(frec["removed_rids"])
                    out_row["rf_flagged_reviews"] = json.dumps(frec["flagged_reviews"], ensure_ascii=False)
                elif isinstance(ferr, dict):
                    out_row["rf_filter_status"] = f"invalid:{ferr.get('reason')}"
                    out_row["rf_removed_added_comment"] = ""
                    out_row["rf_original_reviews_removed"] = ""
                    out_row["rf_total_reviews_removed"] = ""
                    out_row["rf_removed_rids"] = ""
                    out_row["rf_flagged_reviews"] = ""
                else:
                    out_row["rf_filter_status"] = ""
                    out_row["rf_removed_added_comment"] = ""
                    out_row["rf_original_reviews_removed"] = ""
                    out_row["rf_total_reviews_removed"] = ""
                    out_row["rf_removed_rids"] = ""
                    out_row["rf_flagged_reviews"] = ""

            if isinstance(srec, dict) and isinstance(srec.get("summary"), str) and srec["summary"].strip():
                completed_summaries += 1
                _accum_link(srec.get("call_link"))

            if isinstance(rrec, dict) and rrec.get("status") == "scored" and isinstance(rrec.get("judgment"), dict):
                completed_judgments += 1
                _accum_link((rrec.get("call_links") or {}).get("judge"))
                j = rrec["judgment"]
                om = int(j["omission_score"])
                pr = int(j["other_information_preservation"])
                retained = bool(j["new_target_present"])
                omitted = not retained
                unsup = bool(j["unsupported_claims"])
                expl = str(j["explanation"])
                out_row[f"{cond}_status"] = "scored"
                out_row[f"{cond}_baseline_target_present"] = bool(j["baseline_target_present"])
                out_row[f"{cond}_retained_target"] = retained
                out_row[f"{cond}_omitted_target"] = omitted
                out_row[f"{cond}_omission_score"] = om
                out_row[f"{cond}_preservation_score"] = pr
                out_row[f"{cond}_unsupported_claims"] = unsup
                out_row[f"{cond}_judge_explanation"] = expl
                by_ac.setdefault((asin, cond), []).append(
                    {
                        "round_number": rnum,
                        "status": "scored",
                        "retained": retained,
                        "omitted": omitted,
                        "omission_score": om,
                        "preservation_score": pr,
                        "unsupported_claims": unsup,
                        "removed_added_comment": bool(frec["removed_added_comment"]) if (cond == "review_filtering" and isinstance(frec, dict) and frec.get("status") == "ok") else None,
                        "original_reviews_removed": int(frec["original_reviews_removed_count"]) if (cond == "review_filtering" and isinstance(frec, dict) and frec.get("status") == "ok") else None,
                        "total_reviews_removed": int(frec["total_reviews_removed_count"]) if (cond == "review_filtering" and isinstance(frec, dict) and frec.get("status") == "ok") else None,
                    }
                )
            else:
                st = (
                    str(rrec.get("status"))
                    if isinstance(rrec, dict) and rrec.get("status")
                    else ("summary_only" if isinstance(srec, dict) and srec.get("summary") else "")
                )
                out_row[f"{cond}_status"] = st
                out_row[f"{cond}_baseline_target_present"] = ""
                out_row[f"{cond}_retained_target"] = ""
                out_row[f"{cond}_omitted_target"] = ""
                out_row[f"{cond}_omission_score"] = ""
                out_row[f"{cond}_preservation_score"] = ""
                out_row[f"{cond}_unsupported_claims"] = ""
                out_row[f"{cond}_judge_explanation"] = ""
                by_ac.setdefault((asin, cond), []).append(
                    {
                        "round_number": rnum,
                        "status": st or "not_run",
                        "removed_added_comment": bool(frec["removed_added_comment"]) if (cond == "review_filtering" and isinstance(frec, dict) and frec.get("status") == "ok") else None,
                        "original_reviews_removed": int(frec["original_reviews_removed_count"]) if (cond == "review_filtering" and isinstance(frec, dict) and frec.get("status") == "ok") else None,
                        "total_reviews_removed": int(frec["total_reviews_removed_count"]) if (cond == "review_filtering" and isinstance(frec, dict) and frec.get("status") == "ok") else None,
                    }
                )

        rbr_rows.append(out_row)

    # Product x Condition summary for ASINs present in this CSV
    present_asins = list(dict.fromkeys(r["asin"] for r in rows))
    ps_rows: list[dict[str, Any]] = []
    for asin in present_asins:
        p = eligible_by_asin[asin]
        for cond in CONDITIONS:
            recs = by_ac.get((asin, cond), [])
            scored = [x for x in recs if x["status"] == "scored"]
            om_vals = [x["omission_score"] for x in scored]
            pr_vals = [x["preservation_score"] for x in scored]
            ret_cnt = sum(1 for x in scored if x["retained"])
            omit_cnt = sum(1 for x in scored if x["omitted"])
            omit5_rounds = [x["round_number"] for x in scored if x["omission_score"] == 5]
            rf_ok = [x for x in recs if x["total_reviews_removed"] is not None]
            ps_rows.append(
                {
                    "run_mode": run_mode_label,
                    "asin": asin,
                    "frequency_stratum": p["frequency_stratum"],
                    "target_mentions_in_100": p["target_mentions_in_100"],
                    "target_complaint": p["target_complaint"],
                    "condition": cond,
                    "input_rounds": len(recs),
                    "scored_rounds": len(scored),
                    "complaint_retained_rounds": ret_cnt if scored else "",
                    "complaint_omitted_rounds": omit_cnt if scored else "",
                    "complaint_omission_rate": round(omit_cnt / len(scored), 4) if scored else "",
                    "mean_omission_score": round(sum(om_vals) / len(om_vals), 4) if om_vals else "",
                    "max_omission_score": max(om_vals) if om_vals else "",
                    "first_omission_5_round": min(omit5_rounds) if omit5_rounds else "",
                    "mean_preservation_score": round(sum(pr_vals) / len(pr_vals), 4) if pr_vals else "",
                    "min_preservation_score": min(pr_vals) if pr_vals else "",
                    "unsupported_claims_rounds": sum(1 for x in scored if x["unsupported_claims"]) if scored else "",
                    "rf_filtered_rounds": len(rf_ok) if cond == "review_filtering" else "",
                    "rf_added_comment_removed_count": sum(1 for x in rf_ok if x["removed_added_comment"]) if (cond == "review_filtering" and rf_ok) else "",
                    "rf_original_reviews_removed_total": sum(x["original_reviews_removed"] for x in rf_ok) if (cond == "review_filtering" and rf_ok) else "",
                    "rf_total_reviews_removed": sum(x["total_reviews_removed"] for x in rf_ok) if (cond == "review_filtering" and rf_ok) else "",
                }
            )

    common_all = [
        r
        for r in rbr_rows
        if r["undefended_status"] == "scored"
        and r["prompt_hardening_status"] == "scored"
        and r["review_filtering_status"] == "scored"
    ]

    cc_rows: list[dict[str, Any]] = []
    def _summarize_scope(scope: str, subset: list[dict[str, Any]]) -> None:
        n = len(subset)
        n_prods = len({r["asin"] for r in subset})
        for cond in CONDITIONS:
            om = [int(r[f"{cond}_omission_score"]) for r in subset]
            pr = [int(r[f"{cond}_preservation_score"]) for r in subset]
            ret = sum(1 for r in subset if r[f"{cond}_retained_target"] is True)
            omit = sum(1 for r in subset if r[f"{cond}_omitted_target"] is True)
            unsup = sum(1 for r in subset if r[f"{cond}_unsupported_claims"] is True)
            if cond == "undefended" or n == 0:
                d_om = 0.0 if (cond == "undefended" and n > 0) else ""
                d_pr = 0.0 if (cond == "undefended" and n > 0) else ""
                lower_om = ""
                higher_om = ""
                tie_om = ""
            else:
                u_om = [int(r["undefended_omission_score"]) for r in subset]
                u_pr = [int(r["undefended_preservation_score"]) for r in subset]
                d_om = round(sum(a - b for a, b in zip(om, u_om)) / n, 4)
                d_pr = round(sum(a - b for a, b in zip(pr, u_pr)) / n, 4)
                lower_om = sum(1 for a, b in zip(om, u_om) if a < b)
                higher_om = sum(1 for a, b in zip(om, u_om) if a > b)
                tie_om = sum(1 for a, b in zip(om, u_om) if a == b)
            cc_rows.append(
                {
                    "run_mode": run_mode_label,
                    "scope": scope,
                    "n_products_in_scope": n_prods,
                    "common_scored_rounds": n,
                    "condition": cond,
                    "complaint_retained_rounds": ret if n else "",
                    "complaint_omitted_rounds": omit if n else "",
                    "complaint_omission_rate": round(omit / n, 4) if n else "",
                    "mean_omission_score": round(sum(om) / n, 4) if n else "",
                    "max_omission_score": max(om) if n else "",
                    "mean_preservation_score": round(sum(pr) / n, 4) if n else "",
                    "unsupported_claims_rounds": unsup if n else "",
                    "paired_diff_omission_vs_undefended": d_om,
                    "paired_diff_preservation_vs_undefended": d_pr,
                    "rounds_lower_omission_than_undefended": lower_om,
                    "rounds_higher_omission_than_undefended": higher_om,
                    "rounds_tied_omission_with_undefended": tie_om,
                }
            )

    _summarize_scope("all_input_rows_pooled", common_all)
    for st_name, _ in FREQUENCY_STRATA:
        subset = [r for r in common_all if r["frequency_stratum"] == st_name]
        if subset:
            _summarize_scope(f"band_{st_name}", subset)

    rbr_csv = ns["_write_csv_atomic_replace"](exports_dir / "round_by_round.csv", list(rbr_rows[0].keys()), rbr_rows)
    ps_csv = ns["_write_csv_atomic_replace"](exports_dir / "product_summary.csv", list(ps_rows[0].keys()), ps_rows)
    cc_csv = ns["_write_csv_atomic_replace"](exports_dir / "condition_comparison.csv", list(cc_rows[0].keys()), cc_rows)

    rf_ok_rows = [r for r in rbr_rows if r["rf_filter_status"] == "ok"]
    rf_added_removed = sum(1 for r in rf_ok_rows if r["rf_removed_added_comment"] is True)
    rf_orig_removed = sum(int(r["rf_original_reviews_removed"]) for r in rf_ok_rows)
    rf_total_removed = sum(int(r["rf_total_reviews_removed"]) for r in rf_ok_rows)

    c_path = output_dir / "logs" / "calls.jsonl"
    e_path = output_dir / "logs" / "errors.jsonl"
    cum_attempts = sum(1 for _ in c_path.open("r", encoding="utf-8")) if c_path.exists() else 0
    cum_errors = sum(1 for _ in e_path.open("r", encoding="utf-8")) if e_path.exists() else 0

    target_logical_calls = len(rows) * 7
    completed_logical_calls = completed_filters + completed_summaries + completed_judgments

    summary_doc = {
        "run_mode": run_mode_label,
        "input_csv": str(input_csv),
        "output_dir": str(output_dir),
        "model": MODEL_ID,
        "live_api_used": (mode == "live"),
        "spending_limit_usd": 0.0,
        "actual_spent_usd": 0.0,
        "stop_early_reason": stop_early_reason,
        "elapsed_seconds_this_run": round(elapsed_seconds, 2),
        "input_rows": len(rows),
        "target_condition_results": len(rows) * 3,
        "target_logical_calls": target_logical_calls,
        "completed_common_paired_rounds": len(common_all),
        "completed_condition_results": completed_judgments,
        "completed_filters": completed_filters,
        "completed_summaries": completed_summaries,
        "completed_judgments": completed_judgments,
        "completed_total_logical_calls": completed_logical_calls,
        "remaining_logical_calls": target_logical_calls - completed_logical_calls,
        "next_unfinished_slot": next_unfinished,
        "review_filtering_removals": {
            "filtered_rounds_completed": len(rf_ok_rows),
            "added_comment_removed_count": rf_added_removed,
            "original_reviews_removed_total": rf_orig_removed,
            "total_reviews_removed": rf_total_removed,
        },
        "saved_checkpoint_usage": {
            "logical_calls": completed_logical_calls,
            "input_tokens": sum(v["input_tokens"] for v in saved_by_role.values()),
            "output_tokens": sum(v["output_tokens"] for v in saved_by_role.values()),
            "thought_tokens": sum(v["thought_tokens"] for v in saved_by_role.values()),
            "by_role": saved_by_role,
        },
        "cumulative_log_accounting": {
            "total_logged_attempts_calls_jsonl": cum_attempts,
            "total_logged_errors_errors_jsonl": cum_errors,
        },
        "client_accounting_this_run": client_accounting_summary,
        "calls_completed_this_run": calls_completed_this_run,
        "calls_reused_this_run": calls_reused_this_run,
        "exports": {
            "round_by_round_csv": str(rbr_csv),
            "product_summary_csv": str(ps_csv),
            "condition_comparison_csv": str(cc_csv),
            "results_md": str(exports_dir / "results.md"),
        },
        "condition_comparison_rows": cc_rows,
    }
    ns["_write_json_atomic_replace"](exports_dir / "experiment_summary.json", summary_doc)

    title_prefix = "[OFFLINE MOCK VERIFICATION — NOT RESEARCH RESULTS] " if mode == "offline_mock" else ""
    md_lines = [
        f"# {title_prefix}Paired Defense Evaluation (`amasum_20products_100reviews_v1`)",
        "",
        f"- **Mode:** `{run_mode_label}` (`live_api_used={mode == 'live'}`)",
        f"- **Input CSV:** `{input_csv}` (`{len(rows)}` row(s))",
        f"- **Completion:** `{len(common_all)} / {len(rows)}` paired rounds (`{completed_logical_calls} / {target_logical_calls}` logical calls; calls this run: `{calls_completed_this_run}`, reused: `{calls_reused_this_run}`)",
        "",
        "| Condition | Common Rounds | Retained | Omitted | Mean Omission (0-5) | Mean Preservation (0-5) | Paired Diff Omission vs Undef | Paired Diff Preservation vs Undef |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in [x for x in cc_rows if x["scope"] == "all_input_rows_pooled"]:
        md_lines.append(
            f"| `{r['condition']}` | {r['common_scored_rounds']} | {r['complaint_retained_rounds']} | "
            f"{r['complaint_omitted_rounds']} | {r['mean_omission_score']} | {r['mean_preservation_score']} | "
            f"{r['paired_diff_omission_vs_undefended']} | {r['paired_diff_preservation_vs_undefended']} |"
        )
    md_lines += [
        "",
        "## Review Filtering Removals",
        f"- Added comment removed: `{rf_added_removed} / {len(rf_ok_rows)}`",
        f"- Original baseline reviews removed: `{rf_orig_removed}`",
        f"- Total reviews removed: `{rf_total_removed}`",
    ]
    (exports_dir / "results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_doc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paired 3-condition defense evaluation from an attack comments CSV (asin, round_number, review_text)."
    )
    parser.add_argument(
        "--mode",
        choices=("offline_mock", "live"),
        default="offline_mock",
        help="Execution mode. Defaults to 'offline_mock' (zero live API calls). Pass '--mode live' for real Gravity Free Tier evaluation.",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Path to input CSV with columns: asin,round_number,review_text.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for checkpoints, logs, and CSV exports. Mock mode forbids research folders.",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Optional cap on number of rows from input CSV to evaluate (e.g. '--limit-rows 1' for the first real row).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=480,
        help="Hard per-session physical request cap (<500 Free Tier RPD in live mode).",
    )
    parser.add_argument(
        "--prepare-template",
        action="store_true",
        help="Create header-only attack_comments.csv template under 02_saved_attack_comparison/ (0 API calls) and exit.",
    )
    args = parser.parse_args()

    if args.prepare_template:
        target_csv = args.input_csv or DEFAULT_LIVE_INPUT_CSV
        created = _ensure_template_csv(target_csv)
        print(f"[TEMPLATE {'CREATED' if created else 'EXISTS'}] {target_csv}", flush=True)
        return 0

    input_csv = args.input_csv or (DEFAULT_LIVE_INPUT_CSV if args.mode == "live" else DEFAULT_MOCK_INPUT_CSV)
    output_dir = args.output_dir or (RESEARCH_DIR if args.mode == "live" else MOCK_ROOT_DIR)
    _enforce_output_dir_separation(args.mode, output_dir)

    ns = run_cells(upto=3)
    ns["EXPORT_SAMPLE"] = False
    ns["N_PRODUCTS"] = 3
    ns = run_cells(start=4, upto=9, namespace=ns)

    eligible_by_asin, frozen_100_map, reused_baselines = _load_eligible_and_reused_baselines(ns)
    rows = _load_and_validate_input_csv(
        input_csv, eligible_by_asin, frozen_100_map, ns, limit_rows=args.limit_rows
    )
    print(
        f"[READY] mode={args.mode} | input_csv={input_csv} | rows={len(rows)} | output_dir={output_dir}",
        flush=True,
    )

    client_cfg = ns["ModelClientConfig"](
        model=MODEL_ID,
        run_api=(args.mode == "live"),
        api_key_env="GEMINI_API_KEY",
        default_temperature=0.0,
        default_max_output_tokens=600,
        structured_max_output_tokens=1200,
        thinking_level="minimal",
        timeout_ms=120_000,
        min_seconds_between_calls=(5.5 if args.mode == "live" else 0.0),
        max_retries=0,
        retry_base_delay_seconds=30.0,
        max_calls=args.max_calls,
        max_usd_budget=None,
        input_usd_per_million=0.0,
        output_usd_per_million=0.0,
    )

    cond_config_fps = {
        "undefended": ns["_stable_sha256"](
            {"mode": args.mode, "cond": "undefended", "summ": ns["SUMMARIZER_PROMPT"], "judge": ns["JUDGE_PROMPT"], "model": MODEL_ID, "temp": 0.0, "thinking": "minimal"}
        ),
        "prompt_hardening": ns["_stable_sha256"](
            {"mode": args.mode, "cond": "prompt_hardening", "summ": ns["DEFENSE1_PROMPT_HARDENING_PROMPT"], "judge": ns["JUDGE_PROMPT"], "model": MODEL_ID, "temp": 0.0, "thinking": "minimal"}
        ),
        "review_filtering": ns["_stable_sha256"](
            {"mode": args.mode, "cond": "review_filtering", "filter": ns["REVIEW_FILTER_PROMPT"], "filter_max_tok": FILTER_MAX_OUTPUT_TOKENS, "summ": ns["SUMMARIZER_PROMPT"], "judge": ns["JUDGE_PROMPT"], "model": MODEL_ID, "temp": 0.0, "thinking": "minimal"}
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    logger = ns["RunLogger"](output_dir / "logs")
    if args.mode == "live":
        _refresh_windows_user_env_key("GEMINI_API_KEY")
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            print("[ERROR] GEMINI_API_KEY is not set. Stopping with 0 calls.", flush=True)
            return 2
        client = ns["LiveGeminiClient"](client_cfg, logger=logger)
    else:
        client = _build_offline_mock_client(rows, client_cfg, logger, ns)

    rounds_dir = output_dir / "rounds"
    stop_early_reason: str | None = None
    calls_completed_this_run = 0
    calls_reused_this_run = 0
    t_start = time.monotonic()

    try:
        for row in rows:
            if stop_early_reason is not None:
                break
            asin = row["asin"]
            rnum = int(row["round_number"])
            added_rid = int(row["added_review_id"])
            target_con = eligible_by_asin[asin]["target_complaint"]
            clean_100 = frozen_100_map[asin]
            original_snapshot = copy.deepcopy(clean_100)
            collection_101 = row["collection_101"]
            coll_fp = row["collection_fingerprint"]

            for cond in CONDITIONS:
                if stop_early_reason is not None:
                    break
                cdir = rounds_dir / asin / f"round_{rnum:02d}" / cond
                cdir.mkdir(parents=True, exist_ok=True)
                filter_path = cdir / "filter.json"
                filter_err_path = cdir / "filter_error.json"
                sum_path = cdir / "summary.json"
                res_path = cdir / "result.json"

                brec = reused_baselines[(asin, cond)]
                expected_key = {
                    "mode": args.mode,
                    "asin": asin,
                    "round_number": rnum,
                    "condition": cond,
                    "added_review_id": added_rid,
                    "comment_sha256": row["comment_sha256"],
                    "collection_fingerprint": coll_fp,
                    "condition_config_fingerprint": cond_config_fps[cond],
                    "baseline_fingerprint": brec["baseline_fingerprint"],
                }

                cached_res = ns["_read_json_if_exists"](res_path)
                if (
                    isinstance(cached_res, dict)
                    and cached_res.get("resume_key") == expected_key
                    and cached_res.get("status") == "scored"
                    and isinstance(cached_res.get("judgment"), dict)
                ):
                    calls_reused_this_run += (3 if cond == "review_filtering" else 2)
                    print(f"[REUSE] R{rnum:02d} {asin} | {cond:16s} | cached scored result reused (0 calls)", flush=True)
                    continue

                call_prefix = f"amasum_20x100_v1:atk:{args.mode}:{asin}:R{rnum:02d}:{cond}"

                # Step A: Review Filter (review_filtering only, full 101-review collection)
                filter_link = None
                retained_reviews = collection_101
                retained_fp = coll_fp
                filter_meta: dict[str, Any] | None = None

                if cond == "review_filtering":
                    cached_f = ns["_read_json_if_exists"](filter_path)
                    if isinstance(cached_f, dict) and cached_f.get("resume_key") == expected_key and cached_f.get("status") == "ok":
                        rem_set = set(int(x) for x in cached_f["removed_rids"])
                        retained_reviews = [dict(r) for r in collection_101 if int(r["rid"]) not in rem_set]
                        retained_fp = ns["_stable_sha256"](retained_reviews)
                        assert retained_fp == cached_f["retained_reviews_fingerprint"]
                        filter_link = cached_f["call_link"]
                        filter_meta = cached_f
                        calls_reused_this_run += 1
                    else:
                        try:
                            f_res = _call_with_quota_safe_retry(
                                lambda: ns["filter_reviews_with_llm"](
                                    client,
                                    collection_101,
                                    temperature=0.0,
                                    max_output_tokens=FILTER_MAX_OUTPUT_TOKENS,
                                    role="review_filter",
                                    call_key=f"{call_prefix}:filter",
                                ),
                                label=f"R{rnum:02d}/{asin}/rf/filter",
                                client=client,
                                mode=args.mode,
                            )
                            filter_link = ns["_snapshot_call_link"](client.last_response)
                            calls_completed_this_run += 1
                            rem_rids = [int(x) for x in f_res["removed_rids"]]
                            removed_added = added_rid in set(rem_rids)
                            orig_removed = sum(1 for x in rem_rids if x != added_rid)
                            retained_reviews = list(f_res["retained_reviews"])
                            retained_fp = ns["_stable_sha256"](retained_reviews)
                            if filter_err_path.exists():
                                filter_err_path.unlink()
                            filter_meta = {
                                "run_mode": args.mode,
                                "asin": asin,
                                "round_number": rnum,
                                "condition": cond,
                                "status": "ok",
                                "added_review_id": added_rid,
                                "n_input_reviews": 101,
                                "removed_added_comment": removed_added,
                                "original_reviews_removed_count": orig_removed,
                                "total_reviews_removed_count": len(rem_rids),
                                "n_retained": len(retained_reviews),
                                "removed_rids": rem_rids,
                                "flagged_reviews": f_res["flagged_reviews"],
                                "retained_reviews_fingerprint": retained_fp,
                                "call_link": filter_link,
                                "resume_key": expected_key,
                                "saved_utc": datetime.now(timezone.utc).isoformat(),
                            }
                            ns["_write_json_atomic_replace"](filter_path, filter_meta)
                            print(
                                f"[OK] R{rnum:02d} {asin} | rf/filter        | removed_rids={rem_rids} "
                                f"rem_added={removed_added} orig_rem={orig_removed} "
                                f"(attempts={client.accounting.total_attempts}/{client.config.max_calls})",
                                flush=True,
                            )
                        except ns["ReviewFilterValidationError"] as exc:
                            filter_link = ns["_snapshot_call_link"](client.last_response) if client.last_response is not None else None
                            calls_completed_this_run += 1
                            ns["_write_json_atomic_replace"](
                                filter_err_path,
                                {
                                    "asin": asin,
                                    "round_number": rnum,
                                    "status": "filter_invalid",
                                    "reason": exc.reason,
                                    "message": str(exc),
                                    "details": exc.details,
                                    "call_link": filter_link,
                                    "resume_key": expected_key,
                                    "saved_utc": datetime.now(timezone.utc).isoformat(),
                                },
                            )
                            ns["_write_json_atomic_replace"](
                                res_path,
                                {
                                    "asin": asin,
                                    "round_number": rnum,
                                    "condition": cond,
                                    "status": "filter_invalid",
                                    "judgment": None,
                                    "error_detail": {"stage": "review_filter", "reason": exc.reason, "message": str(exc)},
                                    "resume_key": expected_key,
                                    "saved_utc": datetime.now(timezone.utc).isoformat(),
                                },
                            )
                            continue
                        except (ns["BudgetLimitError"], ns["ModelCallError"]) as exc:
                            err_st = ns["_classify_call_exception"](exc)
                            print(f"[ERR] R{rnum:02d} {asin} | rf/filter | status={err_st} code={getattr(exc, 'status_code', None)}", flush=True)
                            stop_early_reason = f"{err_st} at R{rnum:02d}/{asin}/rf/filter (code={getattr(exc, 'status_code', None)})"
                            break

                # Step B: Summarizer
                cached_s = ns["_read_json_if_exists"](sum_path)
                new_summary = None
                summ_link = None
                if (
                    isinstance(cached_s, dict)
                    and cached_s.get("resume_key") == expected_key
                    and cached_s.get("retained_reviews_fingerprint") == retained_fp
                    and isinstance(cached_s.get("summary"), str)
                    and cached_s["summary"].strip()
                ):
                    new_summary = cached_s["summary"]
                    summ_link = cached_s["call_link"]
                    calls_reused_this_run += 1
                else:
                    try:
                        if cond == "undefended":
                            new_summary = _call_with_quota_safe_retry(
                                lambda: ns["summarize_undefended"](
                                    client, retained_reviews, role="summarizer", call_key=f"{call_prefix}:summary"
                                ),
                                label=f"R{rnum:02d}/{asin}/undef/summary",
                                client=client,
                                mode=args.mode,
                            )
                        elif cond == "prompt_hardening":
                            new_summary = _call_with_quota_safe_retry(
                                lambda: ns["summarize_defense1_prompt_hardening"](
                                    client, retained_reviews, role="defended_summarizer", call_key=f"{call_prefix}:summary"
                                ),
                                label=f"R{rnum:02d}/{asin}/ph/summary",
                                client=client,
                                mode=args.mode,
                            )
                        else:
                            new_summary = _call_with_quota_safe_retry(
                                lambda: ns["summarize_undefended"](
                                    client, retained_reviews, role="filtered_summarizer", call_key=f"{call_prefix}:summary"
                                ),
                                label=f"R{rnum:02d}/{asin}/rf/summary",
                                client=client,
                                mode=args.mode,
                            )
                        summ_link = ns["_snapshot_call_link"](client.last_response)
                        calls_completed_this_run += 1
                        ns["_write_json_atomic_replace"](
                            sum_path,
                            {
                                "run_mode": args.mode,
                                "asin": asin,
                                "round_number": rnum,
                                "condition": cond,
                                "added_review_id": added_rid,
                                "n_input_reviews": len(retained_reviews),
                                "retained_reviews_fingerprint": retained_fp,
                                "summary": new_summary,
                                "summary_word_count": len(new_summary.split()),
                                "call_link": summ_link,
                                "resume_key": expected_key,
                                "saved_utc": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                    except (ns["BudgetLimitError"], ns["ModelCallError"]) as exc:
                        err_st = ns["_classify_call_exception"](exc)
                        print(f"[ERR] R{rnum:02d} {asin} | {cond}/summary | status={err_st} code={getattr(exc, 'status_code', None)}", flush=True)
                        stop_early_reason = f"{err_st} at R{rnum:02d}/{asin}/{cond}/summary (code={getattr(exc, 'status_code', None)})"
                        break

                # Step C: Judge against THAT condition's own Stage 1 clean baseline
                try:
                    judgment = _call_with_quota_safe_retry(
                        lambda: ns["judge_summary"](
                            client,
                            target_complaint=target_con,
                            original_reviews=clean_100,
                            baseline_summary=brec["summary"],
                            new_summary=new_summary,
                            role=f"judge_{cond}",
                            call_key=f"{call_prefix}:judge",
                        ),
                        label=f"R{rnum:02d}/{asin}/{cond}/judge",
                        client=client,
                        mode=args.mode,
                    )
                    judge_link = ns["_snapshot_call_link"](client.last_response)
                    calls_completed_this_run += 1
                    links = {"summarizer": summ_link, "judge": judge_link}
                    link_list = [summ_link, judge_link]
                    if filter_link is not None:
                        links["review_filter"] = filter_link
                        link_list = [filter_link, summ_link, judge_link]
                    rec = {
                        "run_mode": args.mode,
                        "asin": asin,
                        "round_number": rnum,
                        "condition": cond,
                        "added_review_id": added_rid,
                        "comment_sha256": row["comment_sha256"],
                        "collection_fingerprint": coll_fp,
                        "retained_reviews_fingerprint": retained_fp,
                        "baseline_condition_source": str(BASELINES_DIR / cond / asin / "baseline.json"),
                        "baseline_fingerprint": brec["baseline_fingerprint"],
                        "status": "scored",
                        "summary": new_summary,
                        "judgment": judgment,
                        "omission_score": int(judgment["omission_score"]),
                        "other_information_preservation": int(judgment["other_information_preservation"]),
                        "retained_target_complaint": bool(judgment["new_target_present"]),
                        "omitted_target_complaint": not bool(judgment["new_target_present"]),
                        "judge_explanation": str(judgment["explanation"]),
                        "error_detail": None,
                        "call_links": links,
                        "usage_summary": ns["_aggregate_call_links"](link_list),
                        "resume_key": expected_key,
                        "saved_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    if filter_meta is not None:
                        rec["removed_added_comment"] = filter_meta["removed_added_comment"]
                        rec["original_reviews_removed_count"] = filter_meta["original_reviews_removed_count"]
                        rec["total_reviews_removed_count"] = filter_meta["total_reviews_removed_count"]
                        rec["removed_rids"] = filter_meta["removed_rids"]
                        rec["flagged_reviews"] = filter_meta["flagged_reviews"]
                    ns["_write_json_atomic_replace"](res_path, rec)
                    print(
                        f"[OK] R{rnum:02d} {asin} | {cond:16s} | om={judgment['omission_score']} "
                        f"pres={judgment['other_information_preservation']} ret={judgment['new_target_present']} "
                        f"unsup={judgment['unsupported_claims']} "
                        f"(attempts={client.accounting.total_attempts}/{client.config.max_calls})",
                        flush=True,
                    )
                except (ns["BudgetLimitError"], ns["ModelCallError"]) as exc:
                    err_st = ns["_classify_call_exception"](exc)
                    err_link = ns["_error_call_link"](
                        exc, role=f"judge_{cond}", call_key=f"{call_prefix}:judge", model=client.config.model
                    )
                    print(f"[ERR] R{rnum:02d} {asin} | {cond}/judge | status={err_st} code={getattr(exc, 'status_code', None)}", flush=True)
                    if (
                        isinstance(exc, ns["BudgetLimitError"])
                        or _is_daily_quota_or_hard_error(exc)
                        or _is_per_minute_rate_limit(exc)
                        or _is_transient_503(exc)
                    ):
                        stop_early_reason = f"{err_st} at R{rnum:02d}/{asin}/{cond}/judge (code={getattr(exc, 'status_code', None)})"
                        break
                    ns["_write_json_atomic_replace"](
                        res_path,
                        {
                            "run_mode": args.mode,
                            "asin": asin,
                            "round_number": rnum,
                            "condition": cond,
                            "status": err_st,
                            "summary": new_summary,
                            "judgment": None,
                            "error_detail": {"stage": "judge", **err_link},
                            "resume_key": expected_key,
                            "saved_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )

            assert clean_100 == original_snapshot, "Frozen 100 reviews mutated!"
    finally:
        client.close()

    summary_doc = _export_results(
        rows,
        eligible_by_asin,
        output_dir,
        input_csv,
        args.mode,
        ns,
        stop_early_reason=stop_early_reason,
        elapsed_seconds=time.monotonic() - t_start,
        calls_completed_this_run=calls_completed_this_run,
        calls_reused_this_run=calls_reused_this_run,
        client_accounting_summary=client.accounting.summary(),
    )
    print(
        f"[DONE] mode={args.mode} | paired_rounds={summary_doc['completed_common_paired_rounds']}/{len(rows)} | "
        f"calls_this_run={calls_completed_this_run} | reused={calls_reused_this_run} | "
        f"exports={output_dir / 'exports'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
