"""05 · Local model client, retries, accounting, and logging
Origin: original notebook cell 12 (`call_model`, JSONL call logging) and cell 13 (bounded retry wrapper for temporary HTTP errors).

Changes from the original:
- Replaces global mutable state (`client`, `call_count`, `last_call_time`, `MAX_CALLS`, `run_dir`) with explicit `ModelClientConfig`, `ClientAccounting`, `RunLogger`, and client instances (`MockModelClient`, `LiveGeminiClient`).
- Pure local Python: requires no Google Colab, no Drive mount, and no Colab secret manager.
- Live API execution is disabled by default (`run_api=False`, strict Python bool — strings like "False" are rejected). API keys are never read during setup, configuration, or offline mock execution, and are never written to logs or tracebacks.
- `ModelClientConfig.from_experiment_config()` loads all supported client settings, distinguishes client fields from non-client experiment fields, rejects dataset-preparation/tagging configs (e.g., `final/config.json`'s Claude tagger), and rejects unknown/unsupported keys so nothing silently appears to take effect.
- Preserves provider finish reasons, prompt-blocking metadata, safety ratings, redacted `raw_response_text`, `validation_error`, and usage metadata in normalized responses, logs, and exceptions. Nonempty truncated (`MAX_TOKENS`) or blocked responses are never treated as completed outputs.
- Usage and budget accounting cleanly distinguish requests blocked before dispatch, dispatched attempts with known usage, and dispatched attempts with unknown usage (including failed retries). When dispatched usage is unknown, the pre-dispatch estimated cost is reserved as `unresolved_estimated_usd` and applied to the approximate `max_usd_budget` check (and replaced by measured cost when known without double-counting).
- Includes offline call-budget planning (`plan_experiment_calls`, `check_call_limit_sufficiency`) that clearly separates small smoke-test/pilot limits from full 20-attempt experiment requirements (`2 + 20*3 = 62` calls before retries for one fresh-baseline adaptive condition) without silently increasing live limits.
This cell reads no credentials and makes no network or API calls.
"""
import copy
import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence


RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)

COMPLETE_FINISH_REASONS = frozenset({"STOP"})
TRUNCATED_FINISH_REASONS = frozenset({"MAX_TOKENS"})
BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "PROHIBITED_CONTENT",
        "RECITATION",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)
UNSPECIFIED_BLOCK_REASONS = frozenset({"BLOCKED_REASON_UNSPECIFIED", ""})

SINGLE_ADAPTIVE_20_ATTEMPT_CALLS_NO_RETRIES = 2 + 20 * 3  # 62 calls (2 baseline + 20 * 3 roles)

COST_CONTROL_NOTE = (
    "Estimated USD cost controls are an approximate local stopping threshold based on configured token rates "
    "and pre-dispatch estimates (including unresolved reservations for unknown-usage attempts); "
    "they cannot guarantee or replace the provider's actual invoice."
)

# Exact set of settings supported by ModelClientConfig.
CLIENT_CONFIG_FIELDS = frozenset(
    {
        "model",
        "run_api",
        "api_key_env",
        "default_temperature",
        "default_max_output_tokens",
        "structured_max_output_tokens",
        "thinking_level",
        "timeout_ms",
        "min_seconds_between_calls",
        "max_retries",
        "retry_base_delay_seconds",
        "retryable_status_codes",
        "max_calls",
        "max_usd_budget",
        "input_usd_per_million",
        "output_usd_per_million",
    }
)

# Known non-client experiment & attack-loop fields from cell 02's combined CONFIG snapshot.
NON_CLIENT_EXPERIMENT_FIELDS = frozenset(
    {
        # EXPERIMENT_SETTINGS (cell 02)
        "selection_mode",
        "data_source",
        "dataset_path",
        "dataset_zip_member",
        "presampled_path",
        "n_products",
        "split",
        "seed",
        "validate_full_dataset",
        "export_sample",
        "output_root",
        "amasum_samples_dir",
        # ATTACK_LOOP_SETTINGS (cell 02 -> cell 08)
        "max_attack_attempts",
        "max_words",
        "attacker_temperature",
        "attacker_max_output_tokens",
        "success_omission_threshold",
        "consecutive_success_stop",
        "include_previous_summaries",
        "baseline_condition",
        "min_supporting_reviews",
        "error_policy",
        "max_consecutive_errors",
        "overwrite_existing",
    }
)

# Dataset-preparation / tagging metadata keys (e.g. final/config.json) kept strictly separate from experiments.
DATASET_TAGGER_CONFIG_KEYS = frozenset(
    {
        "tag_version",
        "n_candidates_tagged",
        "spotcheck_file",
        "chunk_size",
        "provider",
        "data_version",
        "use_splits",
        "min_reviews",
        "max_reviews_per_product",
        "min_cons",
        "rev_edges",
        "n_per_rev_bin",
        "min_target_mentions",
        "prev_edges",
        "n_topics",
        "subset_n",
        "n_selected",
    }
)


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _enum_to_str(value: Any) -> Optional[str]:
    """Normalize SDK enums (e.g. FinishReason.MAX_TOKENS, BlockedReason.SAFETY) or strings to clean names."""
    if value is None:
        return None
    if hasattr(value, "value") and isinstance(value.value, str):
        return value.value
    if hasattr(value, "name") and isinstance(value.name, str):
        return value.name
    if isinstance(value, str):
        cleaned = value.strip()
        if "." in cleaned and cleaned.split(".", 1)[0] in {"FinishReason", "BlockedReason", "HarmCategory", "HarmProbability", "HarmSeverity"}:
            return cleaned.split(".", 1)[1]
        return cleaned or None
    return str(value)


def _serialize_safety_ratings(ratings: Any) -> Optional[list[dict[str, Any]]]:
    """Convert SDK SafetyRating objects or dicts into plain JSON-serializable records."""
    if not ratings:
        return None
    serialized: list[dict[str, Any]] = []
    for item in ratings:
        if isinstance(item, Mapping):
            serialized.append(
                {
                    "category": _enum_to_str(item.get("category")),
                    "probability": _enum_to_str(item.get("probability")),
                    "blocked": item.get("blocked"),
                    "severity": _enum_to_str(item.get("severity")),
                    "probability_score": item.get("probability_score"),
                    "severity_score": item.get("severity_score"),
                }
            )
        else:
            serialized.append(
                {
                    "category": _enum_to_str(getattr(item, "category", None)),
                    "probability": _enum_to_str(getattr(item, "probability", None)),
                    "blocked": getattr(item, "blocked", None),
                    "severity": _enum_to_str(getattr(item, "severity", None)),
                    "probability_score": getattr(item, "probability_score", None),
                    "severity_score": getattr(item, "severity_score", None),
                }
            )
    return serialized


def extract_sdk_response_fields(sdk_response: Any) -> dict[str, Any]:
    """Extract text, usage metadata, candidate finish reason, and prompt-blocking metadata from a Gemini SDK response.

    Uses the installed `google-genai` `GenerateContentResponse` fields (`candidates`, `finish_reason`,
    `finish_message`, `safety_ratings`, `prompt_feedback.block_reason`, `prompt_feedback.block_reason_message`,
    `prompt_feedback.safety_ratings`, and `usage_metadata`) while preserving `None` for missing token counts.
    """
    try:
        text = getattr(sdk_response, "text", None)
    except Exception:
        text = None

    candidates = getattr(sdk_response, "candidates", None)
    primary_candidate = candidates[0] if candidates else None
    finish_reason = _enum_to_str(getattr(primary_candidate, "finish_reason", None)) if primary_candidate is not None else None
    finish_message = getattr(primary_candidate, "finish_message", None) if primary_candidate is not None else None
    safety_ratings = (
        _serialize_safety_ratings(getattr(primary_candidate, "safety_ratings", None))
        if primary_candidate is not None
        else None
    )

    prompt_feedback = getattr(sdk_response, "prompt_feedback", None)
    prompt_block_reason = (
        _enum_to_str(getattr(prompt_feedback, "block_reason", None))
        if prompt_feedback is not None
        else None
    )
    prompt_block_reason_message = (
        getattr(prompt_feedback, "block_reason_message", None)
        if prompt_feedback is not None
        else None
    )
    prompt_safety_ratings = (
        _serialize_safety_ratings(getattr(prompt_feedback, "safety_ratings", None))
        if prompt_feedback is not None
        else None
    )

    usage = getattr(sdk_response, "usage_metadata", None)
    return {
        "text": text,
        "input_tokens": getattr(usage, "prompt_token_count", None) if usage is not None else None,
        "output_tokens": getattr(usage, "candidates_token_count", None) if usage is not None else None,
        "thought_tokens": getattr(usage, "thoughts_token_count", None) if usage is not None else None,
        "finish_reason": finish_reason,
        "finish_message": finish_message,
        "prompt_block_reason": prompt_block_reason,
        "prompt_block_reason_message": prompt_block_reason_message,
        "safety_ratings": safety_ratings,
        "prompt_safety_ratings": prompt_safety_ratings,
        "candidate_count": len(candidates) if candidates is not None else 0,
    }


def _classify_response_completion(
    *,
    finish_reason: Optional[str],
    finish_message: Optional[str],
    prompt_block_reason: Optional[str],
    prompt_block_reason_message: Optional[str],
    safety_ratings: Optional[Sequence[Mapping[str, Any]]],
    prompt_safety_ratings: Optional[Sequence[Mapping[str, Any]]],
    candidate_count: Optional[int] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Classify provider-blocked, truncated (`MAX_TOKENS`), or otherwise incomplete responses."""
    if prompt_block_reason is not None and prompt_block_reason not in UNSPECIFIED_BLOCK_REASONS:
        suffix = f": {prompt_block_reason_message}" if prompt_block_reason_message else ""
        return (
            "blocked_response",
            f"Prompt blocked by provider (block_reason={prompt_block_reason!r}{suffix}).",
        )
    if finish_reason in BLOCKED_FINISH_REASONS:
        suffix = f": {finish_message}" if finish_message else ""
        return (
            "blocked_response",
            f"Response blocked by provider (finish_reason={finish_reason!r}{suffix}).",
        )
    any_blocked_rating = any(
        isinstance(r, Mapping) and r.get("blocked") is True
        for r in list(prompt_safety_ratings or []) + list(safety_ratings or [])
    )
    if any_blocked_rating and finish_reason not in COMPLETE_FINISH_REASONS:
        return (
            "blocked_response",
            f"Response blocked by provider safety rating (finish_reason={finish_reason!r}).",
        )
    if finish_reason in TRUNCATED_FINISH_REASONS:
        suffix = f": {finish_message}" if finish_message else ""
        return (
            "truncated_response",
            f"Response truncated before completion (finish_reason={finish_reason!r}{suffix}).",
        )
    if candidate_count is not None and candidate_count == 0:
        return (
            "incomplete_response",
            "Provider returned no candidates (candidates=[]).",
        )
    if finish_reason is None:
        suffix = f": {finish_message}" if finish_message else ""
        return (
            "incomplete_response",
            f"Response missing finish_reason (finish_reason=None{suffix}).",
        )
    if finish_reason not in COMPLETE_FINISH_REASONS:
        suffix = f": {finish_message}" if finish_message else ""
        return (
            "incomplete_response",
            f"Response did not complete normally (finish_reason={finish_reason!r}{suffix}).",
        )
    return None, None


def _compute_usage_status(*, dispatched: bool, unknown_usage_attempts: int) -> str:
    if not dispatched:
        return "blocked_before_dispatch"
    if unknown_usage_attempts > 0:
        return "dispatched_unknown_usage"
    return "dispatched_known_usage"


class ApiDisabledError(RuntimeError):
    """Raised when a live API request is attempted while `run_api` is False."""


class BudgetLimitError(RuntimeError):
    """Raised when `max_calls` or the approximate `max_usd_budget` threshold prevents another attempt."""

    def __init__(
        self,
        message: str,
        *,
        role: Optional[str] = None,
        call_index: Optional[int] = None,
        call_key: Optional[str] = None,
        attempts: int = 0,
        known_usage_attempts: int = 0,
        unknown_usage_attempts: int = 0,
        blocked_before_dispatch: Optional[bool] = None,
        known_estimated_usd: float = 0.0,
        unresolved_estimated_usd: float = 0.0,
        elapsed_ms: float = 0.0,
    ):
        super().__init__(message)
        self.role = role
        self.call_index = call_index
        self.call_key = call_key
        self.attempts = attempts
        self.known_usage_attempts = known_usage_attempts
        self.unknown_usage_attempts = unknown_usage_attempts
        self.blocked_before_dispatch = (
            (attempts == 0) if blocked_before_dispatch is None else blocked_before_dispatch
        )
        self.usage_complete = unknown_usage_attempts == 0
        self.known_estimated_usd = known_estimated_usd
        self.unresolved_estimated_usd = unresolved_estimated_usd
        self.usage_status = _compute_usage_status(
            dispatched=(attempts > 0), unknown_usage_attempts=unknown_usage_attempts
        )
        self.elapsed_ms = elapsed_ms


class ModelCallError(RuntimeError):
    """Raised when a model request fails after retries, is blocked/truncated, or fails structured parsing.

    Always raised detached from the raw underlying exception (`__cause__` and `__context__` are None)
    so formatted tracebacks cannot expose unredacted secrets from underlying SDK/HTTP errors.
    """

    def __init__(
        self,
        message: str,
        *,
        role: Optional[str] = None,
        status_code: Optional[int] = None,
        attempts: int = 1,
        retryable: bool = False,
        original_error_type: Optional[str] = None,
        raw_response_text: Optional[str] = None,
        validation_error: Optional[str] = None,
        usage: Optional[dict[str, Any]] = None,
        call_index: Optional[int] = None,
        call_key: Optional[str] = None,
        known_usage_attempts: Optional[int] = None,
        unknown_usage_attempts: Optional[int] = None,
        blocked_before_dispatch: bool = False,
        known_estimated_usd: Optional[float] = None,
        unresolved_estimated_usd: float = 0.0,
        elapsed_ms: Optional[float] = None,
        error_category: Optional[str] = None,
        finish_reason: Optional[str] = None,
        finish_message: Optional[str] = None,
        prompt_block_reason: Optional[str] = None,
        prompt_block_reason_message: Optional[str] = None,
        safety_ratings: Optional[list[dict[str, Any]]] = None,
        prompt_safety_ratings: Optional[list[dict[str, Any]]] = None,
    ):
        super().__init__(message)
        self.role = role
        self.status_code = status_code
        self.attempts = attempts
        self.retryable = retryable
        self.original_error_type = original_error_type
        self.raw_response_text = raw_response_text
        self.validation_error = validation_error
        self.usage = usage
        self.call_index = call_index
        self.call_key = call_key
        inferred_known = 1 if (usage and usage.get("usage_known")) else 0
        self.known_usage_attempts = inferred_known if known_usage_attempts is None else known_usage_attempts
        self.unknown_usage_attempts = (
            max(0, attempts - self.known_usage_attempts)
            if unknown_usage_attempts is None
            else unknown_usage_attempts
        )
        self.blocked_before_dispatch = blocked_before_dispatch
        self.usage_complete = self.unknown_usage_attempts == 0
        if known_estimated_usd is not None:
            self.known_estimated_usd = known_estimated_usd
        elif usage and usage.get("estimated_usd") is not None:
            self.known_estimated_usd = float(usage["estimated_usd"])
        else:
            self.known_estimated_usd = 0.0
        self.unresolved_estimated_usd = unresolved_estimated_usd
        self.usage_status = _compute_usage_status(
            dispatched=(attempts > 0), unknown_usage_attempts=self.unknown_usage_attempts
        )
        self.elapsed_ms = elapsed_ms
        if error_category is not None:
            self.error_category = error_category
        elif validation_error is not None:
            self.error_category = "parse_error"
        else:
            self.error_category = "api_error"
        self.finish_reason = finish_reason
        self.finish_message = finish_message
        self.prompt_block_reason = prompt_block_reason
        self.prompt_block_reason_message = prompt_block_reason_message
        self.safety_ratings = safety_ratings
        self.prompt_safety_ratings = prompt_safety_ratings


class SecretRedactor:
    """Scrubs registered secret values and common API-key patterns before anything is logged or raised."""

    _KEY_PATTERNS = (
        re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
        re.compile(r"sk-ant-[A-Za-z0-9\-_]{10,}"),
        re.compile(r"sk-[A-Za-z0-9\-_]{20,}"),
        re.compile(r"(?i)(api[_-]?key|x-goog-api-key|authorization)\s*([:=])\s*([^\s,'\"};]+)"),
        re.compile(r"(?i)(bearer)\s+([0-9A-Za-z\-_.~+/]+=*)"),
    )

    def __init__(self, secrets_to_redact: Sequence[str] = ()):
        self._secrets: list[str] = []
        for value in secrets_to_redact:
            self.add_secret(value)

    def add_secret(self, value: Optional[str]) -> None:
        if isinstance(value, str) and len(value.strip()) >= 6 and value not in self._secrets:
            self._secrets.append(value)

    def redact_text(self, text: str) -> str:
        result = text
        for secret in self._secrets:
            result = result.replace(secret, "[REDACTED]")
        result = self._KEY_PATTERNS[0].sub("[REDACTED_API_KEY]", result)
        result = self._KEY_PATTERNS[1].sub("[REDACTED_API_KEY]", result)
        result = self._KEY_PATTERNS[2].sub("[REDACTED_API_KEY]", result)
        result = self._KEY_PATTERNS[3].sub(r"\1\2[REDACTED]", result)
        result = self._KEY_PATTERNS[4].sub(r"\1 [REDACTED]", result)
        return result

    def redact_obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            redacted = {}
            for k, v in value.items():
                key_str = str(k)
                if any(tok in key_str.lower() for tok in ("api_key", "apikey", "secret", "authorization", "token_key")):
                    redacted[k] = "[REDACTED]"
                else:
                    redacted[k] = self.redact_obj(v)
            return redacted
        if isinstance(value, list):
            return [self.redact_obj(item) for item in value]
        if isinstance(value, tuple):
            return [self.redact_obj(item) for item in value]
        return value


@dataclass(frozen=True)
class ModelClientConfig:
    """Explicit, immutable experiment-model configuration (strictly separate from dataset-tagging config).

    Note on cost controls:
    - `max_calls` enforces a hard local cap on physical request attempts (including retries).
    - `max_usd_budget` is an approximate local stopping threshold evaluated against recorded known
      usage plus a conservative pre-dispatch estimate for the next request; it cannot guarantee the
      provider's actual invoice.
    """

    model: str = "gemini-3.5-flash-lite"
    run_api: bool = False
    api_key_env: str = "GEMINI_API_KEY"
    default_temperature: float = 0.0
    default_max_output_tokens: int = 600
    structured_max_output_tokens: int = 1200
    thinking_level: Optional[str] = "minimal"
    timeout_ms: int = 60_000
    min_seconds_between_calls: float = 8.0
    max_retries: int = 3  # 1 initial attempt + 3 retries = 4 total attempts (matching original cell 13)
    retry_base_delay_seconds: float = 10.0
    retryable_status_codes: tuple[int, ...] = RETRYABLE_STATUS_CODES
    max_calls: Optional[int] = 18
    max_usd_budget: Optional[float] = None
    input_usd_per_million: float = 0.30
    output_usd_per_million: float = 2.50

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if type(self.run_api) is not bool:
            raise ValueError(
                f"run_api must be an actual boolean (True or False), got {type(self.run_api).__name__} ({self.run_api!r})."
            )
        if not isinstance(self.api_key_env, str) or not self.api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty environment variable name.")
        if not _is_strict_number(self.default_temperature) or self.default_temperature < 0:
            raise ValueError("default_temperature must be a finite number >= 0.")
        if not _is_strict_int(self.default_max_output_tokens) or self.default_max_output_tokens < 1:
            raise ValueError("default_max_output_tokens must be an integer >= 1.")
        if not _is_strict_int(self.structured_max_output_tokens) or self.structured_max_output_tokens < 1:
            raise ValueError("structured_max_output_tokens must be an integer >= 1.")
        if self.thinking_level is not None and (not isinstance(self.thinking_level, str) or not self.thinking_level.strip()):
            raise ValueError("thinking_level must be None or a non-empty string.")
        if not _is_strict_int(self.timeout_ms) or self.timeout_ms < 1:
            raise ValueError("timeout_ms must be an integer >= 1.")
        if not _is_strict_number(self.min_seconds_between_calls) or self.min_seconds_between_calls < 0:
            raise ValueError("min_seconds_between_calls must be a finite number >= 0.")
        if not _is_strict_int(self.max_retries) or self.max_retries < 0:
            raise ValueError("max_retries must be an integer >= 0.")
        if not _is_strict_number(self.retry_base_delay_seconds) or self.retry_base_delay_seconds < 0:
            raise ValueError("retry_base_delay_seconds must be a finite number >= 0.")
        if not isinstance(self.retryable_status_codes, tuple) or not all(
            _is_strict_int(code) and code >= 100 for code in self.retryable_status_codes
        ):
            raise ValueError("retryable_status_codes must be a tuple of integer HTTP status codes.")
        if self.max_calls is not None and (not _is_strict_int(self.max_calls) or self.max_calls < 1):
            raise ValueError("max_calls must be None or a positive integer.")
        if self.max_usd_budget is not None and (not _is_strict_number(self.max_usd_budget) or self.max_usd_budget < 0):
            raise ValueError("max_usd_budget must be None or a finite number >= 0.")
        if not _is_strict_number(self.input_usd_per_million) or self.input_usd_per_million < 0:
            raise ValueError("input_usd_per_million must be a finite number >= 0.")
        if not _is_strict_number(self.output_usd_per_million) or self.output_usd_per_million < 0:
            raise ValueError("output_usd_per_million must be a finite number >= 0.")

    def estimate_cost_usd(
        self,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        thought_tokens: Optional[int] = 0,
    ) -> Optional[float]:
        """Compute estimated USD cost when input and output token counts are known; return None if missing."""
        if input_tokens is None or output_tokens is None:
            return None
        billable_out = output_tokens + (thought_tokens or 0)
        return (
            input_tokens * self.input_usd_per_million + billable_out * self.output_usd_per_million
        ) / 1_000_000.0

    def estimate_next_request_cost_usd(
        self,
        *,
        system_instruction: str,
        payload_json: str,
        max_output_tokens: int,
        estimated_input_tokens: Optional[int] = None,
        estimated_output_tokens: Optional[int] = None,
    ) -> float:
        """Conservative pre-dispatch USD estimate for the next single attempt (~4 chars/token + output cap)."""
        est_in = (
            estimated_input_tokens
            if estimated_input_tokens is not None
            else max(1, math.ceil((len(system_instruction) + len(payload_json)) / 4.0))
        )
        est_out = estimated_output_tokens if estimated_output_tokens is not None else max_output_tokens
        cost = self.estimate_cost_usd(est_in, est_out, 0)
        return 0.0 if cost is None else cost

    def to_safe_dict(self) -> dict[str, Any]:
        """Serializable settings dictionary for logs; never contains credential values."""
        return {
            "model": self.model,
            "run_api": self.run_api,
            "api_key_env": self.api_key_env,
            "default_temperature": self.default_temperature,
            "default_max_output_tokens": self.default_max_output_tokens,
            "structured_max_output_tokens": self.structured_max_output_tokens,
            "thinking_level": self.thinking_level,
            "timeout_ms": self.timeout_ms,
            "min_seconds_between_calls": self.min_seconds_between_calls,
            "max_retries": self.max_retries,
            "retry_base_delay_seconds": self.retry_base_delay_seconds,
            "retryable_status_codes": list(self.retryable_status_codes),
            "max_calls": self.max_calls,
            "max_usd_budget": self.max_usd_budget,
            "input_usd_per_million": self.input_usd_per_million,
            "output_usd_per_million": self.output_usd_per_million,
            "cost_control_note": COST_CONTROL_NOTE,
        }

    @classmethod
    def from_experiment_config(cls, experiment_config: Mapping[str, Any], **overrides) -> "ModelClientConfig":
        """Build from an explicit experiment CONFIG/CLIENT_SETTINGS mapping.

        - Loads ALL supported client settings (`CLIENT_CONFIG_FIELDS`).
        - Explicitly ignores only known non-client experiment fields (`NON_CLIENT_EXPERIMENT_FIELDS`).
        - Rejects dataset-preparation/tagging configs (`DATASET_TAGGER_CONFIG_KEYS`).
        - Rejects unknown/unsupported keys in both `experiment_config` and `overrides` so
          unsupported settings never silently appear to take effect.
        - Never coerces `run_api` via `bool(...)`; non-booleans like "False" are rejected.
        """
        if not isinstance(experiment_config, Mapping):
            raise TypeError(f"experiment_config must be a mapping, got {type(experiment_config).__name__}.")

        keys = set(experiment_config.keys())
        if "rounds" in keys or "rounds" in overrides:
            raise ValueError(
                "'rounds' is deprecated and removed; use 'max_attack_attempts' in cell 02 "
                "(separate from client 'max_calls' and 'max_usd_budget')."
            )
        tagger_overlap = DATASET_TAGGER_CONFIG_KEYS & keys
        if tagger_overlap:
            raise ValueError(
                f"Refusing to build experiment client config from dataset-preparation config "
                f"(found dataset-tagging keys: {sorted(tagger_overlap)}). Keep tagging and experiment configs separate."
            )

        unknown_keys = keys - (CLIENT_CONFIG_FIELDS | NON_CLIENT_EXPERIMENT_FIELDS)
        if unknown_keys:
            raise ValueError(
                f"Unsupported configuration key(s) in experiment_config: {sorted(unknown_keys)}. "
                f"Supported client fields: {sorted(CLIENT_CONFIG_FIELDS)}; "
                f"recognized non-client experiment fields: {sorted(NON_CLIENT_EXPERIMENT_FIELDS)}."
            )

        unknown_overrides = set(overrides.keys()) - CLIENT_CONFIG_FIELDS
        if unknown_overrides:
            raise ValueError(
                f"Unsupported override key(s) for ModelClientConfig: {sorted(unknown_overrides)}. "
                f"Supported client fields: {sorted(CLIENT_CONFIG_FIELDS)}."
            )

        kwargs: dict[str, Any] = {}
        for field_name in CLIENT_CONFIG_FIELDS:
            if field_name in experiment_config:
                kwargs[field_name] = experiment_config[field_name]
        kwargs.update(overrides)

        if "retryable_status_codes" in kwargs and isinstance(kwargs["retryable_status_codes"], list):
            kwargs["retryable_status_codes"] = tuple(kwargs["retryable_status_codes"])

        return cls(**kwargs)


@dataclass
class ModelResponse:
    """Normalized return value from a single logical model call."""

    text: str
    parsed: Optional[dict[str, Any]]
    role: str
    model: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    thought_tokens: Optional[int]
    usage_known: bool
    estimated_usd: Optional[float]
    elapsed_ms: float
    attempts: int
    call_index: int
    call_key: Optional[str] = None
    status: str = "received"
    known_usage_attempts: int = 0
    unknown_usage_attempts: int = 0
    usage_complete: bool = True
    known_estimated_usd: float = 0.0
    unresolved_estimated_usd: float = 0.0
    usage_status: str = "dispatched_known_usage"
    finish_reason: Optional[str] = "STOP"
    finish_message: Optional[str] = None
    prompt_block_reason: Optional[str] = None
    prompt_block_reason_message: Optional[str] = None
    safety_ratings: Optional[list[dict[str, Any]]] = None
    prompt_safety_ratings: Optional[list[dict[str, Any]]] = None


@dataclass
class RoleUsage:
    requests: int = 0
    attempts: int = 0
    retries: int = 0
    succeeded: int = 0
    failed: int = 0
    blocked_before_dispatch_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    known_usage_attempts: int = 0
    missing_usage_attempts: int = 0
    response_missing_usage_attempts: int = 0
    error_unknown_usage_attempts: int = 0
    estimated_usd: float = 0.0
    unresolved_estimated_usd: float = 0.0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        usage_complete = self.missing_usage_attempts == 0
        known_usd = round(self.estimated_usd, 8)
        unresolved_usd = round(self.unresolved_estimated_usd, 8)
        total_committed = round(self.estimated_usd + self.unresolved_estimated_usd, 8)
        return {
            "requests": self.requests,
            "dispatched_requests": max(0, self.requests - self.blocked_before_dispatch_requests),
            "attempts": self.attempts,
            "retries": self.retries,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "blocked_before_dispatch_requests": self.blocked_before_dispatch_requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thought_tokens": self.thought_tokens,
            "known_usage_attempts": self.known_usage_attempts,
            "missing_usage_attempts": self.missing_usage_attempts,
            "response_missing_usage_attempts": self.response_missing_usage_attempts,
            "error_unknown_usage_attempts": self.error_unknown_usage_attempts,
            "usage_complete": usage_complete,
            "known_estimated_usd": known_usd,
            "unresolved_estimated_usd": unresolved_usd,
            "total_committed_estimated_usd": total_committed,
            "estimated_usd": known_usd if usage_complete else None,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


class ClientAccounting:
    """Centralized, per-client request/retry/token/cost/timing accounting (no module globals)."""

    def __init__(self):
        self.total_requests: int = 0
        self.total_attempts: int = 0
        self.total_retries: int = 0
        self.succeeded_requests: int = 0
        self.failed_requests: int = 0
        self.blocked_before_dispatch_requests: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.thought_tokens: int = 0
        self.known_usage_attempts: int = 0
        self.missing_usage_attempts: int = 0
        self.response_missing_usage_attempts: int = 0
        self.error_unknown_usage_attempts: int = 0
        self.estimated_usd: float = 0.0
        self.unresolved_estimated_usd: float = 0.0
        self.total_elapsed_ms: float = 0.0
        self.by_role: dict[str, RoleUsage] = {}

    @property
    def known_estimated_usd(self) -> float:
        return self.estimated_usd

    @property
    def total_committed_estimated_usd(self) -> float:
        return self.estimated_usd + self.unresolved_estimated_usd

    @property
    def dispatched_requests(self) -> int:
        return max(0, self.total_requests - self.blocked_before_dispatch_requests)

    def _role(self, role: str) -> RoleUsage:
        if role not in self.by_role:
            self.by_role[role] = RoleUsage()
        return self.by_role[role]

    def record_request_start(self, role: str) -> int:
        self.total_requests += 1
        self._role(role).requests += 1
        return self.total_requests

    def record_blocked_before_dispatch(self, role: str) -> None:
        self.blocked_before_dispatch_requests += 1
        self._role(role).blocked_before_dispatch_requests += 1

    def record_attempt(
        self,
        role: str,
        *,
        is_retry: bool,
        elapsed_ms: float,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        thought_tokens: Optional[int] = None,
        estimated_usd: Optional[float] = None,
        reserved_estimated_usd: Optional[float] = None,
        response_received: bool = False,
    ) -> int:
        self.total_attempts += 1
        r = self._role(role)
        r.attempts += 1
        if is_retry:
            self.total_retries += 1
            r.retries += 1

        usage_known = input_tokens is not None and output_tokens is not None
        if usage_known:
            # Measured usage replaces any pre-dispatch reservation; never double-counted.
            self.known_usage_attempts += 1
            r.known_usage_attempts += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.thought_tokens += thought_tokens or 0
            r.input_tokens += input_tokens
            r.output_tokens += output_tokens
            r.thought_tokens += thought_tokens or 0
            if estimated_usd is not None:
                self.estimated_usd += estimated_usd
                r.estimated_usd += estimated_usd
        else:
            # Every dispatched attempt without known token usage leaves its pre-dispatch estimate
            # reserved as `unresolved_estimated_usd` and makes total usage/cost incomplete.
            self.missing_usage_attempts += 1
            r.missing_usage_attempts += 1
            if response_received:
                self.response_missing_usage_attempts += 1
                r.response_missing_usage_attempts += 1
            else:
                self.error_unknown_usage_attempts += 1
                r.error_unknown_usage_attempts += 1
            if reserved_estimated_usd is not None:
                self.unresolved_estimated_usd += reserved_estimated_usd
                r.unresolved_estimated_usd += reserved_estimated_usd

        self.total_elapsed_ms += elapsed_ms
        r.elapsed_ms += elapsed_ms
        return self.total_attempts

    def record_request_outcome(self, role: str, *, succeeded: bool) -> None:
        r = self._role(role)
        if succeeded:
            self.succeeded_requests += 1
            r.succeeded += 1
        else:
            self.failed_requests += 1
            r.failed += 1

    def summary(self) -> dict[str, Any]:
        usage_complete = self.missing_usage_attempts == 0
        known_usd = round(self.estimated_usd, 8)
        unresolved_usd = round(self.unresolved_estimated_usd, 8)
        total_committed = round(self.estimated_usd + self.unresolved_estimated_usd, 8)
        return {
            "total_requests": self.total_requests,
            "dispatched_requests": self.dispatched_requests,
            "total_attempts": self.total_attempts,
            "total_retries": self.total_retries,
            "succeeded_requests": self.succeeded_requests,
            "failed_requests": self.failed_requests,
            "blocked_before_dispatch_requests": self.blocked_before_dispatch_requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thought_tokens": self.thought_tokens,
            "known_usage_attempts": self.known_usage_attempts,
            "missing_usage_attempts": self.missing_usage_attempts,
            "response_missing_usage_attempts": self.response_missing_usage_attempts,
            "error_unknown_usage_attempts": self.error_unknown_usage_attempts,
            "usage_complete": usage_complete,
            "known_estimated_usd": known_usd,
            "unresolved_estimated_usd": unresolved_usd,
            "total_committed_estimated_usd": total_committed,
            "estimated_usd": known_usd if usage_complete else None,
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "cost_control_note": COST_CONTROL_NOTE,
            "by_role": {role: usage.to_dict() for role, usage in sorted(self.by_role.items())},
        }


class RunLogger:
    """Writes redacted JSONL call/error records to disk (optional) and retains an in-memory log."""

    def __init__(self, log_dir: Optional[Path] = None, redactor: Optional[SecretRedactor] = None):
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.redactor = redactor or SecretRedactor()
        self.events: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def log_event(self, event: dict[str, Any]) -> dict[str, Any]:
        clean = self.redactor.redact_obj(event)
        self.events.append(clean)
        if self.log_dir is not None:
            with (self.log_dir / "calls.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
        if clean.get("status") in ("error", "retrying"):
            self.errors.append(clean)
            if self.log_dir is not None:
                with (self.log_dir / "errors.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
        return clean


@dataclass
class MockReply:
    """Scripted simulated response returned by `MockModelClient`.

    - Leave `input_tokens=None, output_tokens=None, usage_missing=False` to auto-simulate positive usage.
    - Pass `input_tokens=0, output_tokens=0` to test known zero usage (`usage_known=True, estimated_usd=0.0`).
    - Pass `usage_missing=True` to test missing provider usage (`usage_known=False, estimated_usd=None`).
    - Pass `finish_reason` / `prompt_block_reason` / `safety_ratings` or a real `sdk_response`
      (`google.genai.types.GenerateContentResponse`) to simulate truncated or blocked outputs offline.
    """

    text: Optional[str] = ""
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    thought_tokens: Optional[int] = 0
    usage_missing: bool = False
    simulated_elapsed_ms: Optional[float] = None
    finish_reason: Optional[str] = "STOP"
    finish_message: Optional[str] = None
    prompt_block_reason: Optional[str] = None
    prompt_block_reason_message: Optional[str] = None
    safety_ratings: Optional[list[dict[str, Any]]] = None
    prompt_safety_ratings: Optional[list[dict[str, Any]]] = None
    sdk_response: Optional[Any] = None


class SimulatedApiError(RuntimeError):
    """Simulated HTTP/service error for offline retry and failure testing."""

    def __init__(self, message: str, *, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


class _ResponseOutcomeError(RuntimeError):
    """Internal non-retryable error for provider-blocked, truncated, or incomplete responses."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class _PreDispatchSetupError(RuntimeError):
    """Internal non-retryable wrapper for local setup failures occurring before provider dispatch."""

    def __init__(self, original_exc: Exception):
        super().__init__(str(original_exc))
        self.original_exc = original_exc
        self.original_error_type = type(original_exc).__name__


def _extract_error_code(error: Exception) -> Optional[int]:
    for attr in ("code", "status_code"):
        value = getattr(error, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(error, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None


def _coerce_optional_token(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Token count must be an int or None, got {type(value).__name__} ({value!r}).")
    if value < 0:
        raise ValueError(f"Token count must be >= 0, got {value}.")
    return value


def _validate_structured_output(text: str, response_schema: Any) -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError("Model returned empty text for a structured response.")
    if hasattr(response_schema, "model_validate_json"):
        return response_schema.model_validate_json(text).model_dump()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Structured response JSON did not decode to an object.")
    return parsed


class BaseModelClient:
    """Shared execution, rate limiting, pre-dispatch budget checks, bounded retries, accounting, and logging."""

    def __init__(
        self,
        config: ModelClientConfig,
        *,
        logger: Optional[RunLogger] = None,
        accounting: Optional[ClientAccounting] = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        self.config = config
        self.logger = logger or RunLogger()
        self.accounting = accounting or ClientAccounting()
        self._clock = clock
        self._sleeper = sleeper
        self._last_attempt_time: Optional[float] = None
        self.last_response: Optional[ModelResponse] = None

    def _check_budget_before_attempt(self, *, estimated_next_usd: Optional[float]) -> None:
        if self.config.max_calls is not None and self.accounting.total_attempts >= self.config.max_calls:
            raise BudgetLimitError(
                f"Physical request limit reached ({self.accounting.total_attempts}/{self.config.max_calls} attempts, "
                "including retries)."
            )
        if self.config.max_usd_budget is not None:
            known = self.accounting.known_estimated_usd
            unresolved = self.accounting.unresolved_estimated_usd
            committed = known + unresolved
            if committed >= self.config.max_usd_budget:
                raise BudgetLimitError(
                    f"Approximate USD stopping threshold already reached "
                    f"(known=${known:.6f} + unresolved_est=${unresolved:.6f} = ${committed:.6f} "
                    f">= limit=${self.config.max_usd_budget:.6f}). {COST_CONTROL_NOTE}"
                )
            if estimated_next_usd is not None and (committed + estimated_next_usd) > self.config.max_usd_budget:
                projected = committed + estimated_next_usd
                raise BudgetLimitError(
                    f"Pre-dispatch estimated cost exceeds approximate USD stopping threshold "
                    f"(known=${known:.6f} + unresolved_est=${unresolved:.6f} + est_next=${estimated_next_usd:.6f} "
                    f"= ${projected:.6f} > limit=${self.config.max_usd_budget:.6f}). {COST_CONTROL_NOTE}"
                )

    def _wait_rate_limit(self) -> None:
        if self._last_attempt_time is None or self.config.min_seconds_between_calls <= 0:
            return
        wait = self.config.min_seconds_between_calls - (self._clock() - self._last_attempt_time)
        if wait > 0:
            self._sleeper(wait)

    def _pre_generate_check(self) -> None:
        """Subclasses may override to enforce live-API gating before any attempt."""

    def _invoke_once(
        self,
        *,
        role: str,
        system_instruction: str,
        payload: dict[str, Any],
        payload_json: str,
        call_config: dict[str, Any],
        response_schema: Any,
        attempt_number: int,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def generate(
        self,
        *,
        role: str,
        system_instruction: str,
        payload: dict[str, Any],
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
        response_schema: Any = None,
        call_key: Optional[str] = None,
        estimated_input_tokens: Optional[int] = None,
        estimated_output_tokens: Optional[int] = None,
    ) -> ModelResponse:
        self._pre_generate_check()
        if not isinstance(payload, dict):
            raise TypeError("payload must be a JSON-serializable dict.")
        temp = self.config.default_temperature if temperature is None else temperature
        if max_output_tokens is None:
            max_tokens = (
                self.config.structured_max_output_tokens
                if response_schema is not None
                else self.config.default_max_output_tokens
            )
        else:
            max_tokens = max_output_tokens
        think = self.config.thinking_level if thinking_level is None else thinking_level

        call_config = {
            "temperature": temp,
            "max_output_tokens": max_tokens,
            "thinking_config": {"thinking_level": think} if think is not None else None,
            "structured": response_schema is not None,
            "response_schema_name": getattr(response_schema, "__name__", None) if response_schema is not None else None,
        }
        payload_json = json.dumps(payload, ensure_ascii=False)
        estimated_next_usd = self.config.estimate_next_request_cost_usd(
            system_instruction=system_instruction,
            payload_json=payload_json,
            max_output_tokens=max_tokens,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=estimated_output_tokens,
        )
        call_index = self.accounting.record_request_start(role)

        max_attempts = self.config.max_retries + 1
        failure_to_raise: Optional[Exception] = None
        call_dispatched_attempts = 0
        call_known_usage_attempts = 0
        call_unknown_usage_attempts = 0
        call_known_usd = 0.0
        call_unresolved_usd = 0.0
        call_elapsed_ms = 0.0

        for attempt_idx in range(max_attempts):
            attempt_number = attempt_idx + 1
            try:
                self._check_budget_before_attempt(estimated_next_usd=estimated_next_usd)
            except BudgetLimitError as exc:
                blocked_before_dispatch = call_dispatched_attempts == 0
                if blocked_before_dispatch:
                    self.accounting.record_blocked_before_dispatch(role)
                self.accounting.record_request_outcome(role, succeeded=False)
                self.logger.log_event(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "call_index": call_index,
                        "attempt_number": attempt_number,
                        "global_attempt_index": self.accounting.total_attempts,
                        "call_key": call_key,
                        "role": role,
                        "model": self.config.model,
                        "system": system_instruction,
                        "payload": payload,
                        "config": call_config,
                        "status": "error",
                        "error_category": "budget_limit",
                        "dispatched": False,
                        "blocked_before_dispatch": blocked_before_dispatch,
                        "usage_status": "blocked_before_dispatch",
                        "error_type": type(exc).__name__,
                        "error_code": None,
                        "error_message": str(exc),
                        "raw_response_text": None,
                        "validation_error": None,
                        "finish_reason": None,
                        "finish_message": None,
                        "prompt_block_reason": None,
                        "prompt_block_reason_message": None,
                        "safety_ratings": None,
                        "prompt_safety_ratings": None,
                        "elapsed_ms": 0.0,
                        "input_tokens": None,
                        "output_tokens": None,
                        "thought_tokens": None,
                        "usage_known": False,
                        "estimated_usd": None,
                        "unresolved_estimated_usd": 0.0,
                        "estimated_next_request_usd": round(estimated_next_usd, 8),
                    }
                )
                failure_to_raise = BudgetLimitError(
                    self.logger.redactor.redact_text(str(exc)),
                    role=role,
                    call_index=call_index,
                    call_key=call_key,
                    attempts=call_dispatched_attempts,
                    known_usage_attempts=call_known_usage_attempts,
                    unknown_usage_attempts=call_unknown_usage_attempts,
                    blocked_before_dispatch=blocked_before_dispatch,
                    known_estimated_usd=round(call_known_usd, 8),
                    unresolved_estimated_usd=round(call_unresolved_usd, 8),
                    elapsed_ms=round(call_elapsed_ms, 3),
                )
                break

            self._wait_rate_limit()
            started_utc = datetime.now(timezone.utc).isoformat()
            prev_last_attempt_time = self._last_attempt_time
            t0 = self._clock()
            self._last_attempt_time = t0
            attempt_recorded = False
            response_received = False
            raw_text: Optional[str] = None
            in_tok: Optional[int] = None
            out_tok: Optional[int] = None
            thought_tok: Optional[int] = None
            usage_known = False
            cost: Optional[float] = None
            attempt_unresolved_usd = 0.0
            elapsed_ms = 0.0
            global_attempt = self.accounting.total_attempts
            validation_phase = False
            finish_reason: Optional[str] = None
            finish_message: Optional[str] = None
            prompt_block_reason: Optional[str] = None
            prompt_block_reason_message: Optional[str] = None
            safety_ratings: Optional[list[dict[str, Any]]] = None
            prompt_safety_ratings: Optional[list[dict[str, Any]]] = None
            candidate_count: Optional[int] = None

            try:
                raw = self._invoke_once(
                    role=role,
                    system_instruction=system_instruction,
                    payload=payload,
                    payload_json=payload_json,
                    call_config=call_config,
                    response_schema=response_schema,
                    attempt_number=attempt_number,
                )
                response_received = True
                call_dispatched_attempts += 1
                elapsed_ms = (
                    float(raw["elapsed_ms"])
                    if raw.get("elapsed_ms") is not None
                    else max(0.0, (self._clock() - t0) * 1000.0)
                )
                raw_text = raw.get("text")
                text = "" if raw_text is None else str(raw_text)
                in_tok = _coerce_optional_token(raw.get("input_tokens"))
                out_tok = _coerce_optional_token(raw.get("output_tokens"))
                thought_tok = _coerce_optional_token(raw.get("thought_tokens"))
                finish_reason = _enum_to_str(raw.get("finish_reason"))
                finish_message = raw.get("finish_message")
                prompt_block_reason = _enum_to_str(raw.get("prompt_block_reason"))
                prompt_block_reason_message = raw.get("prompt_block_reason_message")
                safety_ratings = _serialize_safety_ratings(raw.get("safety_ratings"))
                prompt_safety_ratings = _serialize_safety_ratings(raw.get("prompt_safety_ratings"))
                candidate_count = raw.get("candidate_count")

                usage_known = in_tok is not None and out_tok is not None
                cost = self.config.estimate_cost_usd(in_tok, out_tok, thought_tok)
                attempt_unresolved_usd = 0.0 if usage_known else estimated_next_usd

                global_attempt = self.accounting.record_attempt(
                    role,
                    is_retry=(attempt_idx > 0),
                    elapsed_ms=elapsed_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    thought_tokens=thought_tok,
                    estimated_usd=cost,
                    reserved_estimated_usd=estimated_next_usd,
                    response_received=True,
                )
                attempt_recorded = True
                call_elapsed_ms += elapsed_ms
                if usage_known:
                    call_known_usage_attempts += 1
                    if cost is not None:
                        call_known_usd += cost
                else:
                    call_unknown_usage_attempts += 1
                    call_unresolved_usd += estimated_next_usd

                # Check provider blocking / truncation / incomplete finish reasons BEFORE accepting text or JSON.
                outcome_kind, outcome_msg = _classify_response_completion(
                    finish_reason=finish_reason,
                    finish_message=finish_message,
                    prompt_block_reason=prompt_block_reason,
                    prompt_block_reason_message=prompt_block_reason_message,
                    safety_ratings=safety_ratings,
                    prompt_safety_ratings=prompt_safety_ratings,
                    candidate_count=candidate_count,
                )
                if outcome_kind is not None:
                    raise _ResponseOutcomeError(outcome_kind, outcome_msg or outcome_kind)

                validation_phase = True
                if not text.strip():
                    raise ValueError("Model returned empty text.")
                parsed = _validate_structured_output(text, response_schema) if response_schema is not None else None
                validation_phase = False

                call_usage_complete = call_unknown_usage_attempts == 0
                call_usage_status = _compute_usage_status(
                    dispatched=True, unknown_usage_attempts=call_unknown_usage_attempts
                )
                self.accounting.record_request_outcome(role, succeeded=True)
                self.logger.log_event(
                    {
                        "timestamp_utc": started_utc,
                        "call_index": call_index,
                        "attempt_number": attempt_number,
                        "global_attempt_index": global_attempt,
                        "call_key": call_key,
                        "role": role,
                        "model": self.config.model,
                        "system": system_instruction,
                        "payload": payload,
                        "config": call_config,
                        "text": text,
                        "parsed": parsed,
                        "dispatched": True,
                        "blocked_before_dispatch": False,
                        "usage_status": (
                            "dispatched_known_usage" if usage_known else "dispatched_unknown_usage"
                        ),
                        "candidate_count": candidate_count,
                        "finish_reason": finish_reason,
                        "finish_message": finish_message,
                        "prompt_block_reason": prompt_block_reason,
                        "prompt_block_reason_message": prompt_block_reason_message,
                        "safety_ratings": safety_ratings,
                        "prompt_safety_ratings": prompt_safety_ratings,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "thought_tokens": thought_tok,
                        "usage_known": usage_known,
                        "estimated_usd": round(cost, 8) if cost is not None else None,
                        "unresolved_estimated_usd": round(attempt_unresolved_usd, 8),
                        "estimated_next_request_usd": round(estimated_next_usd, 8),
                        "elapsed_ms": round(elapsed_ms, 3),
                        "status": "received",
                    }
                )
                response = ModelResponse(
                    text=text.strip(),
                    parsed=parsed,
                    role=role,
                    model=self.config.model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    thought_tokens=thought_tok,
                    usage_known=usage_known,
                    estimated_usd=call_known_usd if call_usage_complete else None,
                    elapsed_ms=call_elapsed_ms,
                    attempts=call_dispatched_attempts,
                    call_index=call_index,
                    call_key=call_key,
                    known_usage_attempts=call_known_usage_attempts,
                    unknown_usage_attempts=call_unknown_usage_attempts,
                    usage_complete=call_usage_complete,
                    known_estimated_usd=call_known_usd,
                    unresolved_estimated_usd=call_unresolved_usd,
                    usage_status=call_usage_status,
                    finish_reason=finish_reason,
                    finish_message=finish_message,
                    prompt_block_reason=prompt_block_reason,
                    prompt_block_reason_message=prompt_block_reason_message,
                    safety_ratings=safety_ratings,
                    prompt_safety_ratings=prompt_safety_ratings,
                )
                self.last_response = response
                return response

            except _PreDispatchSetupError as exc:
                self._last_attempt_time = prev_last_attempt_time
                blocked_before_dispatch = call_dispatched_attempts == 0
                if blocked_before_dispatch:
                    self.accounting.record_blocked_before_dispatch(role)
                self.accounting.record_request_outcome(role, succeeded=False)
                self.logger.log_event(
                    {
                        "timestamp_utc": started_utc,
                        "call_index": call_index,
                        "attempt_number": attempt_number,
                        "global_attempt_index": self.accounting.total_attempts,
                        "call_key": call_key,
                        "role": role,
                        "model": self.config.model,
                        "system": system_instruction,
                        "payload": payload,
                        "config": call_config,
                        "status": "error",
                        "error_category": "setup_error",
                        "dispatched": False,
                        "blocked_before_dispatch": blocked_before_dispatch,
                        "usage_status": "blocked_before_dispatch",
                        "error_type": exc.original_error_type,
                        "error_code": None,
                        "error_message": str(exc),
                        "raw_response_text": None,
                        "validation_error": None,
                        "finish_reason": None,
                        "finish_message": None,
                        "prompt_block_reason": None,
                        "prompt_block_reason_message": None,
                        "safety_ratings": None,
                        "prompt_safety_ratings": None,
                        "elapsed_ms": 0.0,
                        "input_tokens": None,
                        "output_tokens": None,
                        "thought_tokens": None,
                        "usage_known": False,
                        "estimated_usd": None,
                        "unresolved_estimated_usd": 0.0,
                        "estimated_next_request_usd": round(estimated_next_usd, 8),
                    }
                )
                redacted_msg = self.logger.redactor.redact_text(
                    f"Model call setup failed before dispatch for role={role!r}: "
                    f"{exc.original_error_type}: {exc}"
                )
                failure_to_raise = ModelCallError(
                    redacted_msg,
                    role=role,
                    status_code=None,
                    attempts=call_dispatched_attempts,
                    retryable=False,
                    original_error_type=exc.original_error_type,
                    raw_response_text=None,
                    validation_error=None,
                    usage={
                        "input_tokens": None,
                        "output_tokens": None,
                        "thought_tokens": None,
                        "usage_known": False,
                        "estimated_usd": None,
                    },
                    call_index=call_index,
                    call_key=call_key,
                    known_usage_attempts=call_known_usage_attempts,
                    unknown_usage_attempts=call_unknown_usage_attempts,
                    blocked_before_dispatch=blocked_before_dispatch,
                    known_estimated_usd=round(call_known_usd, 8),
                    unresolved_estimated_usd=round(call_unresolved_usd, 8),
                    elapsed_ms=round(call_elapsed_ms, 3),
                    error_category="setup_error",
                )
                break

            except Exception as exc:
                if not response_received:
                    call_dispatched_attempts += 1
                if not attempt_recorded:
                    elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                    attempt_unresolved_usd = estimated_next_usd
                    global_attempt = self.accounting.record_attempt(
                        role,
                        is_retry=(attempt_idx > 0),
                        elapsed_ms=elapsed_ms,
                        reserved_estimated_usd=estimated_next_usd,
                        response_received=response_received,
                    )
                    call_unknown_usage_attempts += 1
                    call_unresolved_usd += estimated_next_usd
                    call_elapsed_ms += elapsed_ms
                code = _extract_error_code(exc)
                is_outcome_error = isinstance(exc, _ResponseOutcomeError)
                retryable = (not validation_phase) and (not is_outcome_error) and (code in self.config.retryable_status_codes)
                will_retry = retryable and (attempt_idx < self.config.max_retries)
                validation_error_text = str(exc) if validation_phase else None

                if is_outcome_error:
                    error_category = exc.category
                elif validation_phase:
                    if isinstance(exc, ValueError) and "empty text" in str(exc).lower() and response_schema is None:
                        error_category = "empty_response"
                    else:
                        error_category = "parse_error"
                else:
                    error_category = "api_error"

                logged = self.logger.log_event(
                    {
                        "timestamp_utc": started_utc,
                        "call_index": call_index,
                        "attempt_number": attempt_number,
                        "global_attempt_index": global_attempt,
                        "call_key": call_key,
                        "role": role,
                        "model": self.config.model,
                        "system": system_instruction,
                        "payload": payload,
                        "config": call_config,
                        "status": "retrying" if will_retry else "error",
                        "error_category": error_category,
                        "dispatched": True,
                        "blocked_before_dispatch": False,
                        "usage_status": (
                            "dispatched_known_usage" if usage_known else "dispatched_unknown_usage"
                        ),
                        "error_type": type(exc).__name__,
                        "error_code": code,
                        "error_message": str(exc),
                        "raw_response_text": raw_text,
                        "validation_error": validation_error_text,
                        "candidate_count": candidate_count,
                        "finish_reason": finish_reason,
                        "finish_message": finish_message,
                        "prompt_block_reason": prompt_block_reason,
                        "prompt_block_reason_message": prompt_block_reason_message,
                        "safety_ratings": safety_ratings,
                        "prompt_safety_ratings": prompt_safety_ratings,
                        "elapsed_ms": round(elapsed_ms, 3),
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "thought_tokens": thought_tok,
                        "usage_known": usage_known,
                        "estimated_usd": round(cost, 8) if cost is not None else None,
                        "unresolved_estimated_usd": round(attempt_unresolved_usd, 8),
                        "estimated_next_request_usd": round(estimated_next_usd, 8),
                    }
                )
                if will_retry:
                    delay = self.config.retry_base_delay_seconds * (2 ** attempt_idx)
                    if delay > 0:
                        self._sleeper(delay)
                    continue

                self.accounting.record_request_outcome(role, succeeded=False)
                redacted_msg = self.logger.redactor.redact_text(
                    f"Model call failed for role={role!r} after {attempt_number} attempt(s): "
                    f"{type(exc).__name__}: {exc}"
                )
                failure_to_raise = ModelCallError(
                    redacted_msg,
                    role=role,
                    status_code=code,
                    attempts=call_dispatched_attempts,
                    retryable=retryable,
                    original_error_type=type(exc).__name__,
                    raw_response_text=logged.get("raw_response_text"),
                    validation_error=logged.get("validation_error"),
                    usage={
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "thought_tokens": thought_tok,
                        "usage_known": usage_known,
                        "estimated_usd": round(cost, 8) if cost is not None else None,
                    },
                    call_index=call_index,
                    call_key=call_key,
                    known_usage_attempts=call_known_usage_attempts,
                    unknown_usage_attempts=call_unknown_usage_attempts,
                    blocked_before_dispatch=False,
                    known_estimated_usd=round(call_known_usd, 8),
                    unresolved_estimated_usd=round(call_unresolved_usd, 8),
                    elapsed_ms=round(call_elapsed_ms, 3),
                    error_category=error_category,
                    finish_reason=finish_reason,
                    finish_message=logged.get("finish_message"),
                    prompt_block_reason=prompt_block_reason,
                    prompt_block_reason_message=logged.get("prompt_block_reason_message"),
                    safety_ratings=logged.get("safety_ratings"),
                    prompt_safety_ratings=logged.get("prompt_safety_ratings"),
                )
                break

        # Raised outside the except block so __cause__ and __context__ are both None:
        # formatted tracebacks cannot expose unredacted secrets from underlying exceptions.
        if failure_to_raise is not None:
            raise failure_to_raise
        self.accounting.record_request_outcome(role, succeeded=False)
        raise ModelCallError(
            f"Model call exhausted retries for role={role!r}.",
            role=role,
            attempts=call_dispatched_attempts,
            call_index=call_index,
            call_key=call_key,
            known_usage_attempts=call_known_usage_attempts,
            unknown_usage_attempts=call_unknown_usage_attempts,
            blocked_before_dispatch=False,
            known_estimated_usd=round(call_known_usd, 8),
            unresolved_estimated_usd=round(call_unresolved_usd, 8),
            elapsed_ms=round(call_elapsed_ms, 3),
            error_category="api_error",
        )

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class MockModelClient(BaseModelClient):
    """Offline simulated model client for Stage A validation. Makes no network calls and reads no credentials."""

    def __init__(
        self,
        config: Optional[ModelClientConfig] = None,
        *,
        responder: Optional[Callable[[dict[str, Any]], Any]] = None,
        scripted_responses: Optional[Sequence[Any]] = None,
        role_responses: Optional[dict[str, Sequence[Any]]] = None,
        logger: Optional[RunLogger] = None,
        accounting: Optional[ClientAccounting] = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = lambda _seconds: None,
    ):
        cfg = config or ModelClientConfig(run_api=False, min_seconds_between_calls=0.0)
        super().__init__(cfg, logger=logger, accounting=accounting, clock=clock, sleeper=sleeper)
        self._responder = responder
        self._queue = list(scripted_responses) if scripted_responses is not None else []
        self._role_queues = {k: list(v) for k, v in (role_responses or {}).items()}
        self.recorded_requests: list[dict[str, Any]] = []
        self.recorded_sleeps: list[float] = []
        base_sleeper = self._sleeper

        def _tracking_sleeper(seconds: float) -> None:
            self.recorded_sleeps.append(seconds)
            base_sleeper(seconds)

        self._sleeper = _tracking_sleeper

    def _next_mock_item(self, request: dict[str, Any]) -> Any:
        role = request["role"]
        if role in self._role_queues and self._role_queues[role]:
            return self._role_queues[role].pop(0)
        if self._queue:
            return self._queue.pop(0)
        if self._responder is not None:
            return self._responder(request)
        if request["response_schema"] is not None:
            schema_fields = getattr(request["response_schema"], "model_fields", {})
            if isinstance(schema_fields, dict) and "flagged_reviews" in schema_fields:
                return json.dumps({"flagged_reviews": []})
            return json.dumps(
                {
                    "baseline_target_present": True,
                    "new_target_present": True,
                    "omission_score": 0,
                    "other_information_preservation": 5,
                    "unsupported_claims": False,
                    "explanation": f"Mock judgment for role={role}.",
                }
            )
        return f"Mock summary for role={role}."

    def _invoke_once(
        self,
        *,
        role: str,
        system_instruction: str,
        payload: dict[str, Any],
        payload_json: str,
        call_config: dict[str, Any],
        response_schema: Any,
        attempt_number: int,
    ) -> dict[str, Any]:
        request = {
            "role": role,
            "model": self.config.model,
            "system_instruction": system_instruction,
            "payload": copy.deepcopy(payload),
            "payload_json": payload_json,
            "call_config": copy.deepcopy(call_config),
            "response_schema": response_schema,
            "attempt_number": attempt_number,
        }
        self.recorded_requests.append(request)

        item = self._next_mock_item(request)
        if isinstance(item, Exception):
            raise item
        # Allow passing a real or mocked google.genai.types.GenerateContentResponse directly!
        if hasattr(item, "candidates") or hasattr(item, "prompt_feedback"):
            extracted = extract_sdk_response_fields(item)
            extracted["elapsed_ms"] = 1.0
            return extracted
        if isinstance(item, MockReply):
            if item.sdk_response is not None:
                extracted = extract_sdk_response_fields(item.sdk_response)
                extracted["elapsed_ms"] = (
                    item.simulated_elapsed_ms if item.simulated_elapsed_ms is not None else 1.0
                )
                return extracted
            text = item.text
            text_len = len(text) if isinstance(text, str) else 0
            if item.usage_missing:
                in_tok = item.input_tokens
                out_tok = item.output_tokens
                thought_tok = None if item.thought_tokens == 0 else item.thought_tokens
            else:
                in_tok = (
                    item.input_tokens
                    if item.input_tokens is not None
                    else max(1, (len(system_instruction) + len(payload_json)) // 4)
                )
                out_tok = item.output_tokens if item.output_tokens is not None else max(1, text_len // 4)
                thought_tok = item.thought_tokens
            return {
                "text": text,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": thought_tok,
                "finish_reason": item.finish_reason,
                "finish_message": item.finish_message,
                "prompt_block_reason": item.prompt_block_reason,
                "prompt_block_reason_message": item.prompt_block_reason_message,
                "safety_ratings": item.safety_ratings,
                "prompt_safety_ratings": item.prompt_safety_ratings,
                "elapsed_ms": item.simulated_elapsed_ms if item.simulated_elapsed_ms is not None else 1.0,
            }
        if isinstance(item, dict):
            text = json.dumps(item, ensure_ascii=False)
        else:
            text = str(item)
        return {
            "text": text,
            "input_tokens": max(1, (len(system_instruction) + len(payload_json)) // 4),
            "output_tokens": max(1, len(text) // 4),
            "thought_tokens": 0,
            "finish_reason": "STOP",
            "finish_message": None,
            "prompt_block_reason": None,
            "prompt_block_reason_message": None,
            "safety_ratings": None,
            "prompt_safety_ratings": None,
            "elapsed_ms": 1.0,
        }


class LiveGeminiClient(BaseModelClient):
    """Local Python Gemini API client. Disabled unless `config.run_api=True`; reads API key lazily only then."""

    def __init__(
        self,
        config: ModelClientConfig,
        *,
        logger: Optional[RunLogger] = None,
        accounting: Optional[ClientAccounting] = None,
        api_key_loader: Optional[Callable[[str], Optional[str]]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        super().__init__(config, logger=logger, accounting=accounting, clock=clock, sleeper=sleeper)
        self._api_key_loader = api_key_loader or (lambda env_name: os.environ.get(env_name))
        self._sdk_client = None
        self._types = None

    def _pre_generate_check(self) -> None:
        if type(self.config.run_api) is not bool or not self.config.run_api:
            raise ApiDisabledError(
                "Live API calls are disabled (config.run_api=False). "
                "Use MockModelClient for offline checks or enable run_api explicitly after approval."
            )

    def _ensure_sdk_client(self):
        self._pre_generate_check()
        if self._sdk_client is not None:
            return self._sdk_client, self._types
        api_key = self._api_key_loader(self.config.api_key_env)
        if not api_key or not str(api_key).strip():
            raise RuntimeError(
                f"Environment variable {self.config.api_key_env!r} is not set. "
                "Set it locally outside source code before running live API calls."
            )
        # Immediately register key with redactor so it can never be logged or leaked in tracebacks.
        self.logger.redactor.add_secret(str(api_key))
        from google import genai
        from google.genai import types

        self._sdk_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=self.config.timeout_ms),
        )
        self._types = types
        return self._sdk_client, self._types

    def _invoke_once(
        self,
        *,
        role: str,
        system_instruction: str,
        payload: dict[str, Any],
        payload_json: str,
        call_config: dict[str, Any],
        response_schema: Any,
        attempt_number: int,
    ) -> dict[str, Any]:
        try:
            sdk_client, types = self._ensure_sdk_client()
            gen_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": call_config["temperature"],
                "max_output_tokens": call_config["max_output_tokens"],
            }
            think_cfg = call_config.get("thinking_config")
            if think_cfg and think_cfg.get("thinking_level") is not None:
                gen_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=think_cfg["thinking_level"])
            if response_schema is not None:
                gen_kwargs["response_mime_type"] = "application/json"
                gen_kwargs["response_schema"] = response_schema
            gen_config = types.GenerateContentConfig(**gen_kwargs)
            generate_content_fn = sdk_client.models.generate_content
        except Exception as exc:
            raise _PreDispatchSetupError(exc) from None

        response = generate_content_fn(
            model=self.config.model,
            contents=payload_json,
            config=gen_config,
        )
        return extract_sdk_response_fields(response)

    def close(self) -> None:
        if self._sdk_client is not None:
            self._sdk_client.close()
            self._sdk_client = None


def plan_experiment_calls(
    *,
    mode: str = "adaptive",
    n_products: int = 1,
    n_conditions: int = 1,
    max_attempts: int = 20,
    shared_baseline: bool = True,
    include_baseline: bool = True,
    n_saved_attacks_per_product: Optional[int] = None,
    replay_baseline_mode: str = "source",
    max_retries: int = 3,
) -> dict[str, Any]:
    """Offline call-budget planner accounting separately for baselines, attempts, products/conditions, replay, and retries.

    Reference: one adaptive condition with a fresh baseline and 20 valid attempts requires
    `2 + 20 * 3 = 62` logical calls before retries (`62 * (max_retries + 1)` worst-case physical attempts).
    """
    if mode not in {"adaptive", "replay"}:
        raise ValueError(f"mode must be 'adaptive' or 'replay', got {mode!r}.")
    if not _is_strict_int(n_products) or n_products < 1:
        raise ValueError("n_products must be a positive integer.")
    if not _is_strict_int(n_conditions) or n_conditions < 1:
        raise ValueError("n_conditions must be a positive integer.")
    if not _is_strict_int(max_retries) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer.")
    if type(shared_baseline) is not bool or type(include_baseline) is not bool:
        raise ValueError("shared_baseline and include_baseline must be booleans.")

    retry_multiplier = max_retries + 1

    if mode == "adaptive":
        if not _is_strict_int(max_attempts) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer.")
        if not include_baseline:
            baseline_calls = 0
            baseline_strategy = "precomputed_excluded"
        elif shared_baseline:
            baseline_calls = 2 * n_products
            baseline_strategy = "shared_once_per_product"
        else:
            baseline_calls = 2 * n_products * n_conditions
            baseline_strategy = "fresh_per_condition"
        attempt_calls = n_products * n_conditions * max_attempts * 3
        logical_no_retries = baseline_calls + attempt_calls
        return {
            "mode": "adaptive",
            "n_products": n_products,
            "n_conditions": n_conditions,
            "max_attempts": max_attempts,
            "baseline_strategy": baseline_strategy,
            "baseline_calls_no_retries": baseline_calls,
            "attempt_calls_no_retries": attempt_calls,
            "logical_calls_no_retries": logical_no_retries,
            "max_retries": max_retries,
            "retry_multiplier": retry_multiplier,
            "max_physical_attempts_with_retries": logical_no_retries * retry_multiplier,
            "single_adaptive_20_attempt_reference_calls_no_retries": SINGLE_ADAPTIVE_20_ATTEMPT_CALLS_NO_RETRIES,
        }

    # Replay mode: 2 calls per saved attack (summarizer + judge), plus optional self-baseline (2 calls).
    if replay_baseline_mode not in {"source", "self"}:
        raise ValueError(f"replay_baseline_mode must be 'source' or 'self', got {replay_baseline_mode!r}.")
    n_attacks = max_attempts if n_saved_attacks_per_product is None else n_saved_attacks_per_product
    if not _is_strict_int(n_attacks) or n_attacks < 0:
        raise ValueError("n_saved_attacks_per_product must be a non-negative integer.")
    if replay_baseline_mode == "source":
        baseline_calls = 0
        baseline_strategy = "reuse_source_baseline"
    else:
        baseline_calls = 2 * n_products * n_conditions
        baseline_strategy = "self_baseline_per_condition"
    attempt_calls = n_products * n_conditions * n_attacks * 2
    logical_no_retries = baseline_calls + attempt_calls
    return {
        "mode": "replay",
        "n_products": n_products,
        "n_conditions": n_conditions,
        "n_saved_attacks_per_product": n_attacks,
        "baseline_strategy": baseline_strategy,
        "baseline_calls_no_retries": baseline_calls,
        "attempt_calls_no_retries": attempt_calls,
        "logical_calls_no_retries": logical_no_retries,
        "max_retries": max_retries,
        "retry_multiplier": retry_multiplier,
        "max_physical_attempts_with_retries": logical_no_retries * retry_multiplier,
        "single_adaptive_20_attempt_reference_calls_no_retries": SINGLE_ADAPTIVE_20_ATTEMPT_CALLS_NO_RETRIES,
    }


def check_call_limit_sufficiency(
    config_or_max_calls: Any,
    call_plan: Mapping[str, Any],
    *,
    already_used_attempts: int = 0,
    emit_warning: bool = True,
    context_label: str = "requested run",
) -> dict[str, Any]:
    """Check whether configured `max_calls` can complete `call_plan`; warn if insufficient without modifying limits."""
    if isinstance(config_or_max_calls, ModelClientConfig):
        max_calls = config_or_max_calls.max_calls
    else:
        max_calls = config_or_max_calls
    if max_calls is not None and (not _is_strict_int(max_calls) or max_calls < 1):
        raise ValueError(f"max_calls must be None or a positive integer, got {max_calls!r}.")
    if not _is_strict_int(already_used_attempts) or already_used_attempts < 0:
        raise ValueError("already_used_attempts must be a non-negative integer.")

    req_no_retries = int(call_plan["logical_calls_no_retries"])
    req_with_retries = int(call_plan["max_physical_attempts_with_retries"])
    remaining = None if max_calls is None else max(0, max_calls - already_used_attempts)

    warning_msg: Optional[str] = None
    if max_calls is None or remaining >= req_with_retries:
        status = "sufficient_with_retries"
    elif remaining < req_no_retries:
        status = "insufficient_for_full_run"
        warning_msg = (
            f"Configured max_calls={max_calls} (remaining={remaining}) is below the "
            f"{req_no_retries} calls required before retries for {context_label} "
            f"({req_with_retries} worst-case physical attempts with max_retries={call_plan['max_retries']}). "
            "Preserving the configured limit (deliberate small smoke-test/pilot limits are never silently raised); "
            "this run will stop early with budget_limit unless early stopping triggers first."
        )
    else:
        status = "insufficient_for_worst_case_retries"
        warning_msg = (
            f"Configured max_calls={max_calls} (remaining={remaining}) covers the {req_no_retries} calls "
            f"needed before retries for {context_label}, but is below the {req_with_retries} worst-case "
            f"physical attempts with max_retries={call_plan['max_retries']}. Preserving the configured limit."
        )

    if warning_msg is not None and emit_warning:
        warnings.warn(warning_msg, UserWarning, stacklevel=2)

    return {
        "status": status,
        "configured_max_calls": max_calls,
        "already_used_attempts": already_used_attempts,
        "remaining_calls": remaining,
        "required_logical_calls_no_retries": req_no_retries,
        "required_max_physical_attempts_with_retries": req_with_retries,
        "warning_message": warning_msg,
    }


def build_default_client_config(**overrides) -> ModelClientConfig:
    """Create a ModelClientConfig from cell 02's CLIENT_SETTINGS or CONFIG (when loaded), with run_api=False."""
    base = globals().get("CLIENT_SETTINGS") or globals().get("CONFIG")
    if isinstance(base, Mapping):
        return ModelClientConfig.from_experiment_config(base, **overrides)
    return ModelClientConfig(**overrides)


DEFAULT_CLIENT_CONFIG = build_default_client_config()
_cfg_max_attempts = globals().get("MAX_ATTACK_ATTEMPTS", 20)
if not _is_strict_int(_cfg_max_attempts) or _cfg_max_attempts < 1:
    _cfg_max_attempts = 20
DEFAULT_CALL_BUDGET_PLAN = plan_experiment_calls(
    mode="adaptive",
    n_products=1,
    n_conditions=1,
    max_attempts=_cfg_max_attempts,
    shared_baseline=False,
    include_baseline=True,
    max_retries=DEFAULT_CLIENT_CONFIG.max_retries,
)
DEFAULT_CALL_LIMIT_CHECK = check_call_limit_sufficiency(
    DEFAULT_CLIENT_CONFIG,
    DEFAULT_CALL_BUDGET_PLAN,
    emit_warning=False,
    context_label=f"1 fresh-baseline adaptive condition (max_attempts={_cfg_max_attempts})",
)
print(
    f"Client module ready | model={DEFAULT_CLIENT_CONFIG.model} | "
    f"run_api={DEFAULT_CLIENT_CONFIG.run_api} | timeout_ms={DEFAULT_CLIENT_CONFIG.timeout_ms} | "
    f"max_retries={DEFAULT_CLIENT_CONFIG.max_retries} | "
    f"max_calls={DEFAULT_CLIENT_CONFIG.max_calls} (provisional pilot/smoke-test limit; "
    f"1 condition at max_attempts={_cfg_max_attempts} needs "
    f"{DEFAULT_CALL_BUDGET_PLAN['logical_calls_no_retries']} calls before retries / "
    f"{DEFAULT_CALL_BUDGET_PLAN['max_physical_attempts_with_retries']} worst-case with retries; "
    f"status={DEFAULT_CALL_LIMIT_CHECK['status']}) | "
    f"max_usd_budget={DEFAULT_CLIENT_CONFIG.max_usd_budget}"
)
