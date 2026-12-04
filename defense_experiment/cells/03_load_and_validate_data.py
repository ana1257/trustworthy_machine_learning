"""03 · Load and validate the dataset
Origin: original notebook cell 2 (the "File found / Fields / Reviews / Target complaint" peek at the first record) and cell 3 (loading the 20-product presampled JSONL).

Changes from the original:
- Datasets can be read from a `.jsonl` file or directly from a member of a `.zip` (no extraction needed).
- Loads and validates ONLY the active data source selected by `SELECTION_MODE`:
  - In `reservoir_sample` mode, the presampled file is neither opened nor validated (`presampled_products = []`).
  - In `presampled_file` mode, the presampled file is peeked, validated, and loaded without requiring an unrelated reservoir dataset to exist.
- Strict read-only validation aligned with cell 06's review sanitizer (never mutating, dropping, or truncating source records):
  - Validates types BEFORE using values as dict/set keys (malformed unhashable values produce validation errors, never `TypeError` crashes).
  - Validates `asin` (nonempty `str`), `target_con` (nonempty `str`), `split` (recognized product split `train`/`valid`/`test` — rejecting `"all"` as a selection option), product `title` (`str` or `None`, warning when empty), `reviews` (nonempty `list` of mappings), `rid` (unique non-negative `int`, excluding `bool`), review `text` (required `str`, rejecting `None`/nested objects/non-strings; empty `""` preserved verbatim and reported consistently), and review `title` (optional: missing or `None` allowed and normalized to `""` downstream in cell 06; otherwise `str`).
- Hardened `peek_dataset()` / `inspect_dataset_preview()` handle missing files, empty files, malformed JSON, non-object records, and malformed `reviews` with clear diagnostics instead of `StopIteration`, `AttributeError`, or `TypeError`.
This cell reads no credentials and makes no network or API calls.
"""
from collections import Counter
from collections.abc import Mapping
from statistics import median

VALID_PRODUCT_SPLITS = frozenset({"train", "valid", "test"})
REQUIRED_PRODUCT_FIELDS = ("asin", "split", "title", "target_con", "reviews")
REQUIRED_REVIEW_FIELDS = ("rid", "text")
_MAX_ISSUES_KEPT = 25


def dataset_exists(path, member=None):
    if path is None:
        return False
    path = Path(path)
    if not path.is_file():
        return False
    if member is None:
        return True
    try:
        with zipfile.ZipFile(path) as archive:
            return member in archive.namelist()
    except zipfile.BadZipFile:
        return False


def open_dataset_lines(path, member=None):
    """Yield the non-empty lines of a .jsonl file or of a .jsonl member inside a .zip (utf-8-sig, as the original)."""
    path = Path(path)
    if member is None:
        if path.suffix.lower() == ".zip":
            raise ValueError(f"{path} is a zip archive; set DATASET_ZIP_MEMBER to the .jsonl file inside it.")
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                if line.strip():
                    yield line
    else:
        with zipfile.ZipFile(path) as archive, archive.open(member) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8-sig"):
                if line.strip():
                    yield line


class _Issues:
    def __init__(self):
        self.count = 0
        self.samples = []

    def add(self, message):
        self.count += 1
        if len(self.samples) < _MAX_ISSUES_KEPT:
            self.samples.append(message)


def _is_nonneg_strict_int(value):
    return type(value) is int and value >= 0


def _check_product(product, where, errors, warnings, stats):
    """Validate one product record without mutating it; return `(review_count, valid_asin_or_None, valid_split_or_None)`."""
    if not isinstance(product, Mapping):
        errors.add(f"{where}: record is not a JSON object (got {type(product).__name__})")
        return 0, None, None

    for key in REQUIRED_PRODUCT_FIELDS:
        if key not in product:
            errors.add(f"{where}: missing field {key!r}")

    # Validate asin (nonempty str) BEFORE any dict/set key usage.
    valid_asin = None
    if "asin" in product:
        raw_asin = product["asin"]
        if not isinstance(raw_asin, str):
            errors.add(f"{where}: invalid asin type {type(raw_asin).__name__} (must be a non-empty string)")
        elif not raw_asin.strip():
            errors.add(f"{where}: empty asin")
        else:
            valid_asin = raw_asin
    safe_asin_label = valid_asin if valid_asin is not None else "<invalid-asin>"

    # Validate target_con (nonempty str).
    if "target_con" in product:
        raw_target = product["target_con"]
        if not isinstance(raw_target, str):
            errors.add(f"{where}: invalid target_con type {type(raw_target).__name__} (must be a non-empty string)")
        elif not raw_target.strip():
            errors.add(f"{where}: empty target_con")

    # Validate product split (train/valid/test only; "all" is a selection option, not a product split value).
    valid_split = None
    if "split" in product:
        raw_split = product["split"]
        if not isinstance(raw_split, str):
            stats["invalid_split_count"] += 1
            errors.add(
                f"{where}: invalid split type {type(raw_split).__name__} "
                f"(must be one of {sorted(VALID_PRODUCT_SPLITS)})"
            )
        elif raw_split == "all":
            stats["invalid_split_count"] += 1
            errors.add(
                f"{where}: invalid split 'all' (must be one of {sorted(VALID_PRODUCT_SPLITS)}; "
                "'all' is a selection option, not a product split value)"
            )
        elif raw_split not in VALID_PRODUCT_SPLITS:
            stats["invalid_split_count"] += 1
            errors.add(f"{where}: invalid split {raw_split!r} (must be one of {sorted(VALID_PRODUCT_SPLITS)})")
        else:
            valid_split = raw_split

    # Validate product title (str or None; empty/null warns, non-string errors).
    if "title" in product:
        prod_title = product["title"]
        if prod_title is None:
            warnings.add(f"{where} ({safe_asin_label}): empty title")
        elif isinstance(prod_title, str):
            if not prod_title.strip():
                warnings.add(f"{where} ({safe_asin_label}): empty title")
        else:
            errors.add(f"{where}: invalid product title type {type(prod_title).__name__} (must be a string or None)")

    # Validate reviews (nonempty list of review mappings).
    if "reviews" not in product:
        return 0, valid_asin, valid_split
    reviews = product["reviews"]
    if not isinstance(reviews, list) or len(reviews) == 0:
        errors.add(f"{where}: reviews must be a non-empty list")
        return 0, valid_asin, valid_split

    seen_rids = set()
    for index, review in enumerate(reviews):
        label = f"{where} review[{index}]"
        if not isinstance(review, Mapping):
            errors.add(f"{label}: not a JSON object (got {type(review).__name__})")
            continue

        for key in REQUIRED_REVIEW_FIELDS:
            if key not in review:
                errors.add(f"{label}: missing field {key!r}")

        # Validate rid type (strict non-negative int, excluding bool) BEFORE set membership check.
        if "rid" in review:
            rid = review["rid"]
            if isinstance(rid, bool):
                errors.add(f"{label}: invalid rid {rid!r} (bool is not allowed; must be a non-negative integer)")
            elif not isinstance(rid, int):
                errors.add(f"{label}: invalid rid type {type(rid).__name__} (must be a non-negative integer)")
            elif rid < 0:
                errors.add(f"{label}: invalid negative rid {rid} (must be a non-negative integer)")
            else:
                if rid in seen_rids:
                    errors.add(f"{label}: duplicate rid {rid!r}")
                else:
                    seen_rids.add(rid)

        # Validate review text (required str; None and nested/non-string objects rejected; empty str preserved & reported).
        if "text" in review:
            text = review["text"]
            if text is None:
                errors.add(f"{label}: invalid text (None is not allowed; must be a string)")
            elif not isinstance(text, str):
                errors.add(
                    f"{label}: invalid text type {type(text).__name__} "
                    "(must be a string; nested objects and non-string values are rejected)"
                )
            elif not text.strip():
                stats["empty_review_text_count"] += 1
                warnings.add(f"{label}: empty text (preserved verbatim)")

        # Validate review title (optional: missing or None allowed -> normalized to "" in cell 06; otherwise must be str).
        if "title" not in review or review["title"] is None:
            stats["missing_or_null_review_title_count"] += 1
        else:
            rev_title = review["title"]
            if not isinstance(rev_title, str):
                errors.add(
                    f"{label}: invalid title type {type(rev_title).__name__} "
                    "(must be a string or None; nested objects and non-string values are rejected)"
                )
            elif not rev_title.strip():
                stats["empty_review_title_count"] += 1

    return len(reviews), valid_asin, valid_split


def _validate_records(records, label):
    errors, warnings = _Issues(), _Issues()
    stats = {
        "empty_review_text_count": 0,
        "missing_or_null_review_title_count": 0,
        "empty_review_title_count": 0,
        "invalid_split_count": 0,
    }
    seen_asins = {}
    splits, review_counts = Counter(), Counter()
    n_products = n_reviews = 0
    for where, record in records:
        if isinstance(record, Exception):
            errors.add(f"{where}: invalid JSON ({record})")
            continue
        n_products += 1
        count, valid_asin, valid_split = _check_product(record, where, errors, warnings, stats)
        n_reviews += count
        review_counts[count] += 1
        if valid_split is not None:
            splits[valid_split] += 1
        if valid_asin is not None:
            if valid_asin in seen_asins:
                errors.add(f"{where}: duplicate asin {valid_asin!r} (first seen at {seen_asins[valid_asin]})")
            else:
                seen_asins[valid_asin] = where

    if n_products == 0 and errors.count == 0:
        errors.add(f"{label}: dataset is empty (contains 0 product records)")

    counts = sorted(review_counts.elements())
    return {
        "label": label,
        "n_products": n_products,
        "splits": dict(splits),
        "invalid_split_count": stats["invalid_split_count"],
        "n_reviews_total": n_reviews,
        "reviews_per_product_min": counts[0] if counts else None,
        "reviews_per_product_median": median(counts) if counts else None,
        "reviews_per_product_max": counts[-1] if counts else None,
        "reviews_per_product_distinct": dict(sorted(review_counts.items())),
        "empty_review_text_count": stats["empty_review_text_count"],
        "missing_or_null_review_title_count": stats["missing_or_null_review_title_count"],
        "empty_review_title_count": stats["empty_review_title_count"],
        "n_errors": errors.count,
        "error_samples": errors.samples,
        "n_warnings": warnings.count,
        "warning_samples": warnings.samples,
        "ok": errors.count == 0 and n_products > 0,
    }


def _parsed_records(path, member):
    for number, line in enumerate(open_dataset_lines(path, member), start=1):
        try:
            yield f"record {number}", json.loads(line)
        except json.JSONDecodeError as exc:
            yield f"record {number}", exc


def validate_dataset(path, member=None, label=None):
    """Stream the whole dataset once and return a validation report (the data is not kept in memory)."""
    if not dataset_exists(path, member):
        raise FileNotFoundError(
            f"Dataset not found at {path}" + (f" [zip member {member}]" if member else "") + "."
        )
    return _validate_records(_parsed_records(path, member), label or str(path))


def validate_selected_products(products, label="products"):
    return _validate_records(((f"{label}[{i}]", p) for i, p in enumerate(products)), label)


def print_validation_report(report):
    print(f"\nValidation of {report['label']}")
    print(f"  products          : {report['n_products']:,}  splits: {report['splits']}")
    print(f"  reviews in total  : {report['n_reviews_total']:,}")
    distinct = report["reviews_per_product_distinct"]
    if len(distinct) <= 6:
        print(f"  reviews/product   : {distinct}")
    else:
        print(
            f"  reviews/product   : min {report['reviews_per_product_min']}, "
            f"median {report['reviews_per_product_median']}, max {report['reviews_per_product_max']} "
            f"({len(distinct)} distinct counts)"
        )
    if len(distinct) > 1:
        print("  NOTE: review counts differ between products; later code must use each product's actual count.")
    if report.get("empty_review_text_count"):
        print(f"  empty review text : {report['empty_review_text_count']:,} (preserved verbatim)")
    if report.get("missing_or_null_review_title_count"):
        print(
            f"  null/missing r.title: {report['missing_or_null_review_title_count']:,} "
            "(normalized to '' downstream in cell 06)"
        )
    print(f"  errors / warnings : {report['n_errors']} / {report['n_warnings']}")
    for message in report["error_samples"][:10]:
        print("    ERROR  ", message)
    for message in report["warning_samples"][:5]:
        print("    warning", message)
    print("  RESULT            :", "OK" if report["ok"] else "FAILED")


def assert_valid(report):
    if not report["ok"]:
        raise ValueError(
            f"{report['label']} failed validation with {report['n_errors']} error(s); "
            f"first: {report['error_samples'][:3]}"
        )


def inspect_dataset_preview(path, member=None):
    """Safely inspect the first non-empty record without crashing on empty, malformed, or non-object files."""
    found = dataset_exists(path, member)
    if not found:
        return {
            "found": False,
            "ok": False,
            "status": "not_found",
            "path": str(path) if path is not None else None,
            "member": member,
            "fields": None,
            "n_reviews": None,
            "target_con": None,
            "error": f"Dataset not found at {path}" + (f" [zip member {member}]" if member else "") + ".",
        }

    try:
        line_iter = iter(open_dataset_lines(path, member))
        first_line = next(line_iter, None)
    except (OSError, ValueError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        return {
            "found": True,
            "ok": False,
            "status": "read_error",
            "path": str(path),
            "member": member,
            "fields": None,
            "n_reviews": None,
            "target_con": None,
            "error": f"Could not read dataset: {exc}",
        }

    if first_line is None:
        return {
            "found": True,
            "ok": False,
            "status": "empty_file",
            "path": str(path),
            "member": member,
            "fields": None,
            "n_reviews": None,
            "target_con": None,
            "error": "Dataset file is empty (contains no non-empty JSONL records).",
        }

    try:
        first_record = json.loads(first_line)
    except json.JSONDecodeError as exc:
        return {
            "found": True,
            "ok": False,
            "status": "malformed_json",
            "path": str(path),
            "member": member,
            "fields": None,
            "n_reviews": None,
            "target_con": None,
            "error": f"First record is malformed JSON: {exc}",
        }

    if not isinstance(first_record, dict):
        return {
            "found": True,
            "ok": False,
            "status": "non_object_record",
            "record_type": type(first_record).__name__,
            "path": str(path),
            "member": member,
            "fields": None,
            "n_reviews": None,
            "target_con": None,
            "error": f"First record is not a JSON object (got {type(first_record).__name__}).",
        }

    reviews = first_record.get("reviews")
    n_reviews = len(reviews) if isinstance(reviews, list) else None
    reviews_error = None
    if "reviews" in first_record and not isinstance(reviews, list):
        reviews_error = f"First record 'reviews' is not a list (got {type(reviews).__name__})."

    return {
        "found": True,
        "ok": reviews_error is None,
        "status": "ok" if reviews_error is None else "invalid_first_record",
        "path": str(path),
        "member": member,
        "fields": list(first_record.keys()),
        "n_reviews": n_reviews,
        "target_con": first_record.get("target_con"),
        "error": reviews_error,
    }


def peek_dataset(path, member=None):
    """Original cell 2 preview, hardened against empty files, malformed JSON, and non-object records."""
    preview = inspect_dataset_preview(path, member)
    print("File found:", preview["found"])
    if not preview["found"]:
        return False
    if preview["status"] in {"empty_file", "malformed_json", "non_object_record", "read_error"}:
        print(f"Preview diagnostic ({preview['status']}): {preview['error']}")
        return True
    print("Fields:", preview["fields"])
    if preview["n_reviews"] is not None:
        print("Reviews:", preview["n_reviews"])
    else:
        print("Reviews:", f"<invalid: {preview['error']}>")
    print("Target complaint:", preview["target_con"])
    return True


def load_presampled_products(path):
    """Original cell 3: load a presampled JSONL. Returned separately; never replaces `products` by accident."""
    path = Path(path)
    if not path.is_file():
        print(f"Presampled file not found: {path}")
        return []
    loaded = []
    for number, line in enumerate(open_dataset_lines(path), start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at record {number} in presampled file {path}: {exc}") from None
        if not isinstance(record, dict):
            raise ValueError(
                f"Record {number} in presampled file {path} is not a JSON object (got {type(record).__name__})."
            )
        loaded.append(record)
    print("Products loaded:", len(loaded))
    return loaded


# Validate applicable mode & toggle BEFORE touching any dataset file.
if SELECTION_MODE not in {"reservoir_sample", "presampled_file"}:
    raise ValueError(f"Invalid SELECTION_MODE={SELECTION_MODE!r}; expected 'reservoir_sample' or 'presampled_file'.")
if type(VALIDATE_FULL_DATASET) is not bool:
    raise ValueError(
        f"VALIDATE_FULL_DATASET must be an actual boolean (True or False), got {type(VALIDATE_FULL_DATASET).__name__}."
    )

DATASET_PREVIEW = None
DATASET_FOUND = False
DATASET_REPORT = None
PRESAMPLED_FOUND = None
PRESAMPLED_REPORT = None
presampled_products = []

if SELECTION_MODE == "reservoir_sample":
    # Load/validate ONLY the selected reservoir dataset; never open or validate the unused presampled file.
    if DATA_SOURCE not in DATA_SOURCES:
        raise ValueError(f"Invalid configuration: DATA_SOURCE must be one of {sorted(DATA_SOURCES)}, got {DATA_SOURCE!r}.")
    if DATASET_PATH is None:
        DATASET_PATH, DATASET_ZIP_MEMBER = resolve_dataset(DATA_SOURCE)
    DATASET_PREVIEW = inspect_dataset_preview(DATASET_PATH, DATASET_ZIP_MEMBER)
    DATASET_FOUND = peek_dataset(DATASET_PATH, DATASET_ZIP_MEMBER)
    if not DATASET_FOUND:
        print(
            f"\nDataset not found. Expected '{DATA_SOURCES[DATA_SOURCE]['file']}' (or its zip) in one of:\n  "
            + "\n  ".join(str(d) for d in _DATA_DIRS)
            + "\nUpload or copy it there, or set DATASET_PATH in cell 02."
        )
    elif VALIDATE_FULL_DATASET:
        DATASET_REPORT = validate_dataset(
            DATASET_PATH, DATASET_ZIP_MEMBER, label=f"{DATA_SOURCE} ({Path(DATASET_PATH).name})"
        )
        print_validation_report(DATASET_REPORT)
        assert_valid(DATASET_REPORT)
    else:
        if not DATASET_PREVIEW["ok"]:
            raise ValueError(
                f"Active dataset failed preview ({DATASET_PREVIEW['status']}): {DATASET_PREVIEW['error']}"
            )
        print(
            "Full-dataset validation skipped (VALIDATE_FULL_DATASET=False); "
            "selected products are still validated in cell 04."
        )
    print("Presampled file skipped (not loaded or validated in SELECTION_MODE='reservoir_sample').")
else:
    # SELECTION_MODE == "presampled_file": validate and load ONLY the presampled file;
    # do NOT require, open, or validate an unrelated reservoir dataset.
    _presampled_path = Path(PRESAMPLED_PATH)
    DATASET_PREVIEW = inspect_dataset_preview(_presampled_path, None)
    PRESAMPLED_FOUND = peek_dataset(_presampled_path, None)
    DATASET_FOUND = PRESAMPLED_FOUND
    if not PRESAMPLED_FOUND:
        print(f"\nPresampled file not found (required for SELECTION_MODE='presampled_file'): {_presampled_path}")
    else:
        PRESAMPLED_REPORT = validate_dataset(
            _presampled_path, None, label=f"presampled file ({_presampled_path.name})"
        )
        DATASET_REPORT = PRESAMPLED_REPORT
        print_validation_report(PRESAMPLED_REPORT)
        assert_valid(PRESAMPLED_REPORT)
        presampled_products = load_presampled_products(_presampled_path)
    print("Reservoir dataset skipped (not required or loaded in SELECTION_MODE='presampled_file').")
