"""04 · Select products
Origin: original notebook cell 4 (`sample_products`, the call that creates `products`, and the product table) and cell 6 (saving the sample as JSONL).

Changes from the original:
- Validates applicable selection settings and strict Boolean toggles BEFORE product selection or sample export.
- `sample_products` preserves the original reservoir-sampling algorithm and exact random-number sequence so the same dataset, split, size, and seed yield identical products, while safely reporting malformed JSON, non-object records, and invalid product split values even when `VALIDATE_FULL_DATASET=False`.
- If the split has fewer products than `N_PRODUCTS`, the original `ValueError` is raised unchanged; a printed hint explains that SPLIT / N_PRODUCTS / DATA_SOURCE are unresolved decisions. Nothing is substituted silently.
- `SELECTION_MODE='presampled_file'` uses the ENTIRE presampled file explicitly (never silently truncating to `N_PRODUCTS` and never requiring an unrelated reservoir dataset to exist).
- Records effective selection metadata (`SELECTION_METADATA`) separately from requested configuration: selection mode, actual source path and dataset identity, actual product count and split counts, ordered selected ASINs, and seed/provenance when known (explicitly marked `"unknown"` otherwise). Never reports reservoir `N_PRODUCTS`, `SPLIT`, or `SEED` as settings that selected presampled products.
- Sample export (cell 6) goes to `AMASUM_SAMPLES_DIR` (next to run outputs, never modifying `data/`), includes dataset identity and a unique run identifier in the filename, and uses atomic exclusive creation so earlier sample files are never overwritten even under concurrent writers.
- Selected products are always validated before display, export, or downstream cells; reviews are left unmodified in exact source order.
Names consumed by later cells are kept: `products`, `available`, `used_seed`, `sample_source`, `sample_split`, `SELECTION_METADATA`.
This cell reads no credentials and makes no network or API calls.
"""
import errno
import re


def _dataset_slug(data_source, dataset_path, zip_member=None):
    """Build a filesystem-safe dataset identity string so exports from different datasets never collide."""
    raw_stem = Path(zip_member).stem if zip_member else Path(dataset_path).stem
    parts = [str(data_source)]
    if raw_stem and raw_stem != str(data_source):
        parts.append(raw_stem)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", "__".join(parts)).strip("_") or "dataset"


def build_sample_export_path(
    output_dir,
    *,
    data_source,
    dataset_path,
    split,
    n_products,
    seed,
    zip_member=None,
    run_id=None,
):
    """Return a non-colliding sample JSONL path encoding dataset identity, split, size, seed, and unique run ID."""
    slug = _dataset_slug(data_source, dataset_path, zip_member=zip_member)
    unique_id = run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    return Path(output_dir) / f"amasum_{slug}_{split}_{n_products}_seed_{seed}_{unique_id}.jsonl"


def export_selected_products(selected_products, dest_path):
    """Atomically write selected products to a new JSONL file; refuse overwrites under sequential or concurrent runs."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing sample export: {dest_path}. "
            "Use a new unique run_id or destination path to preserve earlier samples."
        )
    payload_text = "".join(json.dumps(product, ensure_ascii=False) + "\n" for product in selected_products)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_path.open("x", encoding="utf-8") as handle:
            handle.write(payload_text)
        try:
            # os.link atomically creates dest_path and fails with FileExistsError if another writer won the race.
            os.link(tmp_path, dest_path)
            return dest_path
        except FileExistsError:
            raise FileExistsError(
                f"Refusing to overwrite existing sample export: {dest_path}. "
                "Use a new unique run_id or destination path to preserve earlier samples."
            ) from None
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                raise FileExistsError(
                    f"Refusing to overwrite existing sample export: {dest_path}. "
                    "Use a new unique run_id or destination path to preserve earlier samples."
                ) from None
            try:
                with dest_path.open("x", encoding="utf-8") as handle:
                    handle.write(payload_text)
                return dest_path
            except FileExistsError:
                raise FileExistsError(
                    f"Refusing to overwrite existing sample export: {dest_path}. "
                    "Use a new unique run_id or destination path to preserve earlier samples."
                ) from None
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def sample_products(dataset_path, n_products, split="valid", seed=None, member=None):
    """Draw a uniform sample without replacement from the chosen split."""
    if type(n_products) is not int or n_products < 1:
        raise ValueError("N_PRODUCTS must be a positive integer.")
    if split not in {"train", "valid", "test", "all"}:
        raise ValueError('SPLIT must be "train", "valid", "test", or "all".')
    if seed is not None and type(seed) is not int:
        raise ValueError("SEED must be None or an integer (excluding bool).")
    if not dataset_exists(dataset_path, member):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Check DATASET_PATH.")

    used_seed = secrets.randbits(32) if seed is None else seed
    rng = random.Random(used_seed)
    selected = []
    eligible_count = 0

    for record_num, line in enumerate(open_dataset_lines(dataset_path, member), start=1):
        try:
            product = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at record {record_num} in {dataset_path}: {exc}") from None
        if not isinstance(product, dict):
            raise ValueError(
                f"Record {record_num} in {dataset_path} is not a JSON object (got {type(product).__name__})."
            )
        prod_split = product.get("split")
        if not isinstance(prod_split, str) or prod_split not in VALID_PRODUCT_SPLITS:
            raise ValueError(
                f"Record {record_num} in {dataset_path} has invalid product split {prod_split!r}; "
                f"expected one of {sorted(VALID_PRODUCT_SPLITS)}."
            )
        if split != "all" and prod_split != split:
            continue
        eligible_count += 1
        if len(selected) < n_products:
            selected.append(product)
            continue

        # Reservoir sampling retains only N_PRODUCTS rows in memory.
        slot = rng.randrange(eligible_count)
        if slot < n_products:
            selected[slot] = product

    if eligible_count < n_products:
        raise ValueError(
            f"Requested {n_products} products, but {split!r} has only "
            f"{eligible_count:,}. Reduce N_PRODUCTS or choose a different split."
        )

    rng.shuffle(selected)
    return selected, eligible_count, used_seed


def validate_selection_settings():
    """Validate applicable selection settings and Boolean toggles BEFORE selection or export."""
    problems = []
    if SELECTION_MODE not in {"reservoir_sample", "presampled_file"}:
        problems.append(f"SELECTION_MODE must be 'reservoir_sample' or 'presampled_file', got {SELECTION_MODE!r}.")
    if type(EXPORT_SAMPLE) is not bool:
        problems.append(f"EXPORT_SAMPLE must be an actual boolean (True or False), got {type(EXPORT_SAMPLE).__name__}.")

    if SELECTION_MODE == "reservoir_sample":
        if not isinstance(DATA_SOURCE, str) or DATA_SOURCE not in DATA_SOURCES:
            problems.append(f"DATA_SOURCE must be one of {sorted(DATA_SOURCES)}, got {DATA_SOURCE!r}.")
        if type(N_PRODUCTS) is not int or N_PRODUCTS < 1:
            problems.append(f"N_PRODUCTS must be a positive integer, got {N_PRODUCTS!r}.")
        if SPLIT not in {"train", "valid", "test", "all"}:
            problems.append('SPLIT must be "train", "valid", "test", or "all".')
        if SEED is not None and type(SEED) is not int:
            problems.append(f"SEED must be None or an integer (excluding bool), got {SEED!r}.")
    elif SELECTION_MODE == "presampled_file":
        if not isinstance(PRESAMPLED_PATH, (str, Path)) or not str(PRESAMPLED_PATH).strip():
            problems.append("PRESAMPLED_PATH must be a non-empty path when SELECTION_MODE='presampled_file'.")
        prov = globals().get("PRESAMPLED_PROVENANCE")
        if prov is not None and not isinstance(prov, dict):
            problems.append("PRESAMPLED_PROVENANCE must be None or a dict.")

    if problems:
        raise ValueError("Invalid selection configuration: " + " ".join(problems))


def build_selection_metadata(
    *,
    selection_mode,
    source_path,
    source_zip_member,
    dataset_identity,
    selected_products,
    selected_report,
    available_eligible_count,
    used_seed=None,
    reservoir_settings=None,
    presampled_provenance=None,
):
    """Record effective selection metadata separately from requested configuration."""
    ordered_asins = [p["asin"] for p in selected_products]
    split_counts = dict(sorted(selected_report["splits"].items()))

    if selection_mode == "reservoir_sample":
        return {
            "selection_mode": "reservoir_sample",
            "source_path": str(source_path),
            "source_zip_member": source_zip_member,
            "dataset_identity": dataset_identity,
            "actual_product_count": len(selected_products),
            "available_eligible_count": available_eligible_count,
            "split_counts": split_counts,
            "selected_asins": ordered_asins,
            "seed": used_seed,
            "seed_status": "known",
            "provenance_status": "known",
            "provenance": {
                "method": "uniform_reservoir_sample_without_replacement",
                **(reservoir_settings or {}),
            },
            "requested_reservoir_settings_applied": True,
        }

    # Presampled mode: NEVER attribute reservoir N_PRODUCTS/SPLIT/SEED to presampled products.
    if isinstance(presampled_provenance, dict) and presampled_provenance:
        prov_seed = presampled_provenance.get("seed")
        seed_known = type(prov_seed) is int
        effective_seed = prov_seed if seed_known else None
        seed_status = "known" if seed_known else "unknown"
        provenance_status = "known"
        provenance = {
            "method": presampled_provenance.get("method", "preselected_external_file"),
            **{k: v for k, v in presampled_provenance.items() if k != "method"},
        }
    else:
        effective_seed = None
        seed_status = "unknown"
        provenance_status = "unknown"
        provenance = {
            "method": "preselected_external_file",
            "detail": (
                "Loaded entire presampled JSONL file as-is; sampling seed and selection provenance are "
                "not verified from file contents and are explicitly marked unknown."
            ),
        }

    return {
        "selection_mode": "presampled_file",
        "source_path": str(source_path),
        "source_zip_member": None,
        "dataset_identity": dataset_identity,
        "actual_product_count": len(selected_products),
        "available_eligible_count": len(selected_products),
        "split_counts": split_counts,
        "selected_asins": ordered_asins,
        "seed": effective_seed,
        "seed_status": seed_status,
        "provenance_status": provenance_status,
        "provenance": provenance,
        "requested_reservoir_settings_applied": False,
    }


validate_selection_settings()

if SELECTION_MODE == "reservoir_sample":
    if DATASET_PATH is None:
        DATASET_PATH, DATASET_ZIP_MEMBER = resolve_dataset(DATA_SOURCE)
    sample_source = DATASET_PATH
    sample_split = SPLIT
    try:
        products, available, used_seed = sample_products(
            sample_source, N_PRODUCTS, sample_split, SEED, member=DATASET_ZIP_MEMBER
        )
    except ValueError as exc:
        if "has only" in str(exc):
            print(
                "HINT: this dataset/split has too few products for N_PRODUCTS. DATA_SOURCE, SPLIT and "
                "N_PRODUCTS are unresolved decisions (cell 02); nothing was changed automatically."
            )
        raise
    print(f"Selected {len(products):,} of {available:,} products from {sample_split!r}.")
    print(f"Seed: {used_seed}")
else:  # "presampled_file": use the ENTIRE presampled file explicitly (never truncated to N_PRODUCTS)
    _presampled_path = Path(PRESAMPLED_PATH)
    if not presampled_products:
        if not dataset_exists(_presampled_path, None):
            raise FileNotFoundError(
                f"SELECTION_MODE='presampled_file' but presampled file was not found at {_presampled_path}."
            )
        PRESAMPLED_REPORT = validate_dataset(
            _presampled_path, None, label=f"presampled file ({_presampled_path.name})"
        )
        DATASET_REPORT = PRESAMPLED_REPORT
        print_validation_report(PRESAMPLED_REPORT)
        assert_valid(PRESAMPLED_REPORT)
        presampled_products = load_presampled_products(_presampled_path)
    if not presampled_products:
        raise FileNotFoundError(
            f"SELECTION_MODE='presampled_file' but no products were loaded from {_presampled_path}."
        )
    products = list(presampled_products)
    available = len(products)
    sample_source = _presampled_path
    sample_split = "presampled"
    _prov = globals().get("PRESAMPLED_PROVENANCE")
    used_seed = _prov.get("seed") if isinstance(_prov, dict) and type(_prov.get("seed")) is int else None
    print(
        f"Using all {len(products)} products from presampled file {_presampled_path.name} "
        "(entire file preserved; reservoir N_PRODUCTS/SPLIT/SEED not applied)."
    )

SELECTED_REPORT = validate_selected_products(products, label="selected products")
print_validation_report(SELECTED_REPORT)
assert_valid(SELECTED_REPORT)

if SELECTION_MODE == "reservoir_sample":
    SELECTION_METADATA = build_selection_metadata(
        selection_mode="reservoir_sample",
        source_path=sample_source,
        source_zip_member=DATASET_ZIP_MEMBER,
        dataset_identity=_dataset_slug(DATA_SOURCE, sample_source, zip_member=DATASET_ZIP_MEMBER),
        selected_products=products,
        selected_report=SELECTED_REPORT,
        available_eligible_count=available,
        used_seed=used_seed,
        reservoir_settings={
            "data_source": DATA_SOURCE,
            "requested_split": sample_split,
            "requested_n_products": N_PRODUCTS,
            "requested_seed": SEED,
        },
    )
else:
    SELECTION_METADATA = build_selection_metadata(
        selection_mode="presampled_file",
        source_path=sample_source,
        source_zip_member=None,
        dataset_identity=_dataset_slug("presampled_file", sample_source),
        selected_products=products,
        selected_report=SELECTED_REPORT,
        available_eligible_count=available,
        used_seed=used_seed,
        presampled_provenance=globals().get("PRESAMPLED_PROVENANCE"),
    )

print(
    f"Effective selection | mode={SELECTION_METADATA['selection_mode']} | "
    f"dataset_identity={SELECTION_METADATA['dataset_identity']} | "
    f"count={SELECTION_METADATA['actual_product_count']} | "
    f"splits={SELECTION_METADATA['split_counts']} | "
    f"seed={SELECTION_METADATA['seed']} ({SELECTION_METADATA['seed_status']}) | "
    f"provenance={SELECTION_METADATA['provenance_status']}"
)

display(pd.DataFrame([
    {
        "ASIN": product["asin"],
        "Split": product["split"],
        "Product": product["title"] or "(title unavailable)",
        "Reviews": len(product["reviews"]),
        "Designated complaint": product["target_con"],
    }
    for product in products
]))

# Original cell 6: save the full sample as a new non-overwriting JSONL file (reservoir mode only).
output_path = None
if EXPORT_SAMPLE and SELECTION_MODE == "reservoir_sample":
    output_path = build_sample_export_path(
        AMASUM_SAMPLES_DIR,
        data_source=DATA_SOURCE,
        dataset_path=sample_source,
        split=sample_split,
        n_products=len(products),
        seed=used_seed,
        zip_member=DATASET_ZIP_MEMBER,
    )
    export_selected_products(products, output_path)
    print(f"Saved {len(products):,} products to {output_path}")
