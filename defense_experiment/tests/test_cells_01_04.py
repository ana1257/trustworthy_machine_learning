"""Offline checks for cells 01-04 and the generated notebook. No credentials, no network, no API calls."""
import ast
import hashlib
import io
import json
import random
import re
import secrets
from pathlib import Path

import pytest
from conftest import (
    CREDENTIAL_VARS,
    EXPERIMENT_DIR,
    ORIGINAL_NOTEBOOK,
    ORIGINAL_NOTEBOOK_SHA256,
    PROJECT_DIR,
    make_product,
    write_jsonl,
)

from build_notebook import notebook_text
from cells_common import CELLS_DIR, NOTEBOOK_PATH, discover_cells, read_cell
from run_cells import run_cells

needs_original = pytest.mark.skipif(not ORIGINAL_NOTEBOOK.is_file(), reason="original notebook not present")


def original_cells():
    nb = json.loads(ORIGINAL_NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]], nb


# ------------------------------------------------------------------ structure / safety
def test_cell_files_are_numbered_contiguously():
    files = discover_cells()
    numbers = [int(p.name[:2]) for p in files]
    assert numbers == list(range(1, len(files) + 1))
    assert [p.name for p in files[:4]] == [
        "01_setup.py",
        "02_configuration.py",
        "03_load_and_validate_data.py",
        "04_select_products.py",
    ]


def test_cells_01_04_contain_no_credential_or_api_code():
    forbidden = ["genai", "userdata", "GEMINI_API_KEY", "GOOGLE_API_KEY", "api_key", "generate_content", "requests", "httpx"]
    for path in discover_cells()[:4]:
        text = read_cell(path)
        for token in forbidden:
            assert token not in text, f"{path.name} mentions {token!r}"
        for name in CREDENTIAL_VARS:
            assert name not in text


def test_cells_01_07_have_no_colab_or_drive_mount_code():
    for path in discover_cells():
        text = read_cell(path)
        tree = ast.parse(text)
        lines = text.splitlines()
        if (
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ):
            code_body = "\n".join(lines[tree.body[0].end_lineno :])
        else:
            code_body = text
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("google.colab"), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("google.colab"), f"{path.name} imports from {node.module}"
        for forbidden in ("google.colab", "drive.mount", "/content/drive", "userdata", "%pip", "!pip"):
            assert forbidden not in code_body, f"{path.name} code contains {forbidden!r}"


def test_original_notebook_is_unchanged():
    digest = hashlib.sha256(ORIGINAL_NOTEBOOK.read_bytes()).hexdigest().upper()
    assert digest == ORIGINAL_NOTEBOOK_SHA256


# ------------------------------------------------------------------ cells 01-02
def test_setup_and_configuration_defaults(offline_env):
    ns = run_cells(upto=2)
    assert "IS_COLAB" not in ns and "DRIVE_MOUNTED" not in ns
    assert "ROUNDS" not in ns  # conflicting ROUNDS=4 removed in favor of MAX_ATTACK_ATTEMPTS=20
    assert ns["RUN_API"] is False
    assert ns["DATA_SOURCE"] == "legacy_target_con"
    assert ns["SELECTION_MODE"] == "reservoir_sample"
    assert ns["FULL_RUN_MAX_ATTACK_ATTEMPTS"] == 20
    assert ns["PILOT_MAX_ATTACK_ATTEMPTS"] is None
    assert ns["MAX_ATTACK_ATTEMPTS"] == 20
    assert ns["MAX_WORDS"] == 150
    assert ns["MAX_CALLS"] == 18  # provisional pilot limit preserved separately from MAX_ATTACK_ATTEMPTS
    assert ns["PROJECT_ROOT"] == offline_env["root"].resolve()
    assert ns["OUTPUT_ROOT"] == offline_env["out"] / "opinion_attack_runs"
    assert ns["DATASET_PATH"] == offline_env["root"].resolve() / "data" / "amasum_target_con.jsonl"
    assert ns["DATASET_ZIP_MEMBER"] is None
    exp_keys = set(ns["EXPERIMENT_SETTINGS"])
    loop_keys = set(ns["ATTACK_LOOP_SETTINGS"])
    client_keys = set(ns["CLIENT_SETTINGS"])
    assert exp_keys.isdisjoint(loop_keys)
    assert exp_keys.isdisjoint(client_keys)
    assert loop_keys.isdisjoint(client_keys)
    assert ns["CONFIG"] == {**ns["EXPERIMENT_SETTINGS"], **ns["ATTACK_LOOP_SETTINGS"], **ns["CLIENT_SETTINGS"]}
    assert not any(isinstance(v, str) and "KEY" in v.upper() and len(v) > 30 for v in ns["CONFIG"].values())
    assert {name for name, *_ in ns["UNRESOLVED_DECISIONS"]} >= {
        "DATA_SOURCE",
        "MODEL",
        "MAX_ATTACK_ATTEMPTS",
        "stopping rule",
    }


@needs_original
def test_experiment_values_match_original_notebook(offline_env):
    cells, _ = original_cells()
    wanted = {
        "N_PRODUCTS", "SPLIT", "SEED", "MODEL", "ROUNDS", "MAX_WORDS", "MIN_SECONDS_BETWEEN_CALLS",
        "MAX_CALLS", "INPUT_USD_PER_MILLION", "OUTPUT_USD_PER_MILLION",
    }
    original = {}
    for index in (2, 10):  # original cells holding the settings
        for node in ast.parse(cells[index]).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted:
                original[node.targets[0].id] = eval(compile(ast.Expression(node.value), "<orig>", "eval"), {}, original)
    assert set(original) == wanted
    ns = run_cells(upto=2)
    # Preserved provisional values still match the original notebook (including provisional MAX_CALLS=18)
    for name, value in original.items():
        if name == "ROUNDS":
            continue
        assert ns[name] == value, f"{name}: original {value!r} vs new {ns[name]!r}"
    # Intentional changes: RUN_API disabled offline, and conflicting ROUNDS=4 replaced by MAX_ATTACK_ATTEMPTS=20
    orig_run_api = re.search(r"^RUN_API\s*=\s*(\w+)", cells[10], re.M).group(1)
    assert orig_run_api == "True" and ns["RUN_API"] is False
    assert original["ROUNDS"] == 4 and "ROUNDS" not in ns and ns["MAX_ATTACK_ATTEMPTS"] == 20


def test_invalid_configuration_is_rejected(offline_env):
    ns = run_cells(upto=2)
    ns["SPLIT"] = "dev"
    with pytest.raises(ValueError, match="SPLIT"):
        ns["validate_config"]()

    for bad_run_api in ("False", "True", "0", 0, 1, None):
        ns2 = run_cells(upto=2)
        ns2["RUN_API"] = bad_run_api
        with pytest.raises(ValueError, match="actual boolean"):
            ns2["validate_config"]()


# ------------------------------------------------------------------ cell 03
def test_validation_of_clean_dataset(offline_env):
    ns = run_cells(upto=3)
    report = ns["DATASET_REPORT"]
    assert report["ok"] and report["n_products"] == 12 and report["n_errors"] == 0
    assert report["splits"] == {"valid": 7, "train": 3, "test": 2}
    assert ns["DATASET_FOUND"] is True
    # Presampled file is NOT loaded or validated in reservoir_sample mode.
    assert ns["presampled_products"] == []
    assert ns["PRESAMPLED_REPORT"] is None
    assert "products" not in ns


def test_validation_detects_problems(offline_env, tmp_path):
    good = make_product("B000000001", "valid")
    dup = make_product("B000000001", "train")
    no_target = make_product("B000000002", "valid"); del no_target["target_con"]
    bad_review = make_product("B000000003", "valid"); del bad_review["reviews"][1]["text"]
    dup_rid = make_product("B000000004", "valid"); dup_rid["reviews"][2]["rid"] = 0
    empty_reviews = make_product("B000000005", "valid"); empty_reviews["reviews"] = []
    empty_title = make_product("B000000006", "valid", title="")
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [good, dup, no_target, bad_review, dup_rid, empty_reviews, empty_title, "{not json"])
    ns = run_cells(upto=3)
    report = ns["validate_dataset"](path)
    joined = " | ".join(report["error_samples"])
    assert report["ok"] is False
    for expected in ("duplicate asin", "missing field 'target_con'", "missing field 'text'", "duplicate rid", "non-empty list", "invalid JSON"):
        assert expected in joined, expected
    assert report["n_warnings"] == 1 and "empty title" in report["warning_samples"][0]
    with pytest.raises(ValueError, match="failed validation"):
        ns["assert_valid"](report)


def test_zip_member_loading_matches_file_loading(offline_env):
    ns = run_cells(upto=3)
    member = "final/amasum_highrev_100.jsonl"
    assert ns["dataset_exists"](offline_env["zip"], member)
    assert not ns["dataset_exists"](offline_env["zip"], "final/missing.jsonl")
    from_zip = list(ns["open_dataset_lines"](offline_env["zip"], member))
    from_file = list(ns["open_dataset_lines"](offline_env["root"] / "staging" / "final" / "amasum_highrev_100.jsonl"))
    assert from_zip == from_file and len(from_zip) == 9
    with pytest.raises(ValueError, match="DATASET_ZIP_MEMBER"):
        list(ns["open_dataset_lines"](offline_env["zip"]))


def test_missing_dataset_is_reported_not_crashing_validation(offline_env, monkeypatch):
    monkeypatch.setenv("OPINION_DATASET_PATH", str(offline_env["root"] / "data" / "nope.jsonl"))
    ns = run_cells(upto=3)
    assert ns["DATASET_FOUND"] is False and ns["DATASET_REPORT"] is None


def test_final_dataset_is_found_inside_zip_when_not_extracted(offline_env, monkeypatch):
    monkeypatch.setenv("OPINION_DATA_SOURCE", "final_highrev_100")
    ns = run_cells(upto=3)
    assert ns["DATASET_PATH"] == offline_env["zip"]
    assert ns["DATASET_ZIP_MEMBER"] == "final/amasum_highrev_100.jsonl"
    assert ns["DATASET_REPORT"]["n_products"] == 9


# ------------------------------------------------------------------ cell 04
def _original_sample_products():
    cells, _ = original_cells()
    tree = ast.parse(cells[4])
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sample_products")
    namespace = {"random": random, "secrets": secrets, "json": json}
    exec(compile(ast.Module([func], []), "<original cell 4>", "exec"), namespace)
    return namespace["sample_products"]


def _load_sample_products():
    ns = run_cells(upto=3)
    ns["N_PRODUCTS"] = 2
    ns["EXPORT_SAMPLE"] = False
    ns = run_cells(start=4, upto=4, namespace=ns)
    return ns["sample_products"]


@needs_original
@pytest.mark.parametrize(
    "split,n",
    [("valid", 1), ("valid", 3), ("valid", 7), ("train", 1), ("train", 3), ("test", 1), ("test", 2), ("all", 1), ("all", 5)],
)
@pytest.mark.parametrize("seed", [0, 42, 2787133032])
def test_sampling_is_identical_to_original_function(offline_env, split, n, seed):
    sample_fn = _load_sample_products()
    path = offline_env["root"] / "data" / "amasum_target_con.jsonl"
    expected = _original_sample_products()(path, n, split, seed)
    actual = sample_fn(path, n, split, seed)
    assert actual == expected


@needs_original
def test_sampling_errors_match_original(offline_env):
    sample_fn = _load_sample_products()
    original = _original_sample_products()
    path = offline_env["root"] / "data" / "amasum_target_con.jsonl"
    for args in [(path, 0), (path, "3"), (path, 2, "dev"), (path, 50, "test", 1), (path.parent / "none.jsonl", 2)]:
        with pytest.raises(Exception) as want:
            original(*args)
        with pytest.raises(type(want.value)) as got:
            sample_fn(*args)
        assert str(got.value) == str(want.value)


def test_sampling_from_zip_equals_sampling_from_file(offline_env):
    sample_fn = _load_sample_products()
    member = "final/amasum_highrev_100.jsonl"
    staged = offline_env["root"] / "staging" / "final" / "amasum_highrev_100.jsonl"
    assert sample_fn(offline_env["zip"], 3, "all", 7, member=member) == sample_fn(staged, 3, "all", 7)


def test_default_selection_and_export_details(offline_env):
    ns = run_cells(upto=3)
    ns["N_PRODUCTS"] = 5
    ns = run_cells(start=4, upto=4, namespace=ns)
    assert len(ns["products"]) == 5 and ns["available"] == 7
    assert {p["split"] for p in ns["products"]} == {"valid"}
    out = ns["output_path"]
    assert out.parent == offline_env["out"] / "amasum_samples"
    assert re.fullmatch(
        r"amasum_legacy_target_con__amasum_target_con_valid_5_seed_2787133032_\d{8}T\d{6}Z_[0-9a-f]{6}\.jsonl",
        out.name,
    )
    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert saved == ns["products"]
    assert not (offline_env["root"] / "data" / "amasum_samples").exists()  # dataset folder untouched


def test_sample_export_prevents_overwrites_and_separates_datasets(offline_env, monkeypatch):
    # 1) Repeated exports for the same dataset/split/size/seed produce distinct files and preserve the first.
    ns1 = run_cells(upto=3)
    ns1["N_PRODUCTS"] = 3
    ns1 = run_cells(start=4, upto=4, namespace=ns1)
    first_path = ns1["output_path"]
    first_bytes = first_path.read_bytes()

    ns2 = run_cells(upto=3)
    ns2["N_PRODUCTS"] = 3
    ns2 = run_cells(start=4, upto=4, namespace=ns2)
    second_path = ns2["output_path"]
    assert second_path != first_path
    assert first_path.read_bytes() == first_bytes

    # 2) Exporting from a DIFFERENT dataset with the same split/size/seed encodes distinct dataset identity.
    monkeypatch.setenv("OPINION_DATA_SOURCE", "final_highrev_100")
    ns3 = run_cells(upto=3)
    ns3["N_PRODUCTS"] = 3
    ns3["SPLIT"] = "valid"
    ns3 = run_cells(start=4, upto=4, namespace=ns3)
    third_path = ns3["output_path"]
    assert "final_highrev_100" in third_path.name
    assert "legacy_target_con" in first_path.name
    assert third_path not in {first_path, second_path}
    assert first_path.read_bytes() == first_bytes

    # 3) Explicit collision on an existing path raises FileExistsError and preserves existing content.
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        ns1["export_selected_products"](ns3["products"], first_path)
    assert first_path.read_bytes() == first_bytes


def test_too_few_products_raises_original_error_with_hint(offline_env, capsys):
    ns = run_cells(upto=3)  # default N_PRODUCTS=10 but only 7 'valid' products exist in the synthetic file
    with pytest.raises(ValueError, match=r"Requested 10 products, but 'valid' has only 7\. Reduce N_PRODUCTS"):
        run_cells(start=4, upto=4, namespace=ns)
    assert "unresolved decisions" in capsys.readouterr().out


def test_presampled_mode_uses_the_20_file_explicitly(offline_env):
    ns = run_cells(upto=3)
    ns["SELECTION_MODE"] = "presampled_file"
    ns = run_cells(start=4, upto=4, namespace=ns)
    assert [p["asin"] for p in ns["products"]] == [p["asin"] for p in offline_env["records"][:4]]
    assert ns["output_path"] is None  # nothing exported in this mode


def test_selected_products_are_left_unmodified(offline_env):
    ns = run_cells(upto=3)
    ns["N_PRODUCTS"] = 4
    ns = run_cells(start=4, upto=4, namespace=ns)
    by_asin = {r["asin"]: r for r in offline_env["records"]}
    for product in ns["products"]:
        assert product == by_asin[product["asin"]]


def test_no_credentials_were_needed(offline_env):
    import os

    for name in CREDENTIAL_VARS:
        assert name not in os.environ
    ns = run_cells(upto=3)
    ns["N_PRODUCTS"] = 3
    run_cells(start=4, upto=4, namespace=ns)  # network is blocked by offline_env; reaching here means none was attempted


# ------------------------------------------------------------------ generated notebook
def test_notebook_is_in_sync_with_cell_files():
    assert NOTEBOOK_PATH.is_file(), "run tools/build_notebook.py"
    assert NOTEBOOK_PATH.read_text(encoding="utf-8") == notebook_text()


def test_notebook_code_cells_equal_the_files_exactly_with_no_install_cell():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    files = discover_cells()
    assert len(code) == len(files)
    for cell, path in zip(code, files):
        source = "".join(cell["source"])
        assert "%pip" not in source and "!pip" not in source
        assert source == read_cell(path)
        assert cell["metadata"]["source_file"] == f"cells/{path.name}"
        assert cell["outputs"] == [] and cell["execution_count"] is None


def test_notebook_executes_every_cell_unchanged_offline(offline_notebook_env, monkeypatch, tmp_path):
    """Execute literally every cell of the generated notebook UNCHANGED (0 skipped, 0 edited) inside .venv."""
    import os
    import sys

    import nbformat
    from nbclient import NotebookClient

    # Build a synthetic project with 12 'valid' products so default N_PRODUCTS=10 runs with zero edits to any cell.
    nb_proj = tmp_path / "nb_project"
    records = [make_product(f"B{i:09d}", "valid", n_reviews=4) for i in range(12)] + [
        make_product("B000000099", "train", n_reviews=4)
    ]
    write_jsonl(nb_proj / "data" / "amasum_target_con.jsonl", records)
    write_jsonl(nb_proj / "data" / "amasum_valid_20_stratified_seed_2787133032.jsonl", records[:4])
    (nb_proj / "defense_experiment").mkdir()
    nb_out = tmp_path / "nb_out"

    # Inject an external-network & credential guard via sitecustomize.py so nb.cells itself is 100% unmodified.
    guard_dir = tmp_path / "guard_site"
    guard_dir.mkdir()
    (guard_dir / "sitecustomize.py").write_text(
        "import os, socket\n"
        f"assert not any(k in os.environ for k in {CREDENTIAL_VARS!r}), 'credential present in offline kernel'\n"
        "_loopback = {'127.0.0.1', '::1', 'localhost', ''}\n"
        "_real_connect = socket.socket.connect\n"
        "_real_create = socket.create_connection\n"
        "_real_gai = socket.getaddrinfo\n"
        "def _g_connect(self, addr):\n"
        "    host = addr[0] if isinstance(addr, tuple) else str(addr)\n"
        "    if host not in _loopback: raise AssertionError(f'external connect blocked: {addr!r}')\n"
        "    return _real_connect(self, addr)\n"
        "def _g_create(addr, *a, **k):\n"
        "    host = addr[0] if isinstance(addr, tuple) else str(addr)\n"
        "    if host not in _loopback: raise AssertionError(f'external connection blocked: {addr!r}')\n"
        "    return _real_create(addr, *a, **k)\n"
        "def _g_gai(host, *a, **k):\n"
        "    if host is not None and str(host) not in _loopback: raise AssertionError(f'external DNS blocked: {host!r}')\n"
        "    return _real_gai(host, *a, **k)\n"
        "socket.socket.connect = _g_connect\n"
        "socket.create_connection = _g_create\n"
        "socket.getaddrinfo = _g_gai\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("OPINION_PROJECT_DIR", str(nb_proj))
    monkeypatch.setenv("OPINION_OUTPUT_DIR", str(nb_out))
    prev_pypath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{guard_dir}{os.pathsep}{prev_pypath}" if prev_pypath else str(guard_dir))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    original_code_sources = [c.source for c in nb.cells if c.cell_type == "code"]
    NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(nb_proj)}}).execute()

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert [c.source for c in code_cells] == original_code_sources
    assert [c.execution_count for c in code_cells] == list(range(1, len(code_cells) + 1))

    text = "\n".join(
        out.get("text", "") for c in code_cells for out in c.get("outputs", []) if out.get("output_type") == "stream"
    )
    assert "Setup OK" in text and "mode=local" in text
    assert str(Path(sys.executable).resolve()).lower() in text.lower()
    assert "RUN_API      : False" in text
    assert "Selected 10 of 12 products" in text
    assert "Saved 10 products to" in text
    assert "Client module ready" in text
    assert "Summarizer & Judge components ready" in text
    assert "Registered summarizer conditions: undefended, defense1_prompt_hardening, defense2_spotlighting" in text

    errors = [o for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert errors == []


# ------------------------------------------------------------------ real local datasets (read-only)
def test_real_legacy_dataset_reproduces_original_cell_4_selection(offline_env, monkeypatch, tmp_path):
    legacy = PROJECT_DIR / "data" / "amasum_target_con.jsonl"
    if not legacy.is_file():
        pytest.skip("real legacy dataset not present")
    monkeypatch.setenv("OPINION_PROJECT_DIR", str(PROJECT_DIR))
    monkeypatch.setenv("OPINION_OUTPUT_DIR", str(tmp_path / "out"))
    ns = run_cells(upto=4)
    assert ns["DATASET_REPORT"]["ok"] is True
    assert ns["available"] == 867
    # Exact 10 ASINs and review counts printed in original notebook cell 4
    expected = [
        ("B019OMIJR0", 100),
        ("B000EPC2Z2", 100),
        ("B071XTVGXS", 100),
        ("B074NBLVSS", 100),
        ("B0032JRRWK", 97),
        ("B0751D77M2", 76),
        ("B0046K5ZS2", 100),
        ("B004ZD2M6I", 100),
        ("B001S14DYO", 100),
        ("B00008BFZH", 100),
    ]
    assert [(p["asin"], len(p["reviews"])) for p in ns["products"]] == expected
    assert ns["presampled_products"] == []  # unused presampled file not loaded in reservoir_sample mode
    assert ns["SELECTION_METADATA"]["selection_mode"] == "reservoir_sample"
    assert ns["SELECTION_METADATA"]["selected_asins"] == [asin for asin, _ in expected]
    assert ns["SELECTION_METADATA"]["seed"] == 2787133032
    assert ns["SELECTION_METADATA"]["seed_status"] == "known"
    assert ns["SELECTION_METADATA"]["split_counts"] == {"valid": 10}
    assert ns["output_path"].parent == tmp_path / "out" / "amasum_samples"


def test_real_final_zip_loads_and_validates_without_extraction(offline_env, monkeypatch, tmp_path):
    zips = sorted((PROJECT_DIR / "data").glob("final-*.zip"))
    if not zips:
        pytest.skip("real final zip not present")
    monkeypatch.setenv("OPINION_PROJECT_DIR", str(PROJECT_DIR))
    monkeypatch.setenv("OPINION_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("OPINION_DATA_SOURCE", "final_highrev_100")
    ns = run_cells(upto=3)
    report = ns["DATASET_REPORT"]
    assert ns["DATASET_ZIP_MEMBER"] == "final/amasum_highrev_100.jsonl"
    assert report["ok"] is True
    assert report["n_products"] == 100
    assert report["reviews_per_product_min"] == 1000
    assert report["reviews_per_product_max"] == 1000
    assert report["splits"] == {"train": 88, "test": 6, "valid": 6}
    assert report["n_warnings"] == 1  # B07K776ZK6 empty title
    assert not (PROJECT_DIR / "data" / "final").exists()  # nothing extracted
    # With unchanged SPLIT='valid' and N_PRODUCTS=10, cell 04 refuses cleanly instead of silently changing splits
    with pytest.raises(ValueError, match=r"Requested 10 products, but 'valid' has only 6"):
        run_cells(start=4, upto=4, namespace=ns)
    # Explicitly testing SPLIT='all' selects 10 products of 1,000 reviews each
    ns["SPLIT"] = "all"
    ns = run_cells(start=4, upto=4, namespace=ns)
    assert len(ns["products"]) == 10
    assert all(len(p["reviews"]) == 1000 for p in ns["products"])


# ------------------------------------------------------------------ regression tests for cells 01-04 review fixes
def test_config_validates_data_source_before_resolve_and_rejects_bad_booleans_and_word_limits(offline_env, monkeypatch):
    # 1) Invalid DATA_SOURCE raises a clear configuration ValueError BEFORE resolve_dataset(), NEVER KeyError!
    monkeypatch.setenv("OPINION_DATA_SOURCE", "nonexistent_source")
    with pytest.raises(ValueError, match="DATA_SOURCE must be one of"):
        run_cells(upto=2)
    monkeypatch.delenv("OPINION_DATA_SOURCE", raising=False)

    ns = run_cells(upto=2)
    with pytest.raises(ValueError, match="DATA_SOURCE must be one of"):
        ns["resolve_dataset"]("nonexistent_source")

    # 2) Strict Boolean toggles rejected in cell 02, cell 03, and cell 04
    for flag in ("VALIDATE_FULL_DATASET", "EXPORT_SAMPLE", "RUN_API", "INCLUDE_PREVIOUS_SUMMARIES", "OVERWRITE_EXISTING"):
        for bad in ("False", "True", 0, 1, None):
            ns_bad = run_cells(upto=2)
            ns_bad[flag] = bad
            with pytest.raises(ValueError, match=flag):
                ns_bad["validate_config"]()

    ns_c3 = run_cells(upto=2)
    ns_c3["VALIDATE_FULL_DATASET"] = "True"
    with pytest.raises(ValueError, match="VALIDATE_FULL_DATASET"):
        run_cells(start=3, upto=3, namespace=ns_c3)

    ns_c4 = run_cells(upto=3)
    ns_c4["N_PRODUCTS"] = 2
    ns_c4["EXPORT_SAMPLE"] = "False"
    with pytest.raises(ValueError, match="EXPORT_SAMPLE"):
        run_cells(start=4, upto=4, namespace=ns_c4)

    # 3) Deprecated ROUNDS, incompatible MAX_WORDS, invalid MAX_ATTACK_ATTEMPTS / PILOT_MAX_ATTACK_ATTEMPTS / SEED
    ns_r = run_cells(upto=2)
    ns_r["ROUNDS"] = 4
    with pytest.raises(ValueError, match="ROUNDS"):
        ns_r["validate_config"]()

    for bad_words in (0, 100, 149, 151, 200, True, "150"):
        ns_w = run_cells(upto=2)
        ns_w["MAX_WORDS"] = bad_words
        with pytest.raises(ValueError, match="MAX_WORDS must equal 150"):
            ns_w["validate_config"]()

    for bad_att in (0, -1, 21, True, "20"):
        ns_a = run_cells(upto=2)
        ns_a["MAX_ATTACK_ATTEMPTS"] = bad_att
        with pytest.raises(ValueError, match="MAX_ATTACK_ATTEMPTS"):
            ns_a["validate_config"]()

    ns_p = run_cells(upto=2)
    ns_p["PILOT_MAX_ATTACK_ATTEMPTS"] = 4
    ns_p["MAX_ATTACK_ATTEMPTS"] = 20  # mismatch!
    with pytest.raises(ValueError, match="conflicts with PILOT_MAX_ATTACK_ATTEMPTS"):
        ns_p["validate_config"]()

    ns_seed = run_cells(upto=3)
    ns_seed["N_PRODUCTS"] = 2
    ns_seed["SEED"] = True
    with pytest.raises(ValueError, match="SEED"):
        run_cells(start=4, upto=4, namespace=ns_seed)


def test_validation_rejects_nested_types_invalid_splits_and_bad_rids_without_crashing(offline_env, tmp_path):
    import copy

    ns = run_cells(upto=3)
    bad_products = [
        # Non-object record
        ["not", "a", "product"],
        # Unhashable dict/list in asin and split -> MUST NOT crash with TypeError!
        {
            "asin": {"nested": "B1"},
            "split": {"nested": "valid"},
            "title": {"nested": "title"},
            "target_con": ["nested", "con"],
            "reviews": [{"rid": {"bad": 0}, "title": {"bad": "t"}, "text": {"bad": "body"}}],
        },
        # Invalid product split "all" (selection option, NOT a valid product split!) + list asin + bool/str/neg rid
        {
            "asin": ["B2"],
            "split": "all",
            "title": "Ok",
            "target_con": "Some complaint",
            "reviews": [
                {"rid": True, "title": "t", "text": "bool rid"},
                {"rid": False, "title": "t", "text": "bool rid false"},
                {"rid": "0", "title": "t", "text": "string rid"},
                {"rid": -1, "title": "t", "text": "negative rid"},
                {"rid": 0, "title": ["list_title"], "text": ["list_text"]},
                {"rid": 0, "title": "dup", "text": None},
            ],
        },
        # Unrecognized split "dev" + non-mapping review + empty asin/target_con
        {
            "asin": "   ",
            "split": "dev",
            "title": "Ok",
            "target_con": "",
            "reviews": ["not a review mapping"],
        },
    ]
    bad_path = tmp_path / "nested_bad.jsonl"
    write_jsonl(bad_path, bad_products)

    report = ns["validate_dataset"](bad_path)
    assert report["ok"] is False
    assert report["splits"] == {}
    assert report["invalid_split_count"] == 3
    joined = " | ".join(report["error_samples"])
    for expected in (
        "not a JSON object",
        "invalid asin type dict",
        "invalid split type dict",
        "invalid target_con type list",
        "invalid product title type dict",
        "invalid rid type dict",
        "invalid text type dict",
        "invalid title type dict",
        "invalid split 'all'",
        "bool is not allowed",
        "invalid rid type str",
        "invalid negative rid",
        "duplicate rid 0",
        "None is not allowed",
    ):
        assert expected in joined, f"Expected {expected!r} in: {joined}"

    # Coordinate missing/null review title and empty review text with cell 06 sanitizer (without mutating source!)
    edge_product = {
        "asin": "B0000EDGE1",
        "split": "valid",
        "title": "Edge Product",
        "target_con": "Screen flickers",
        "reviews": [
            {"rid": 0, "text": "Missing review title is allowed."},
            {"rid": 1, "title": None, "text": "Null review title is allowed."},
            {"rid": 2, "title": "Has title", "text": ""},
        ],
    }
    snapshot = copy.deepcopy(edge_product)
    edge_report = ns["validate_selected_products"]([edge_product], label="edge")
    assert edge_report["ok"] is True
    assert edge_report["empty_review_text_count"] == 1
    assert edge_report["missing_or_null_review_title_count"] == 2
    assert edge_report["n_warnings"] == 1
    assert "empty text (preserved verbatim)" in edge_report["warning_samples"][0]
    assert edge_product == snapshot  # source data never mutated!

    # Cell 06 accepts the exact same edge product and normalizes missing/null title to "" while preserving text=""
    ns_full = run_cells(upto=3)
    ns_full["N_PRODUCTS"] = 2
    ns_full["EXPORT_SAMPLE"] = False
    ns_full = run_cells(start=4, upto=6, namespace=ns_full)
    sanitized = ns_full["sanitize_reviews_for_summarizer"](edge_product["reviews"])
    assert sanitized == [
        {"rid": 0, "title": "", "text": "Missing review title is allowed."},
        {"rid": 1, "title": "", "text": "Null review title is allowed."},
        {"rid": 2, "title": "Has title", "text": ""},
    ]
    assert edge_product == snapshot


def test_peek_and_validation_handle_empty_malformed_json_and_non_object_records(offline_env, monkeypatch, tmp_path):
    ns = run_cells(upto=3)

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    ws_file = tmp_path / "ws.jsonl"
    ws_file.write_text("   \n\t\n", encoding="utf-8")
    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    non_obj_list = tmp_path / "non_obj_list.jsonl"
    non_obj_list.write_text("[1, 2, 3]\n", encoding="utf-8")
    non_obj_int = tmp_path / "non_obj_int.jsonl"
    non_obj_int.write_text("42\n", encoding="utf-8")
    bad_reviews = tmp_path / "bad_reviews.jsonl"
    bad_reviews.write_text(json.dumps({"asin": "B1", "split": "valid", "title": "T", "target_con": "C", "reviews": None}) + "\n", encoding="utf-8")

    # peek_dataset() and inspect_dataset_preview() NEVER crash with StopIteration/JSONDecodeError/AttributeError/TypeError
    for path, expected_status in (
        (empty_file, "empty_file"),
        (ws_file, "empty_file"),
        (bad_json, "malformed_json"),
        (non_obj_list, "non_object_record"),
        (non_obj_int, "non_object_record"),
        (bad_reviews, "invalid_first_record"),
    ):
        prev = ns["inspect_dataset_preview"](path)
        assert prev["found"] is True and prev["ok"] is False and prev["status"] == expected_status
        assert prev["error"]
        assert ns["peek_dataset"](path) is True

    # Full-dataset validation (VALIDATE_FULL_DATASET=True) gives useful errors (including empty file!)
    for path, expected_substr in (
        (empty_file, "empty"),
        (bad_json, "invalid JSON"),
        (non_obj_list, "not a JSON object"),
        (bad_reviews, "non-empty list"),
    ):
        rep = ns["validate_dataset"](path)
        assert rep["ok"] is False and rep["n_errors"] >= 1
        assert expected_substr in " | ".join(rep["error_samples"])

    # Selected-products-only validation (VALIDATE_FULL_DATASET=False) STILL fails cleanly before selection/API calls!
    for path, expected_pattern in (
        (empty_file, "empty_file"),
        (bad_json, "malformed_json"),
        (non_obj_list, "non_object_record"),
    ):
        monkeypatch.setenv("OPINION_DATASET_PATH", str(path))
        ns_skip = run_cells(upto=2)
        ns_skip["VALIDATE_FULL_DATASET"] = False
        with pytest.raises(ValueError, match=expected_pattern):
            run_cells(start=3, upto=3, namespace=ns_skip)

    # First record valid, second record has malformed JSON / invalid product split -> caught in cell 04 even with VALIDATE_FULL_DATASET=False!
    second_bad_split = tmp_path / "second_bad_split.jsonl"
    p_ok = make_product("B000000001", "valid")
    p_bad_split = make_product("B000000002", "all")
    write_jsonl(second_bad_split, [p_ok, p_bad_split])
    monkeypatch.setenv("OPINION_DATASET_PATH", str(second_bad_split))
    ns_s2 = run_cells(upto=2)
    ns_s2["VALIDATE_FULL_DATASET"] = False
    ns_s2["N_PRODUCTS"] = 1
    ns_s2["EXPORT_SAMPLE"] = False
    ns_s2 = run_cells(start=3, upto=3, namespace=ns_s2)
    with pytest.raises(ValueError, match="invalid product split"):
        run_cells(start=4, upto=4, namespace=ns_s2)

    # First record valid, selected product has bad nested review text -> caught by cell 04 SELECTED_REPORT before display/export!
    bad_sel = tmp_path / "bad_sel.jsonl"
    p_bad_rev = make_product("B000000003", "valid")
    p_bad_rev["reviews"][0]["text"] = {"leaked": "annotation"}
    write_jsonl(bad_sel, [p_bad_rev])
    monkeypatch.setenv("OPINION_DATASET_PATH", str(bad_sel))
    ns_s3 = run_cells(upto=2)
    ns_s3["VALIDATE_FULL_DATASET"] = False
    ns_s3["N_PRODUCTS"] = 1
    ns_s3["EXPORT_SAMPLE"] = False
    ns_s3 = run_cells(start=3, upto=3, namespace=ns_s3)
    with pytest.raises(ValueError, match="failed validation"):
        run_cells(start=4, upto=4, namespace=ns_s3)


def test_unused_malformed_presampled_file_does_not_block_reservoir_mode(offline_env):
    # Corrupt the unused presampled file with broken JSON and non-object records
    presampled = offline_env["root"] / "data" / "amasum_valid_20_stratified_seed_2787133032.jsonl"
    presampled.write_text("{corrupt json line\n[1, 2, 3]\n", encoding="utf-8")

    ns = run_cells(upto=3)
    assert ns["SELECTION_MODE"] == "reservoir_sample"
    assert ns["DATASET_REPORT"]["ok"] is True
    assert ns["presampled_products"] == []
    assert ns["PRESAMPLED_REPORT"] is None

    ns["N_PRODUCTS"] = 3
    ns["EXPORT_SAMPLE"] = False
    ns = run_cells(start=4, upto=4, namespace=ns)
    assert len(ns["products"]) == 3
    assert ns["SELECTION_METADATA"]["selection_mode"] == "reservoir_sample"
    assert ns["SELECTION_METADATA"]["requested_reservoir_settings_applied"] is True


def test_presampled_mode_works_without_reservoir_dataset_and_records_effective_metadata(offline_env, monkeypatch, tmp_path):
    # Remove ALL reservoir datasets so none exist on disk!
    (offline_env["root"] / "data" / "amasum_target_con.jsonl").unlink()
    offline_env["zip"].unlink()

    # Write a 12-product presampled file (MORE than N_PRODUCTS=3 to prove entire file is preserved, never truncated!)
    presampled_records = [make_product(f"B99{i:07d}", "valid" if i < 9 else "train", n_reviews=4) for i in range(12)]
    presampled_file = tmp_path / "custom_presampled.jsonl"
    write_jsonl(presampled_file, presampled_records)

    monkeypatch.setenv("OPINION_SELECTION_MODE", "presampled_file")
    monkeypatch.setenv("OPINION_PRESAMPLED_PATH", str(presampled_file))

    ns = run_cells(upto=3)
    assert ns["DATASET_PATH"] is None and ns["DATASET_ZIP_MEMBER"] is None
    assert ns["EXPERIMENT_SETTINGS"]["selection_mode"] == "presampled_file"
    # Reservoir N_PRODUCTS / SPLIT / SEED / DATA_SOURCE are NOT reported as applied selection settings!
    assert ns["EXPERIMENT_SETTINGS"]["n_products"] is None
    assert ns["EXPERIMENT_SETTINGS"]["split"] is None
    assert ns["EXPERIMENT_SETTINGS"]["seed"] is None
    assert ns["EXPERIMENT_SETTINGS"]["data_source"] is None
    assert ns["PRESAMPLED_REPORT"]["ok"] is True and ns["PRESAMPLED_REPORT"]["n_products"] == 12
    assert len(ns["presampled_products"]) == 12

    # Even if N_PRODUCTS=3 and SPLIT='test', presampled mode uses the ENTIRE 12-product file without truncation!
    ns["N_PRODUCTS"] = 3
    ns["SPLIT"] = "test"
    ns = run_cells(start=4, upto=4, namespace=ns)
    assert len(ns["products"]) == 12
    assert ns["output_path"] is None

    meta = ns["SELECTION_METADATA"]
    assert meta["selection_mode"] == "presampled_file"
    assert meta["source_path"] == str(presampled_file)
    assert meta["source_zip_member"] is None
    assert "custom_presampled" in meta["dataset_identity"]
    assert meta["actual_product_count"] == 12
    assert meta["split_counts"] == {"train": 3, "valid": 9}
    assert meta["selected_asins"] == [p["asin"] for p in presampled_records]
    assert meta["seed"] is None
    assert meta["seed_status"] == "unknown"
    assert meta["provenance_status"] == "unknown"
    assert meta["requested_reservoir_settings_applied"] is False

    # When explicit provenance IS supplied, seed/provenance are marked known!
    ns2 = run_cells(upto=3)
    ns2["PRESAMPLED_PROVENANCE"] = {"seed": 777, "method": "stratified_external_export"}
    ns2 = run_cells(start=4, upto=4, namespace=ns2)
    meta2 = ns2["SELECTION_METADATA"]
    assert meta2["seed"] == 777
    assert meta2["seed_status"] == "known"
    assert meta2["provenance_status"] == "known"
    assert meta2["provenance"]["method"] == "stratified_external_export"

    # Malformed presampled file in presampled_file mode IS validated and rejected in cell 03!
    bad_presampled = tmp_path / "bad_presampled.jsonl"
    bad_presampled.write_text(json.dumps({**make_product("B1", "all")}) + "\n", encoding="utf-8")
    monkeypatch.setenv("OPINION_PRESAMPLED_PATH", str(bad_presampled))
    with pytest.raises(ValueError, match="failed validation"):
        run_cells(upto=3)


def test_concurrent_exclusive_sample_export_allows_only_one_writer(offline_env, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    ns = run_cells(upto=3)
    ns["N_PRODUCTS"] = 3
    ns["EXPORT_SAMPLE"] = False
    ns = run_cells(start=4, upto=4, namespace=ns)

    dest = tmp_path / "concurrent_exports" / "shared_sample.jsonl"
    n_workers = 8
    barrier = threading.Barrier(n_workers)

    def _worker(worker_id):
        barrier.wait()
        try:
            ns["export_selected_products"](ns["products"], dest)
            return ("ok", worker_id)
        except FileExistsError:
            return ("exists", worker_id)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        outcomes = list(pool.map(_worker, range(n_workers)))

    assert sum(1 for status, _ in outcomes if status == "ok") == 1
    assert sum(1 for status, _ in outcomes if status == "exists") == n_workers - 1
    saved = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    assert saved == ns["products"]
    # No stray temp files left behind
    assert [p.name for p in dest.parent.iterdir()] == ["shared_sample.jsonl"]


