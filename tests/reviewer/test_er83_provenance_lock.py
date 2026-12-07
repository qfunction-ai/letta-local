"""Interim-303 (ER-8.3): the provenance lock schema for scripts/vllm-reference/fetch_models.py.

Each model entry must encode WHERE its weights came from: source_kind (publisher /
redhat-validated / self-quantized), the quantization name, the base model (repo +
40-hex revision + trainer) for redhat-validated and self-quantized, the quantization
recipe (path in this repo + its sha256 + tool + tool_version) for self-quantized, and
a signature block (kind none|oci-sigstore with reference and reason; "none" requires a
non-empty reason; oci-sigstore fails closed in verify — not implemented yet).

No network; huggingface_hub is never imported at module import time here.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/vllm-reference/fetch_models.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("fetch_models_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fm():
    return _load_module()


def _entry(**overrides):
    entry = {
        "name": "gemma-4-12b",
        "source_kind": "publisher",
        "quantization": "BF16",
        "trainer": "Google",
        "repo": "google/gemma-4",
        "revision": "a" * 40,
        "license": "gemma",
        "signature": {"kind": "none", "reference": "", "reason": "Hugging Face repo; publisher doesn't sign"},
        "files": {"config.json": "b" * 64},
    }
    entry.update(overrides)
    return {k: v for k, v in entry.items() if v is not ...}


def _valid_self_quantized(tmp_path):
    recipe = tmp_path / "tmp-recipe.md"
    return _entry(
        name="gemma-4-12b-fp8",
        source_kind="self-quantized",
        quantization="FP8-dynamic",
        trainer=...,
        base={"repo": "google/gemma-4", "revision": "c" * 40, "trainer": "Google"},
        recipe={"path": str(recipe), "sha256": "d" * 64, "tool": "llm-compressor", "tool_version": "0.4.0"},
    ), recipe


# ---- per-rule rejections ----
def test_redhat_validated_requires_base(fm):
    errors = fm.validate_lock({"models": [_entry(source_kind="redhat-validated", quantization="FP8-dynamic")]})
    assert any("ERR_BASE_REQUIRED" in e for e in errors), errors


def test_redhat_validated_branch_revision_rejected(fm):
    entry = _entry(source_kind="redhat-validated", quantization="MXFP4", trainer=...,
                   base={"repo": "RedHatAI/x", "revision": "main", "trainer": "RedHat"})
    errors = fm.validate_lock({"models": [entry]})
    assert any("ERR_BAD_REVISION" in e for e in errors), errors


def test_self_quantized_requires_recipe(fm):
    entry = _entry(source_kind="self-quantized", quantization="FP8-dynamic", trainer=...,
                   base={"repo": "google/gemma-4", "revision": "c" * 40, "trainer": "Google"})
    errors = fm.validate_lock({"models": [entry]})
    assert any("ERR_RECIPE_REQUIRED" in e for e in errors), errors


def test_recipe_sha_must_match_the_recipe_file(fm, tmp_path):
    entry, recipe_path = _valid_self_quantized(tmp_path)
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text("the real recipe")
    real_sha = __import__("hashlib").sha256(recipe_path.read_bytes()).hexdigest()
    entry["recipe"]["sha256"] = "e" * 64  # wrong
    errors = fm.validate_lock({"models": [entry]}, repo_root=tmp_path)
    assert any("ERR_RECIPE_SHA" in e for e in errors), errors
    entry["recipe"]["sha256"] = real_sha
    assert fm.validate_lock({"models": [entry]}, repo_root=tmp_path) == []


def test_signature_none_requires_a_reason(fm):
    entry = _entry(signature={"kind": "none", "reference": "", "reason": ""})
    errors = fm.validate_lock({"models": [entry]})
    assert any("ERR_SIGNATURE_REASON" in e for e in errors), errors


def test_valid_full_entry_passes(fm):
    errors = fm.validate_lock({"models": [_entry()]})
    assert errors == [], errors


# ---- verify --no-download catches on-disk drift ----
def _write_model_dir(tmp_path, files):
    d = tmp_path / "m"
    d.mkdir()
    for name, content in files.items():
        (d / name).write_text(content)
    return d


def _lock_with_hash(tmp_path, fm, content):
    import hashlib

    d = _write_model_dir(tmp_path, {"config.json": content})
    entry = _entry(name="m", files={"config.json": hashlib.sha256(content.encode()).hexdigest()})
    lock = tmp_path / "models.lock.json"
    lock.write_text(json.dumps({"models": [entry]}))
    return lock, d


def test_verify_no_download_catches_missing_file(fm, tmp_path):
    lock, d = _lock_with_hash(tmp_path, fm, "hello")
    (d / "config.json").unlink()
    r = subprocess.run([sys.executable, str(SCRIPT), "verify", "--lock", str(lock), "--weights-dir", str(tmp_path), "--no-download"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "missing" in (r.stdout + r.stderr)


def test_verify_no_download_catches_extra_file(fm, tmp_path):
    lock, d = _lock_with_hash(tmp_path, fm, "hello")
    (d / "extra.bin").write_text("surprise")
    r = subprocess.run([sys.executable, str(SCRIPT), "verify", "--lock", str(lock), "--weights-dir", str(tmp_path), "--no-download"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "unexpected" in (r.stdout + r.stderr)


def test_verify_no_download_catches_changed_hash(fm, tmp_path):
    lock, d = _lock_with_hash(tmp_path, fm, "hello")
    (d / "config.json").write_text("tampered")
    r = subprocess.run([sys.executable, str(SCRIPT), "verify", "--lock", str(lock), "--weights-dir", str(tmp_path), "--no-download"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "hash mismatch" in (r.stdout + r.stderr)


# ---- schema errors exit non-zero; record writes nothing ----
def _schema_error_lock(fm):
    return {"models": [_entry(source_kind="redhat-validated", quantization="FP8-dynamic")]}  # no base


def test_verify_exits_non_zero_on_schema_error(fm, tmp_path):
    lock = tmp_path / "models.lock.json"
    lock.write_text(json.dumps(_schema_error_lock(fm)))
    r = subprocess.run([sys.executable, str(SCRIPT), "verify", "--lock", str(lock), "--weights-dir", str(tmp_path), "--no-download"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "base" in (r.stdout + r.stderr)


def test_record_refuses_to_write_on_schema_error(fm, tmp_path):
    lock = tmp_path / "models.lock.json"
    original = json.dumps(_schema_error_lock(fm))
    lock.write_text(original)
    _write_model_dir(tmp_path, {"config.json": "x"})
    r = subprocess.run([sys.executable, str(SCRIPT), "record", "--lock", str(lock), "--weights-dir", str(tmp_path), "--model", "m"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert lock.read_text() == original  # nothing written


def test_verify_fails_closed_on_oci_sigstore(fm, tmp_path):
    """oci-sigstore requires verification that isn't implemented: verify must exit
    non-zero with a clear message, not skip the check (Interim-303)."""
    entry = _entry(signature={"kind": "oci-sigstore", "reference": "registry.example/repo:sha256-abc", "reason": "publisher signs via cosign"})
    lock = tmp_path / "models.lock.json"
    lock.write_text(json.dumps({"models": [entry]}))
    _write_model_dir(tmp_path, {"config.json": "anything"})
    r = subprocess.run([sys.executable, str(SCRIPT), "verify", "--lock", str(lock), "--weights-dir", str(tmp_path), "--no-download"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "not implemented" in (r.stdout + r.stderr)


# ---- Interim-306 (G1, G2, G3, G4) ----

def test_record_and_verify_reject_allow_placeholders(fm, tmp_path):
    """G1: --allow-placeholders is validate-only; record and verify reject it."""
    lock = tmp_path / "models.lock.json"
    lock.write_text(json.dumps(_schema_error_lock(fm)))
    _write_model_dir(tmp_path, {"config.json": "x"})
    for mode in ("record", "verify"):
        r = subprocess.run([sys.executable, str(SCRIPT), mode, "--lock", str(lock), "--weights-dir", str(tmp_path),
                            "--allow-placeholders", "--no-download"],
                           capture_output=True, text=True)
        assert r.returncode != 0, mode
        assert "allow-placeholders" in (r.stdout + r.stderr), (mode, r.stdout, r.stderr)


def test_placeholder_format_is_enforced_even_under_the_flag(fm):
    """G1: a placeholder must literally match ^<PLACEHOLDER-[A-Z0-9-]+>$; any other
    non-hex revision is still an error under --allow-placeholders."""
    good = _entry(name="ok", source_kind="redhat-validated", quantization="FP8", trainer="Google",
                  base={"repo": "google/gemma-4-12B-it", "revision": "<PLACEHOLDER-GOOGLE-REVISION>", "trainer": "Google"})
    bad = _entry(name="bad", source_kind="redhat-validated", quantization="FP8", trainer="Google",
                 base={"repo": "google/gemma-4-12B-it", "revision": "release-branch", "trainer": "Google"})
    assert fm.validate_lock({"models": [good]}, allow_placeholders=True) == []
    errs = fm.validate_lock({"models": [bad]}, allow_placeholders=True)
    assert any("ERR_BAD_REVISION" in e for e in errs), errs


def test_publisher_requires_repo_revision_and_trainer(fm):
    """G2: publisher entries need their own repo, a 40-hex revision and a trainer."""
    for missing in ("repo", "revision", "trainer"):
        entry = _entry(name="m", repo="mistralai/Ministral-3-14B-Instruct-2512", revision="a" * 40, trainer="Mistral")
        entry.pop(missing)
        errs = fm.validate_lock({"models": [entry]})
        assert errs, (missing, "no error when the field is missing")
        assert f"ERR_PUBLISHER_{missing.upper()}" in errs[0], (missing, errs)


def test_redhat_validated_requires_top_level_repo_and_revision(fm):
    """G2: redhat-validated entries need the RedHatAI copy's repo and 40-hex revision."""
    entry = _entry(name="m", source_kind="redhat-validated", quantization="FP8",
                   repo="RedHatAI/Ministral-3-14B-Instruct-2512-FP8", revision="b" * 40,
                   base={"repo": "mistralai/Ministral-3-14B-Instruct-2512", "revision": "a" * 40, "trainer": "Mistral"})
    entry.pop("repo")
    errs = fm.validate_lock({"models": [entry]})
    assert any("ERR_PUBLISHER_REPO" in e or "repo" in e for e in errs), errs
    entry["repo"] = "RedHatAI/Ministral-3-14B-Instruct-2512-FP8"
    entry["revision"] = "release"
    errs = fm.validate_lock({"models": [entry]})
    assert any("ERR_BAD_REVISION" in e for e in errs), errs


def test_download_refuses_self_quantized(fm, tmp_path):
    """G2: self-quantized entries have no download source — download() refuses."""
    entry = _entry(name="sq", source_kind="self-quantized", quantization="FP8-dynamic", trainer=...,
                   base={"repo": "google/gemma-4-12B-it", "revision": "c" * 40, "trainer": "Google"})
    with pytest.raises(SystemExit) as e:
        fm.download(entry, tmp_path / "sq")
    assert "self-quantized" in str(e.value)


def test_recipe_path_outside_repo_root_rejected(fm, tmp_path):
    """G3: a resolved recipe path must stay inside the repo root. The ../ target is an
    EXISTING, readable file, so only the confinement check can catch it."""
    outside = tmp_path / "real-recipe.md"
    outside.write_text("a readable recipe outside the repo")
    import hashlib

    sha = hashlib.sha256(outside.read_bytes()).hexdigest()
    entry = _entry(name="m", source_kind="self-quantized", quantization="FP8-dynamic", trainer=...,
                   base={"repo": "google/gemma-4-12B-it", "revision": "c" * 40, "trainer": "Google"},
                   recipe={"path": str(outside), "sha256": sha, "tool": "t", "tool_version": "1"})
    errs = fm.validate_lock({"models": [entry]}, repo_root=ROOT)  # the REAL repo root; the recipe is outside it
    assert any("ERR_RECIPE_OUTSIDE_REPO" in e for e in errs), errs


def test_example_validates_under_validate_allow_placeholders(fm):
    """G4: the example file passes `validate --allow-placeholders`."""
    import json
    import letta.llm_api.key_binding  # noqa: F401  (settings import side effects)
    data = json.loads((ROOT / "scripts/vllm-reference/models.lock.example.json").read_text())
    errs = fm.validate_lock(data, repo_root=ROOT, allow_placeholders=True)
    assert errs == [], errs


def test_recipe_sha_hashes_bytes_crlf_safe(fm, tmp_path):
    """G3: the recipe hash is over the file's BYTES — a CRLF recipe with the sha256 of
    its exact bytes must produce no ERR_RECIPE_SHA (the old read_text().encode()
    hashing would rewrite line endings and fail this)."""
    import hashlib

    recipe = tmp_path / "crlf-recipe.md"
    recipe.write_bytes(b"line1\r\nline2\r\n")
    sha = hashlib.sha256(recipe.read_bytes()).hexdigest()
    entry, _ = _valid_self_quantized(tmp_path)
    entry["recipe"]["path"] = str(recipe)
    entry["recipe"]["sha256"] = sha
    errs = fm.validate_lock({"models": [entry]}, repo_root=tmp_path)
    assert not any("ERR_RECIPE_SHA" in e for e in errs), errs


def test_validate_mode_as_subprocess_on_the_example(fm):
    """G1/G4: `fetch_models.py validate --lock models.lock.example.json
    --allow-placeholders` exits 0, and the G4 values are in the example."""
    import json as _json

    example = ROOT / "scripts/vllm-reference/models.lock.example.json"
    r = subprocess.run([sys.executable, str(SCRIPT), "validate", "--lock", str(example),
                        "--allow-placeholders"], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "schema valid" in (r.stdout + r.stderr)

    data = _json.loads(example.read_text())
    gemma = next(m for m in data["models"] if "gemma" in m["name"])
    assert gemma["base"]["repo"] == "google/gemma-4-12B-it"
    assert gemma["recipe"]["tool_version"].startswith("<PLACEHOLDER")
    ministral = next(m for m in data["models"] if "ministral" in m["name"])
    assert ministral["trainer"] == "Mistral AI"


def test_weights_dir_required_for_record_and_verify(fm):
    """Nit: --weights-dir is required for record and verify (only validate runs without it)."""
    lock = tmp_path_lock()
    for mode in ("record", "verify"):
        r = subprocess.run([sys.executable, str(SCRIPT), mode, "--lock", str(lock), "--no-download"],
                           capture_output=True, text=True)
        assert r.returncode != 0, mode
        assert "weights-dir" in (r.stderr or "") or "required" in (r.stderr or ""), (mode, r.stderr)


def tmp_path_lock():
    import tempfile
    d = Path(tempfile.mkdtemp())
    lock = d / "models.lock.json"
    lock.write_text(json.dumps({"models": [{"name": "m", "source_kind": "publisher", "quantization": "BF16",
                                             "repo": "r/x", "revision": "a" * 40, "trainer": "t",
                                             "signature": {"kind": "none", "reference": "", "reason": "r"},
                                             "files": {"f": "b" * 64}}]}))
    return lock


# ---- Interim-310 rig decision: scan by pattern + hash, never by value ----

def test_placeholder_revision_regex_is_strict(fm):
    """<PLACEHOLDER-...> must be UPPER-SNAKE/digits/dashes only; anything else
    (lowercase, spaces, no angle brackets) is still ERR_BAD_REVISION."""
    for bad in ("release", "<placeholder-x>", "<PLACEHOLDER LOWER>", "PLACEHOLDER-X", "<PLACEHOLDER->"):
        entry = _entry(name="m", source_kind="redhat-validated", quantization="FP8", trainer="Google",
                       base={"repo": "google/gemma-4-12B-it", "revision": bad, "trainer": "Google"})
        errs = fm.validate_lock({"models": [entry]}, allow_placeholders=True)
        assert any("ERR_BAD_REVISION" in e for e in errs), (bad, errs)


def test_strict_placeholder_is_accepted(fm):
    good = _entry(name="m", source_kind="redhat-validated", quantization="FP8", trainer="Google",
                  base={"repo": "google/gemma-4-12B-it", "revision": "<PLACEHOLDER-GOOGLE-REV-42>", "trainer": "Google"})
    assert fm.validate_lock({"models": [good]}, allow_placeholders=True) == []


def test_smoke_rig_scans_by_pattern_and_hash_not_by_value():
    """The rig's N-3 probe must scan by the canary pattern + sha256 (never embedding
    the canary value in the probe source or the scanned files)."""
    rig = (ROOT / "scripts/smoke/smoke_test.sh").read_text()
    assert 'canary = "vllmkey-canary' not in rig  # no canary VALUE literal in the rig
    assert "openssl rand -hex 16" in rig  # runtime generation
    assert "n3_probe.py" in rig  # the scan is the SHARED probe, spliced at rig-run time


def test_check_vllm_isolation_n3_uses_the_shared_helper():
    """N-3c item 6: the rebuilt N-3 block drives the SHARED helper — build_tool_source
    for the tool source, parse_agent_reply for the response — under the consistent name
    rig_probe27 (matching build_tool_source's entry function)."""
    iso = (ROOT / "scripts/vllm-reference/check_vllm_isolation.sh").read_text()
    assert "build_tool_source" in iso
    assert "parse_agent_reply" in iso
    assert '"name": "rig_probe27"' in iso
    assert "Call rig_probe27 now" in iso

def test_check_vllm_isolation_stage1_unset_inputs_fail(tmp_path):
    """Item 4 (post 7379583130): in stage-1 mode (no N3_ONLY), unset PROBE_KEY,
    LETTA_BASE or LETTA_PASSWORD must FAIL — a GPU-session gate can't go green without
    the N-3 check. Two assertions:
    (a) static: the script contains the stage-1 'inputs unset' fail line in the gate's
        else branch (SKIP only under N3_ONLY);
    (b) dynamic: a stage-1 run with the inputs unset and the stack DOWN exits non-zero
        (it can never complete green without the N-3 check having run).
    Note: reaching the gate's else-branch in stage-1 requires the full reference stack
    (vllm-proxy + GPU) — exercised in the GPU session; here the down-stack run proves
    the script can't exit 0 in this state."""
    import subprocess
    script = ROOT / "scripts/vllm-reference/check_vllm_isolation.sh"
    iso = script.read_text()
    # (a) the gate's else branch carries the fail line; the SKIP is gated on N3_ONLY
    assert 'cannot skip in stage-1 mode' in iso
    assert 'elif [ -n "$N3_ONLY" ]; then' in iso
    # (b) stage-1 with the inputs unset and the stack down: exits non-zero
    (tmp_path / "proxy_key").write_text("placeholder-not-a-key")
    env = {
        "PATH": "/usr/bin:/bin",
        "VLLM_SECRETS_DIR": str(tmp_path),
        "COMPOSE": "docker compose -f scripts/smoke/docker-compose.smoke.yml",
        "VLLM_SERVED_NAME": "test-served-name",
        # LETTA_BASE, LETTA_PASSWORD, N3_ONLY unset; PROBE_KEY resolves to the placeholder
    }
    r = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True,
                       timeout=120, cwd=str(ROOT))
    assert r.returncode != 0, r.stdout
