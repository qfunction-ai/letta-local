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


def _valid_self_quantized():
    recipe = ROOT / "recipes/tmp-recipe.md"
    return _entry(
        name="gemma-4-12b-fp8",
        source_kind="self-quantized",
        quantization="FP8-dynamic",
        trainer=...,
        base={"repo": "google/gemma-4", "revision": "c" * 40, "trainer": "Google"},
        recipe={"path": "recipes/tmp-recipe.md", "sha256": "d" * 64, "tool": "llm-compressor", "tool_version": "0.4.0"},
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
    entry, recipe_path = _valid_self_quantized()
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text("the real recipe")
    real_sha = __import__("hashlib").sha256(recipe_path.read_bytes()).hexdigest()
    entry["recipe"]["path"] = str(recipe_path.relative_to(ROOT))
    entry["recipe"]["sha256"] = "e" * 64  # wrong
    errors = fm.validate_lock({"models": [entry]}, repo_root=ROOT)
    assert any("ERR_RECIPE_SHA" in e for e in errors), errors
    entry["recipe"]["sha256"] = real_sha
    assert fm.validate_lock({"models": [entry]}, repo_root=ROOT) == []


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
