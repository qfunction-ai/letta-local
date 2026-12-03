#!/usr/bin/env python3
"""Fetch model weights at pinned revisions and verify every file's SHA-256 (ER-8.3). DRAFT, 2026-11-26.

Two modes:

  record  First time a model enters the set. Downloads the pinned revision and WRITES the hashes into the lock
          file. The output is a proposal: a person reviews the lock-file diff (trainer, source, revision, file
          list, license) before it's committed. Never run `record` as part of a release run.

  verify  Every release run. Downloads the pinned revision, then requires that the set of files on disk equals
          the set in the lock file exactly (nothing missing, nothing extra) and that every hash matches.
          Any difference exits non-zero and the run stops.

Lock file (models.lock.json):
{
  "models": [
    {
      "name": "gemma-4-26b",                 # directory name under the weights dir; used as VLLM_MODEL_DIR
      "trainer": "Google",
      "repo": "google/<repo>",               # the publisher's own Hugging Face organization (ER-8.3)
      "revision": "<40-char commit hash>",   # never a branch or tag
      "license": "<name and URL>",
      "files": {"config.json": "<sha256>", "...": "..."}
    }
  ]
}

Requires `huggingface_hub` on the machine that downloads (the GPU instance), not inside the vLLM container.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
PLACEHOLDER_RE = re.compile(r"^<PLACEHOLDER-[A-Z0-9-]+>$")
CHUNK = 8 * 1024 * 1024

SOURCE_KINDS = ("publisher", "redhat-validated", "self-quantized")
SIGNATURE_KINDS = ("none", "oci-sigstore")


def _sha256_of_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def validate_lock(data: dict, repo_root: Path | None = None, allow_placeholders: bool = False) -> list[str]:
    """Every schema error in the provenance lock, as human-readable strings.

    Encodes the Decisions-Log rules (2 Dec): RedHatAI validated copies are official
    weights (the trainer rule applies to the BASE model); RedHatAI cards don't name
    the base revision, so we record it; Gemma 4 12B is our own FP8 copy from a pinned
    Google revision with a published recipe; every published number names its exact
    quantization.
    """
    errors: list[str] = []
    root = repo_root or Path(__file__).resolve().parents[2]
    for i, m in enumerate(data.get("models", [])):
        name = m.get("name") or f"models[{i}]"
        if m.get("revision") and not (REVISION_RE.match(m["revision"]) or (allow_placeholders and PLACEHOLDER_RE.match(m["revision"]))):
            errors.append(f"{name}: ERR_BAD_REVISION: revision must be a 40-char commit hash, got {m['revision']!r}")
        kind = m.get("source_kind")
        if kind not in SOURCE_KINDS:
            errors.append(f"{name}: ERR_SOURCE_KIND: source_kind must be one of {SOURCE_KINDS}, got {kind!r}")
        if not m.get("quantization"):
            errors.append(f"{name}: ERR_QUANTIZATION: quantization is required (e.g. FP8-dynamic, MXFP4, BF16)")
        base = m.get("base")
        if kind in ("redhat-validated", "self-quantized"):
            if not isinstance(base, dict) or not base.get("repo"):
                errors.append(f"{name}: ERR_BASE_REQUIRED: base is required for {kind} (repo, revision, trainer)")
                base = None
            if kind == "redhat-validated":
                if not m.get("repo"):
                    errors.append(f"{name}: ERR_PUBLISHER_REPO: redhat-validated entries require repo (the RedHatAI copy)")
                if not m.get("revision"):
                    errors.append(f"{name}: ERR_PUBLISHER_REVISION: redhat-validated entries require revision (the RedHatAI copy's own pin)")
            if isinstance(base, dict):
                revision = base.get("revision") or ""
                if not (REVISION_RE.match(revision) or (allow_placeholders and PLACEHOLDER_RE.match(revision))):
                    errors.append(f"{name}: ERR_BAD_REVISION: base.revision must be a 40-char commit hash, got {revision!r} (a branch or tag is not a pin)")
                if not base.get("trainer"):
                    errors.append(f"{name}: ERR_BASE_TRAINER: base.trainer is required for {kind} (the trainer rule applies to the base model)")
        elif kind == "publisher":
            if "base" in m:
                errors.append(f"{name}: ERR_PUBLISHER_BASE: publisher entries omit base (trainer stays at the top level)")
            if not m.get("repo"):
                errors.append(f"{name}: ERR_PUBLISHER_REPO: publisher entries require repo (the publisher's own Hugging Face organization)")
            if not m.get("revision"):
                errors.append(f"{name}: ERR_PUBLISHER_REVISION: publisher entries require revision")
            if not m.get("trainer"):
                errors.append(f"{name}: ERR_PUBLISHER_TRAINER: publisher entries require trainer")
        recipe = m.get("recipe")
        if kind == "self-quantized":
            if not isinstance(recipe, dict) or not recipe.get("path"):
                errors.append(f"{name}: ERR_RECIPE_REQUIRED: recipe is required for self-quantized (path, sha256, tool, tool_version)")
            elif isinstance(recipe, dict):
                path = recipe.get("path")
                sha = recipe.get("sha256") or ""
                resolved = (root / path).resolve()
                if not resolved.is_relative_to(root.resolve()):
                    errors.append(f"{name}: ERR_RECIPE_OUTSIDE_REPO: recipe.path must stay inside the repo root, got {path!r}")
                    real = None
                else:
                    try:
                        real = sha256_of(resolved)
                    except OSError as e:
                        errors.append(f"{name}: ERR_RECIPE_PATH: recipe.path is not readable in this repo: {path} ({e})")
                if real is not None and sha != real:
                    errors.append(f"{name}: ERR_RECIPE_SHA: recipe.sha256 does not match the recipe file {path} (lock={sha[:12]}… actual={real[:12]}…)")
                if not recipe.get("tool") or not recipe.get("tool_version"):
                    errors.append(f"{name}: ERR_RECIPE_TOOL: recipe.tool and recipe.tool_version are required")
        elif recipe is not None:
            errors.append(f"{name}: ERR_RECIPE_UNEXPECTED: recipe is only valid for self-quantized")
        sig = m.get("signature")
        if not isinstance(sig, dict) or sig.get("kind") not in SIGNATURE_KINDS:
            errors.append(f"{name}: ERR_SIGNATURE_KIND: signature.kind must be one of {SIGNATURE_KINDS}")
        elif sig.get("kind") == "none" and not (sig.get("reason") or "").strip():
            errors.append(f'{name}: ERR_SIGNATURE_REASON: signature.kind "none" requires a non-empty reason')
        if not isinstance(m.get("files"), dict) or not m["files"]:
            errors.append(f"{name}: ERR_FILES: files must be a non-empty map of relative path to sha256")
    return errors


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def files_on_disk(root: Path) -> dict[str, Path]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise SystemExit(f"FAIL: symlink in model dir (not allowed): {p}")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel.startswith(".cache/") or rel == ".gitattributes":
                continue
            out[rel] = p
    return out


def download(model: dict, dest: Path) -> None:
    if model.get("source_kind") == "self-quantized":
        raise SystemExit(
            f"FAIL {model.get('name')}: source_kind 'self-quantized' has no download source — "
            "the copy is produced locally from the pinned base with the recorded recipe; "
            "verify it only with --no-download"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("FAIL: huggingface_hub is not installed on this machine")
    if not REVISION_RE.match(model.get("revision", "")):
        raise SystemExit(f"FAIL: {model['name']}: revision must be a 40-char commit hash, got {model.get('revision')!r}")
    snapshot_download(repo_id=model["repo"], revision=model["revision"], local_dir=str(dest))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "verify", "validate"])
    ap.add_argument("--lock", default="models.lock.json", type=Path)
    ap.add_argument("--weights-dir", required=False, default=Path("unused"), type=Path)
    ap.add_argument("--model", help="only this model name")
    ap.add_argument("--no-download", action="store_true", help="verify files already on disk")
    ap.add_argument("--allow-placeholders", action="store_true", help="validate placeholder revisions/hashes (models.lock.example.json only)")
    args = ap.parse_args()
    if args.mode in ("record", "verify") and (not args.weights_dir or args.weights_dir == Path("unused")):
        raise SystemExit("FAIL: --weights-dir is required for record and verify (only validate runs without it)")
    if args.allow_placeholders and args.mode != "validate":
        raise SystemExit("FAIL: --allow-placeholders is only valid with mode 'validate' (record and verify must see real pins)")
    lock = json.loads(args.lock.read_text())
    errors = validate_lock(lock, allow_placeholders=args.allow_placeholders)
    if errors:
        for e in errors:
            print(f"FAIL schema: {e}")
        raise SystemExit("FAIL: provenance lock failed validation (see the schema rules); nothing recorded, nothing verified")
    if args.mode == "validate":
        print(f"OK: lock file schema valid ({len(lock['models'])} models)")
        return 0
    models = [m for m in lock["models"] if not args.model or m["name"] == args.model]
    if not models:
        raise SystemExit("FAIL: no matching model in lock file")
    if args.mode == "verify":
        for m in models:
            sig = m.get("signature") or {}
            if sig.get("kind") == "oci-sigstore":
                print(f"FAIL {m['name']}: signature kind 'oci-sigstore' requires OCI signature verification, which is not implemented — refusing (fail closed)")
                raise SystemExit(1)

    failures = 0
    for m in models:
        dest = args.weights_dir / m["name"]
        if not args.no_download:
            download(m, dest)
        on_disk = files_on_disk(dest)

        if args.mode == "record":
            m["files"] = {rel: sha256_of(p) for rel, p in on_disk.items()}
            print(f"RECORDED {m['name']}: {len(m['files'])} files at {m['revision']} (review before committing)")
            continue

        expected = m.get("files") or {}
        if not expected:
            print(f"FAIL {m['name']}: lock file has no hashes (run `record` and review first)")
            failures += 1
            continue
        missing = sorted(set(expected) - set(on_disk))
        extra = sorted(set(on_disk) - set(expected))
        bad = sorted(rel for rel in set(expected) & set(on_disk) if sha256_of(on_disk[rel]) != expected[rel])
        for label, items in (("missing", missing), ("unexpected", extra), ("hash mismatch", bad)):
            for rel in items:
                print(f"FAIL {m['name']}: {label}: {rel}")
        if missing or extra or bad:
            failures += 1
        else:
            print(f"PASS {m['name']}: {len(expected)} files match at {m['revision']}")

    if args.mode == "record":
        args.lock.write_text(json.dumps(lock, indent=2, sort_keys=False) + "\n")
        return 0
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
