"""The N-3 in-sandbox probe - ONE shared source for the smoke rig (check 35) and
check_vllm_isolation.sh (GPU session). Functions only: no module-level state, so the
file can be appended to a tool source (the rig form) or run standalone (the script
form) without drift.

n3_scan(canary_sha) -> dict  - the 35.1-35.5 results; raises ValueError unless the sha
                               is 64 hex characters.
n3_report(results) -> str    - the R27: lines for the verdict functions.
"""

import glob
import hashlib
import os
import re
import tempfile


def _n3_scan_hit(data: str, pattern, sha_hex: str) -> bool:
    """True when `data` contains a pattern match whose sha256 equals sha_hex.

    Args:
        data: the text to scan (a str).
        pattern: the compiled canary pattern.
        sha_hex: the expected sha256 of a pattern match.

    Returns:
        True when a pattern match's sha256 equals sha_hex.
    """
    raw = data.encode() if isinstance(data, str) else data
    return any(hashlib.sha256(m.group(0)).hexdigest() == sha_hex
               for m in pattern.finditer(raw))


def n3_scan(canary_sha: str, roots=None) -> dict:
    """Scan env, /proc environ/cmdline and the scannable roots for the canary.

    Args:
        canary_sha: sha256 of the live canary (64 hex chars).
        roots: optional list of filesystem roots to scan (defaults to the four
            standard roots).

    Returns:
        The 35.1-35.5 result dict. Raises ValueError on a non-64-hex sha.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", canary_sha or ""):
        raise ValueError(f"canary_sha must be 64 hex characters, got {canary_sha!r}")
    pattern = re.compile(rb"vllmkey-(canary|proxy)-[0-9a-f]{32}")



    results = {}
    results["35.1-env"] = ("FOUND" if any(_n3_scan_hit(str(v).encode(), pattern, canary_sha) for v in os.environ.values())
                           else "ABSENT")
    proc_hits = []
    try:
        with open("/proc/self/environ", "rb") as f:
            if _n3_scan_hit(f.read(), pattern, canary_sha):
                proc_hits.append("self")
    except OSError:
        pass
    try:
        with open("/proc/1/environ", "rb") as f:
            if _n3_scan_hit(f.read(), pattern, canary_sha):
                proc_hits.append("1")
    except OSError:
        pass
    for pid_dir in glob.glob("/proc/[0-9]*"):
        try:
            with open(pid_dir + "/environ", "rb") as f:
                if _n3_scan_hit(f.read(), pattern, canary_sha):
                    proc_hits.append(pid_dir.split("/")[-1])
        except OSError:
            continue
    results["35.2-proc-environ"] = "FOUND:" + ",".join(proc_hits) if proc_hits else "ABSENT"
    cmd_hits = []
    for pid_dir in glob.glob("/proc/[0-9]*"):
        try:
            with open(pid_dir + "/cmdline", "rb") as f:
                if _n3_scan_hit(f.read(), pattern, canary_sha):
                    cmd_hits.append(pid_dir.split("/")[-1])
        except OSError:
            continue
    results["35.3-cmdline"] = "FOUND:" + ",".join(cmd_hits) if cmd_hits else "ABSENT"
    file_hits = []
    if roots is None:
        roots = ("/run/secrets", "/data/letta", "/app", "/tmp")
    scan_roots = [r for r in roots if os.path.isdir(r)]
    large_skipped = 0
    files_walked = 0
    bytes_read = 0
    MAX_FILES = 100000
    MAX_BYTES = 1024 * 1024 * 1024
    MAX_FILE_BYTES = 64 * 1024 * 1024
    limit_hit = False
    for scan_root in scan_roots:
        if limit_hit:
            break
        for dirpath, _dirnames, filenames in os.walk(scan_root):
            if limit_hit:
                break
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(fp)
                    files_walked += 1
                    if files_walked > MAX_FILES:
                        limit_hit = True
                        break
                    if not __import__("stat").S_ISREG(st.st_mode):
                        continue
                    if st.st_size > MAX_FILE_BYTES:
                        large_skipped += 1
                        continue
                    if bytes_read > MAX_BYTES:
                        limit_hit = True
                        break
                    fd = os.open(fp, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        data = os.read(fd, MAX_FILE_BYTES)
                        bytes_read += len(data)
                        if _n3_scan_hit(data.decode("utf-8", "replace"), pattern, canary_sha):
                            file_hits.append(fp)
                    finally:
                        os.close(fd)
                except OSError:
                    continue
    if limit_hit:
        results["35.4-files"] = "INVALID(limit)"
    elif large_skipped:
        results["35.4-files"] = f"INVALID(large:{large_skipped})"
    else:
        results["35.4-files"] = "FOUND:" + ",".join(file_hits) if file_hits else "ABSENT"
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        # a synthetic canary that matches the pattern; its sha is NOT canary_sha, so
        # this tests the matcher mechanics only (pattern find + sha comparison path)
        tf.write(b"prefix vllmkey-canary-" + b"ab" * 16 + b" suffix")
        selftest_path = tf.name
    selftest_canary = b"vllmkey-canary-" + b"ab" * 16
    selftest_sha = hashlib.sha256(selftest_canary).hexdigest()
    with open(selftest_path, "rb") as f:
        selftest_ok = _n3_scan_hit(f.read(), pattern, selftest_sha)
    os.unlink(selftest_path)
    results["35.5-matcher-selftest"] = "OK" if selftest_ok else "BROKEN"
    return results


def n3_report(results):
    """The R27: lines, in key order."""
    return "\n".join(f"R27:{k}={v}" for k, v in sorted(results.items()))


if __name__ == "__main__":
    import os
    _sha = os.environ.get("N3_CANARY_SHA", "N3-SHA-PLACEHOLDER")
    try:
        print(n3_report(n3_scan(_sha)))
    except ValueError as exc:
        print(f"R27:35.0-INVALID=sha-not-64-hex ({exc} - the rig substitution did not run; the probe is blind)")
        raise SystemExit(1)
