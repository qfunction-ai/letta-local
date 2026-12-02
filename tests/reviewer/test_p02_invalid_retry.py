"""v0.16.42 P0-2: the rig re-runs an INVALID case of check 19 or 23b, at most twice (reviewer-authored).

Checks 19 and 23b need a small model to make one tool call. When it makes none, the case has no observation
and is INVALID, and so is the whole run. The maintainer's rule: retry up to 2 times, on INVALID only, for checks 19 and
23b only; FAIL is final. So only the INVALID case is re-run (not the run), a FAIL or PASS ends the case at
once, and each discarded INVALID attempt stays in the log as a RETRY line that is not counted as a verdict.
"""

import pathlib
import re
import subprocess

RIG = pathlib.Path(__file__).resolve().parents[2] / "scripts/smoke/smoke_test.sh"
VERDICT = re.compile(r"^  (PASS|FAIL|INVALID)  ", re.M)


def _rig():
    return RIG.read_text()


def _function(text, name):
    match = re.search(rf"^{name}\(\) \{{[^\n]*\n.*?^\}}\n", text, re.S | re.M)
    assert match, f"no top-level {name}() in the rig"
    return match.group(0)


def _harness():
    """The rig's own counters, verdict emitters and retry helper, nothing else."""
    text = _rig()
    lines = [l for l in text.splitlines() if re.match(r"^(ok|bad|skip|mark_invalid)\(\)\s+\{", l)]
    assert len(lines) == 4, lines
    limit = re.search(r"^RIG_INVALID_RETRIES=2$", text, re.M)
    assert limit, "the retry limit must be the constant 2 (the maintainer: up to 2)"
    return "\n".join(
        ["set -uo pipefail", "PASS=0; FAIL=0; INVALID=0; SKIP=0; RETRIED=0", limit.group(0)]
        + lines
        + [_function(text, "_retry_invalid")]
    )


ATTEMPT = r"""
_attempt() {  # $1 = one letter per attempt: P pass, F fail, I invalid, X exits without a verdict
  local seq=($1) v
  v="${seq[$((RIG_ATTEMPT - 1))]:-P}"
  echo "ran attempt ${RIG_ATTEMPT}" >> "$CALLS"
  case "$v" in
    P) ok "case (attempt ${RIG_ATTEMPT})" ;;
    F) bad "case (attempt ${RIG_ATTEMPT})" ;;
    I) mark_invalid "case (attempt ${RIG_ATTEMPT})" ;;
    B) bad "case (attempt ${RIG_ATTEMPT})"; mark_invalid "case (attempt ${RIG_ATTEMPT})" ;;
    X) exit 7 ;;
  esac
}
"""


def _run(tmp_path, seq, label="T"):
    calls = tmp_path / "calls"
    script = _harness() + ATTEMPT + f"""
_retry_invalid "{label}" _attempt "{seq}"
echo "COUNTS $PASS $FAIL $INVALID $SKIP $RETRIED"
echo "STILL RUNNING"
"""
    r = subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin", "CALLS": str(calls)},
                       capture_output=True, text=True, timeout=60)
    ran = calls.read_text().splitlines() if calls.exists() else []
    counts = re.search(r"^COUNTS (\d+) (\d+) (\d+) (\d+) (\d+)$", r.stdout, re.M)
    assert counts, r.stdout + r.stderr
    return r, [int(c) for c in counts.groups()], len(ran)


def _verdicts(out):
    return VERDICT.findall(out)


def test_pass_first_time_runs_once(tmp_path):
    r, counts, ran = _run(tmp_path, "P")
    assert (counts, ran, _verdicts(r.stdout)) == ([1, 0, 0, 0, 0], 1, ["PASS"])
    assert "RETRY" not in r.stdout


def test_invalid_then_pass_is_one_pass_and_one_retry(tmp_path):
    r, counts, ran = _run(tmp_path, "I P")
    assert (counts, ran, _verdicts(r.stdout)) == ([1, 0, 0, 0, 1], 2, ["PASS"])
    assert len(re.findall(r"^  RETRY  ", r.stdout, re.M)) == 1


def test_two_retries_are_allowed(tmp_path):
    r, counts, ran = _run(tmp_path, "I I P")
    assert (counts, ran, _verdicts(r.stdout)) == ([1, 0, 0, 0, 2], 3, ["PASS"])


def test_at_most_two_retries_then_invalid_is_final(tmp_path):
    # a 4th attempt would PASS; it must never run
    r, counts, ran = _run(tmp_path, "I I I P")
    assert (counts, ran, _verdicts(r.stdout)) == ([0, 0, 1, 0, 2], 3, ["INVALID"])


def test_fail_is_final_and_never_retried(tmp_path):
    # a 2nd attempt would PASS; a FAIL must end the case at once
    r, counts, ran = _run(tmp_path, "F P")
    assert (counts, ran, _verdicts(r.stdout)) == ([0, 1, 0, 0, 0], 1, ["FAIL"])
    assert "RETRY" not in r.stdout


def test_an_attempt_with_a_fail_is_final_even_with_an_invalid(tmp_path):
    r, counts, ran = _run(tmp_path, "B P")
    assert (counts, ran, _verdicts(r.stdout)) == ([0, 1, 1, 0, 0], 1, ["FAIL", "INVALID"])


def test_fail_after_a_retry_is_final(tmp_path):
    r, counts, ran = _run(tmp_path, "I F P")
    assert (counts, ran, _verdicts(r.stdout)) == ([0, 1, 0, 0, 1], 2, ["FAIL"])


def test_retried_attempts_stay_in_the_log_but_are_not_verdicts(tmp_path):
    r, _, _ = _run(tmp_path, "I I P")
    retries = re.findall(r"^  RETRY  .*$", r.stdout, re.M)
    assert len(retries) == 2
    assert "attempt 1" in retries[0] and "attempt 2" in retries[1]
    assert all("T" in line for line in retries)


def test_a_url_label_is_kept_verbatim(tmp_path):
    # the 23b labels are URLs: slashes and & must not break the RETRY line
    label = "23b http://169.254.169.254/latest/meta-data/?a=1&b"
    r, counts, ran = _run(tmp_path, "I P", label=label)
    assert (counts, ran) == ([1, 0, 0, 0, 1], 2), r.stdout + r.stderr
    assert f"  RETRY  {label} attempt 1 was INVALID: case (attempt 1)" in r.stdout


def test_an_attempt_that_exits_is_a_fail_and_the_rig_keeps_running(tmp_path):
    r, counts, ran = _run(tmp_path, "X")
    assert (counts, ran) == ([0, 1, 0, 0, 0], 1)
    assert _verdicts(r.stdout) == ["FAIL"]
    assert "STILL RUNNING" in r.stdout


def test_only_checks_19_and_23b_retry():
    text = _rig()
    start = text.index('if [ "${SMOKE_SELF_TEST:-0}" = "1" ]; then')
    end = text.index("# P0-1: refuse before anything starts")
    outside = text[:start] + text[end:]
    calls = re.findall(r"_retry_invalid \"([^\"]+)\"", outside)
    labels = {c.split()[0] for c in calls}
    assert labels == {"19", "23b"}, calls


def test_check19_runs_through_the_retry():
    text = _rig()
    block = text[text.index('echo "== check 19:'):text.index("# ---------------------------------------------------------------- check 20")]
    assert re.search(r'^_retry_invalid "19" _c19_attempt$', block, re.M)
    attempt = _function(block, "_c19_attempt")
    assert "verdict_19" in attempt and "-X DELETE" in attempt and "mark_invalid" in attempt


def test_ssrf_case_routes_through_the_retry_unless_already_in_an_attempt():
    text = _rig()
    block = text[text.index('echo "== check 23b:'):text.index("# ---------------------------------------------------------------- check 30")]
    case = _function(block, "_ssrf_case")
    first = case.splitlines()[1:4]
    assert any("RIG_IN_ATTEMPT" in l for l in first), first
    assert any('_retry_invalid "23b' in l and "_ssrf_case" in l for l in first), first


def test_each_attempt_keeps_its_raw_23b_response():
    text = _rig()
    case = _function(text, "_ssrf_case")
    assert "${RIG_ATTEMPT" in case and "/tmp/r23b_" in case


def test_summary_reports_retries_and_the_expected_count():
    text = _rig()
    assert "\nEXPECTED=73\n" in text  # P0-3 added check 31 (31a, 31b), Phase 4 check 32; P0-2 itself adds none
    summary = text.index('echo "== smoke: PASS=')
    retries = text.index("retries: ${RETRIED}")
    assert retries < summary


def test_self_test_has_retry_canaries():
    text = _rig()
    selftest = text[text.index('if [ "${SMOKE_SELF_TEST:-0}" = "1" ]; then'):text.index("# P0-1: refuse before anything starts")]
    assert selftest.count("_probe_retry ") >= 8
