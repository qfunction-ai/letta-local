"""S-5: grep_files matching must STOP on a pathological pattern (the
regex module's timeout actually aborts; re's own cannot)."""

import time


class TestS5ReDoS:
    def test_pathological_pattern_times_out(self):
        """(a|aa)+b against 'a'*50 backtracks catastrophically in re; the
        regex module's search-time timeout must abort it within budget."""
        import regex

        pat = regex.compile("(a|aa)+b")
        start = time.monotonic()
        try:
            pat.search("a" * 50, timeout=2.0)
            raised = False
        except TimeoutError:
            raised = True
        elapsed = time.monotonic() - start
        assert raised, "the pathological match must be aborted"
        assert elapsed < 10, f"timeout must actually stop the match (took {elapsed:.1f}s)"

    def test_re_hangs_on_same_input(self):
        """The contrast case: re itself cannot stop — bounded proof with
        SIGALRM (the old 'timeout' never aborted the match)."""
        import re
        import signal

        pat = re.compile("(a|aa)+b")

        def handler(signum, frame):
            raise TimeoutError("re hang confirmed")

        signal.signal(signal.SIGALRM, handler)
        signal.alarm(3)
        start = time.monotonic()
        try:
            pat.search("a" * 50)
            raised = False
        except TimeoutError:
            raised = True
        finally:
            signal.alarm(0)
        elapsed = time.monotonic() - start
        assert raised, "re must hang (this proves the old code was unsafe)"
        assert elapsed >= 2.5, f"re must NOT abort early (took {elapsed:.1f}s)"
