"""The shared agent-dir creator/owner-enforcer.

Lives in letta/helpers (NOT function_sets — the loader scans that
package for tool functions and would schema-generate this helper, which
has no annotations and crashed boot).

1. mkdir the LEAF (not makedirs of parents) with EEXIST allowed;
2. lstat and refuse a symlink or non-directory;
3. open with O_NOFOLLOW|O_DIRECTORY;
4. fstat the fd — S_ISDIR and st_dev/st_ino must match the lstat;
5. uid from the fstat; fchown to (letta uid, letta gid) when it differs.

Error semantics: symlink/identity failures RAISE (ValueError);
an OSError from the fchown itself (e.g. EPERM as non-root) is a
warning-and-continue — check the startup ownership check reports the entry and callers keep
their own refusal rules.
"""

import os
import pwd as _pwd
import stat as _stat


def ensure_agent_dir(path) -> None:
    try:
        os.mkdir(path)  # leaf only; FileExistsError means it's already there
    except FileExistsError:
        pass
    _lst = os.lstat(path)
    if _stat.S_ISLNK(_lst.st_mode) or not _stat.S_ISDIR(_lst.st_mode):
        raise ValueError(f"{path} is a symlink or not a directory — refusing")
    _fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        _fst = os.fstat(_fd)
        if not _stat.S_ISDIR(_fst.st_mode) or (_fst.st_dev, _fst.st_ino) != (_lst.st_dev, _lst.st_ino):
            raise ValueError(f"{path} changed between lstat and open — refusing")
        try:
            _letta = _pwd.getpwnam("letta")
        except KeyError:
            return  # no letta user (dev host) — nothing to enforce
        if _fst.st_uid != _letta.pw_uid:
            try:
                os.fchown(_fd, _letta.pw_uid, _letta.pw_gid)
            except OSError as exc:
                # warn-and-continue (the docstring's stated
                # semantics — now actually implemented). the startup ownership check reports any
                # entry left non-letta-owned.
                import logging

                logging.getLogger("Letta.security").warning(
                    f"ensure_agent_dir: fchown failed for {path} ({exc}) — the startup ownership check will report it"
                )
    finally:
        os.close(_fd)
