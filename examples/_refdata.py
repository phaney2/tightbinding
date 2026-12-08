"""Locate the MATLAB reference inputs used by the Pt / NRL example scripts.

`Pt.xyz` and `pt.dat` live with the original MATLAB `master_response` source,
which is not in this repository and sits somewhere different on every machine
(see "MATLAB Source Reference" in CLAUDE.md).  Scripts must resolve them
through here rather than hardcoding a path -- several of them used to carry a
`C:\\Users\\haney\\master_response\\...` literal from an older machine.

Set the directory holding those files::

    $env:MASTER_RESPONSE_DIR = "D:\\master_response"     # PowerShell
    export MASTER_RESPONSE_DIR=~/master_response          # bash

Record the value for this machine in `CLAUDE.local.md`, not in a tracked file.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "MASTER_RESPONSE_DIR"


class ReferenceDataUnavailable(RuntimeError):
    """The MATLAB reference inputs are not present on this machine."""


def master_response_dir() -> Path:
    env = os.environ.get(ENV_VAR)
    if not env:
        raise ReferenceDataUnavailable(
            f"{ENV_VAR} is not set.  Point it at the directory holding the "
            "MATLAB 'master_response' reference inputs (Pt.xyz, pt.dat).")
    d = Path(os.path.expanduser(os.path.expandvars(env)))
    if not d.is_dir():
        raise ReferenceDataUnavailable(
            f"{ENV_VAR} = {str(d)!r} is not a directory.")
    return d


def master_response_file(name: str) -> Path:
    """Path to one reference input; raises if it is not there."""
    p = master_response_dir() / name
    if not p.is_file():
        raise ReferenceDataUnavailable(
            f"reference input not found:\n  {p}\n"
            f"({ENV_VAR} = {str(master_response_dir())!r})")
    return p


def pt_inputs() -> tuple[str, str]:
    """``(Pt.xyz, pt.dat)`` as strings, the pair every Pt script needs."""
    return str(master_response_file("Pt.xyz")), str(master_response_file("pt.dat"))


def skip_if_unavailable():
    """Return ``(xyz, dat)``, or print SKIPPED and exit 0 if data is absent.

    Lets these scripts be run on a machine without the MATLAB source without
    producing a traceback that looks like a code failure.
    """
    import sys
    try:
        return pt_inputs()
    except ReferenceDataUnavailable as exc:
        print(f"SKIPPED: {exc}")
        sys.exit(0)
