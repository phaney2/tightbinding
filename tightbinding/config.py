"""YAML configuration parsing."""

import os

import numpy as np
import yaml

#: system keys holding a filesystem path to an input file.  These are expanded
#: for ``$VAR`` / ``${VAR}`` / ``~`` so a config can be shared between machines
#: instead of carrying one machine's absolute path.
_PATH_KEYS = ('wannier_tb', 'wannier_hr', 'wannier_centres')


def load_config(path: str) -> dict:
    """Read YAML config file and return a validated parameter dict.

    The returned dict has top-level keys: 'system', 'hopping', 'onsite',
    'calc', 'output'.  Lattice vectors and eflist are converted to numpy arrays.

    Input-file paths under 'system' may use environment variables and ``~``;
    see ``_PATH_KEYS``.
    """
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)

    _expand_paths(cfg)
    _validate(cfg)
    _convert_arrays(cfg)
    return cfg


def _expand_paths(cfg: dict) -> None:
    """Expand ``$VAR``/``~`` in input-file paths, and check they resolved.

    An unset variable would otherwise be passed through literally and surface
    as a confusing 'no such file: ${MOS2_DIR}/mos2_tb.dat' much later.
    """
    sys_cfg = cfg.get('system') or {}
    for key in _PATH_KEYS:
        raw = sys_cfg.get(key)
        if not isinstance(raw, str):
            continue
        expanded = os.path.expanduser(os.path.expandvars(raw))
        if '$' in expanded:
            raise ValueError(
                f"system.{key} = {raw!r} still contains an unexpanded "
                f"environment variable after expansion ({expanded!r}). "
                "Set it, or write a literal path.")
        sys_cfg[key] = expanded


def _validate(cfg: dict) -> None:
    """Check that required sections and keys exist."""
    for section in ('system', 'calc'):
        if section not in cfg:
            raise ValueError(f"Missing required config section: '{section}'")

    # hopping section is required unless using Wannier input
    is_wannier = 'wannier_hr' in cfg.get('system', {}) or \
                 'wannier_tb' in cfg.get('system', {})
    if not is_wannier and 'hopping' not in cfg:
        raise ValueError("Missing required config section: 'hopping'")

    sys = cfg['system']
    # lattice_vectors required unless using wannier_tb (which contains them)
    if 'lattice_vectors' not in sys and 'wannier_tb' not in sys:
        raise ValueError("Missing system.lattice_vectors")

    # Wannier input bypasses lattice_type/positions/basis requirements
    if 'wannier_hr' not in sys and 'wannier_tb' not in sys:
        # Must have either lattice_type or positions
        if 'lattice_type' not in sys and 'positions' not in sys:
            raise ValueError(
                "system must have either 'lattice_type' or 'positions'"
            )

        # system.basis is required unless per-atom basis is given via positions
        if 'basis' not in sys and 'positions' not in sys:
            raise ValueError("Missing system.basis")

    if 'type' not in cfg['calc']:
        raise ValueError("Missing calc.type")

    # Placement/type of the Wannier-gauge switch, checked here so a typo or a
    # stale calc.wannier_r fails at load rather than mid-sweep.
    from .calc.wannier_gauge import validate_wannier_r
    validate_wannier_r(cfg)


def _convert_arrays(cfg: dict) -> None:
    """Convert list-of-lists to numpy arrays where appropriate."""
    sys = cfg['system']
    if 'lattice_vectors' in sys:
        lv = sys['lattice_vectors']
        sys['lattice_vectors'] = np.array(lv, dtype=float)

    # Convert position coords to numpy arrays
    if 'positions' in sys:
        for pos in sys['positions']:
            pos['coord'] = np.array(pos['coord'], dtype=float)

    calc = cfg['calc']
    if 'nk' in calc:
        calc['nk'] = list(calc['nk'])
    if 'ef' in calc:
        calc['ef'] = np.array(calc['ef'], dtype=float)
    if 'eflist' in calc:
        calc['eflist'] = np.array(calc['eflist'], dtype=float)
    if 'omega1list' in calc:
        calc['omega1list'] = np.array(calc['omega1list'], dtype=float)

    # kpath points
    if 'kpath' in calc:
        kp = calc['kpath']
        if 'points' in kp:
            for name, coords in kp['points'].items():
                kp['points'][name] = np.array(coords, dtype=float)
