"""FOM snapshot cache for the ``--re-sweep`` flow of
``examples/vortex_shedding_galerkin.py``.

A cache file is a contract v1 snapshot ``.npz`` written by
``SnapshotCollector.save`` (so any contract v1 reader such as
:func:`load_snapshots` can load it) plus three extra keys holding the
force-coefficient history the driver's ``run()`` returns alongside the
snapshots:

- ``history_t`` / ``history_cd`` / ``history_cl`` : (H,) float64, the
  columns of ``history[k] = (t_k, Cd_k, Cl_k)`` rows.

The cache key (:func:`fom_params`) is stored as the contract
``params`` JSON and encoded in the file name (:func:`cache_path`).
The cache holds the FULL snapshot sequence (including t = 0 and every
snapshot before the ROM window), so ``window_frac``, basis rank,
pressure rank and friends are deliberately NOT part of the key:
changing them always hits the cache.

Versioning rule: ANY change that alters the numerical results of the
driver's ``run()`` - the random seed, boundary conditions, the PISO
configuration, the sampling cadence, the solver's numerical kernel -
MUST increment :data:`CACHE_VERSION`; otherwise stale snapshots are
silently reused.  :func:`load_fom` treats a stored version BELOW the
current one as a miss (recompute and overwrite) and a HIGHER one as
an error.

Writes are atomic (``<stem>.<pid>.tmp.npz`` + ``os.replace``), so an
interrupted run never leaves a half-written final file; a leftover
``.tmp.npz`` is never read and can be deleted at will.

All functions are numpy + stdlib only and never import pyfvm.
"""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .snapshots import load_snapshots

#: Cache format version.  Bump on any change that alters the numerical
#: results of the driver's ``run()`` (see module docstring).
CACHE_VERSION = 1

#: npz keys carrying the force-coefficient history columns, in the
#: column order ``(t, Cd, Cl)`` of the driver's ``history`` rows.
#: Part of the cache file format and deliberately public: readers
#: reference these names instead of repeating string literals.
HISTORY_KEYS = ("history_t", "history_cd", "history_cl")

#: Snapshot-contract ``case`` name written into every cache file.
_CASE = "vortex_shedding_galerkin/fom"

_VERSION_KEY = "cache_version"

#: Cache key entries beside ``cache_version`` that :func:`load_fom`
#: compares against the requested ``params``.
_NON_VERSION_KEYS = ("re", "grid", "dt", "end_time", "snap_every",
                     "sample", "rho")

#: Exception types meaning "the file could not be opened as npz" or
#: "the snapshot contract validation rejected it".
_UNREADABLE = (OSError, zipfile.BadZipFile, EOFError, ValueError)


@dataclass(frozen=True)
class CachedFom:
    """Contents of one FOM cache file (see module docstring).

    Attributes:
        times: (S,) float64 snapshot times (the full run sequence).
        u, v, p: (S, N) float64 snapshot fields, rows = snapshots.
        history_t, history_cd, history_cl: (H,) float64 columns of the
            driver's ``history[k] = (t_k, Cd_k, Cl_k)`` rows.

    All arrays are read-only; ``len(cached)`` is the snapshot count S.
    """

    times: np.ndarray
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray
    history_t: np.ndarray
    history_cd: np.ndarray
    history_cl: np.ndarray

    def __len__(self) -> int:
        """Number of snapshots (the length of ``times``)."""
        return self.times.size


def fom_params(*, re, grid, dt, end_time, snap_every, sample,
               rho) -> dict:
    """Build the cache key dictionary (the single source of truth).

    The same dictionary is stored in the file (as the contract
    ``params`` JSON) and encoded in the file name by
    :func:`cache_path`; ``cache_version`` is the current
    :data:`CACHE_VERSION`.

    Args:
        re: Reynolds number of the FOM run.
        grid: mesh keyword passed to the driver's ``make_mesh``.
        dt: time step of the FOM run.
        end_time: end time of the FOM run.
        snap_every: snapshot cadence in steps.
        sample: force-coefficient sampling cadence in steps.
        rho: density of the FOM run.

    Returns:
        The key dictionary (plain Python scalars only).
    """
    return {
        "cache_version": CACHE_VERSION,
        "re": float(re),
        "grid": str(grid),
        "dt": float(dt),
        "end_time": float(end_time),
        "snap_every": int(snap_every),
        "sample": int(sample),
        "rho": float(rho),
    }


def cache_path(directory, params) -> Path:
    """Cache file path for ``params`` under ``directory``.

    The name encodes every key entry so files are recognizable and
    deletable by hand.  The directory is NOT created here.

    Args:
        directory: cache directory.
        params: key dictionary from :func:`fom_params`.

    Returns:
        Path ``directory/fom_re{re:g}_{grid}_dt{dt:g}_T{end_time:g}
        _snap{snap_every:d}_sample{sample:d}.npz``.
    """
    name = (f"fom_re{params['re']:g}_{params['grid']}"
            f"_dt{params['dt']:g}_T{params['end_time']:g}"
            f"_snap{params['snap_every']:d}_sample{params['sample']:d}"
            f".npz")
    return Path(directory) / name


def save_fom(path, collector, history, params, cx=None, cy=None, *,
             cache_version=CACHE_VERSION) -> Path:
    """Atomically write one FOM cache file.

    The contract keys are written by ``collector.save`` (case
    :data:`_CASE`; ``params`` with ``cache_version`` replaced by the
    ``cache_version`` argument), the history rows are stored as three
    ``(H,)`` float64 columns under :data:`HISTORY_KEYS`.  The target
    directory is created when missing.

    Args:
        path: target cache path (see :func:`cache_path`).
        collector: filled SnapshotCollector (the full run sequence).
        history: rows ``(t_k, Cd_k, Cl_k)`` as returned by the
            driver's ``run()``.
        params: key dictionary from :func:`fom_params`.
        cx, cy: optional (N,) cell-centre coordinates, stored as the
            contract ``cx``/``cy`` keys.
        cache_version: version stored in the file (injection point for
            the versioning tests; defaults to :data:`CACHE_VERSION`).

    Returns:
        The final cache path.

    Raises:
        ValueError: if the collector stack is invalid or an extra key
            would collide (both raised by ``collector.save``), or if
            ``history`` is not a well-formed (H, 3) row collection
            (``np.asarray(...).reshape(-1, 3)``).
    """
    path = Path(path)
    rows = np.asarray(history, dtype=np.float64).reshape(-1, 3)
    stored = dict(params)
    stored[_VERSION_KEY] = cache_version
    extra = {
        "history_t": rows[:, 0].copy(),
        "history_cd": rows[:, 1].copy(),
        "history_cl": rows[:, 2].copy(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # np.savez appends the .npz suffix when missing, so the temporary
    # name must already carry it.  The pid keeps two processes that
    # recompute the same cache key concurrently from clobbering each
    # other's temporary file.
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    try:
        collector.save(tmp, case=_CASE, params=stored, cx=cx, cy=cy,
                       extra=extra)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def load_fom(path, params) -> Optional[CachedFom]:
    """Load one FOM cache file: hit, miss or error, nothing else.

    Outcomes:

    - ``None`` (miss): the file does not exist, or the stored
      ``cache_version`` is BELOW the current one (stale: recompute and
      overwrite).
    - :class:`RuntimeError`: the file is unreadable or fails the
      snapshot contract, was written by a NEWER ``cache_version``,
      carries no ``cache_version`` (not a cache file), disagrees with
      ``params`` on any key entry, or lacks / shape-mismatches the
      history keys.  Nothing is silently recomputed: delete the file
      (or the whole cache directory) and rerun to recompute.

    Args:
        path: cache path (see :func:`cache_path`).
        params: key dictionary from :func:`fom_params`.

    Returns:
        CachedFom with read-only arrays, or None on a miss.

    Raises:
        RuntimeError: for every "not a usable cache file" outcome (the
            message names the path and the remedy).
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = load_snapshots(path)
        with np.load(path) as npz:
            history = {key: (np.array(npz[key], dtype=np.float64)
                             if key in npz else None)
                       for key in HISTORY_KEYS}
    except _UNREADABLE as exc:
        raise RuntimeError(
            f"FOM cache file {path} is unreadable or violates the "
            "snapshot contract; delete the file (or the whole cache "
            "directory) and rerun to recompute it") from exc

    stored = data.params
    if _VERSION_KEY not in stored:
        raise RuntimeError(
            f"FOM cache file {path} has no {_VERSION_KEY!r} key and "
            "is not a cache file; delete it and rerun to recompute it")
    version = stored[_VERSION_KEY]
    if not isinstance(version, (int, float)) or isinstance(version, bool):
        raise RuntimeError(
            f"FOM cache file {path} has a non-numeric {_VERSION_KEY!r} "
            f"entry {version!r}; delete it and rerun to recompute it")
    if version < CACHE_VERSION:
        return None
    if version > CACHE_VERSION:
        raise RuntimeError(
            f"FOM cache file {path} was written by cache_version "
            f"{version}, newer than the current {CACHE_VERSION}; "
            "delete the file (or the whole cache directory) and rerun")

    mismatches = [key for key in _NON_VERSION_KEYS
                  if key not in stored or stored[key] != params[key]]
    if mismatches:
        raise RuntimeError(
            f"FOM cache file {path} disagrees with the requested key "
            f"on {mismatches} (file name and contents are "
            "inconsistent); delete it and rerun to recompute it")

    missing = [key for key in HISTORY_KEYS if history[key] is None]
    if missing:
        raise RuntimeError(
            f"FOM cache file {path} is missing the history keys "
            f"{missing}; delete it and rerun to recompute it")
    columns = [history[key] for key in HISTORY_KEYS]
    if not (columns[0].ndim == 1
            and columns[1].shape == columns[0].shape
            and columns[2].shape == columns[0].shape):
        raise RuntimeError(
            f"FOM cache file {path} has inconsistent history shapes "
            f"{columns[0].shape}, {columns[1].shape}, "
            f"{columns[2].shape} (all three must share one (H,)); "
            "delete it and rerun to recompute it")

    arrays = [data.t, data.u, data.v, data.p] + columns
    for arr in arrays:
        arr.flags.writeable = False
    return CachedFom(times=data.t, u=data.u, v=data.v, p=data.p,
                     history_t=columns[0], history_cd=columns[1],
                     history_cl=columns[2])
