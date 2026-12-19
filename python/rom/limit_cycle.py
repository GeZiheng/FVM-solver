"""Limit-cycle diagnostics for windowed ROM snapshot records.

The ``--re-sweep`` flow of ``examples/vortex_shedding_galerkin.py``
stacks one windowed snapshot record per Reynolds number into a joint
POD basis; a member whose window still holds the start-up transient
silently biases that basis.  The helpers here quantify, with pure
numpy, whether a record is already on its limit cycle:

- ``local_extrema``      : strict interior local maxima and minima --
                           a sample counts only when it is strictly
                           larger / smaller than BOTH neighbours (no
                           plateau detection), endpoints never do;
- ``oscillation_metrics``: amplitude ``0.5 * (mean of maxima - mean
                           of minima)``, independent of any constant
                           offset in the signal, and period, the mean
                           time spacing of successive maxima;
- ``block_stationarity`` : the record is split into contiguous blocks
                           (``np.array_split``, sizes equal up to
                           +/-1), and the per-block statistics are
                           compared against the LAST block, which is
                           therefore the stationary reference window.

All functions are numpy + stdlib only and never import pyfvm, so the
unit tests exercise them without the binding.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field

import numpy as np


def local_extrema(signal) -> tuple[np.ndarray, np.ndarray]:
    """Strict interior local maxima and minima of a 1-D signal.

    Sample ``s[i]`` is a strict local maximum when ``s[i] > s[i-1]``
    and ``s[i] > s[i+1]``; strict minima analogously with ``<``.  Only
    interior samples qualify -- the endpoints never do, and plateaus
    (equal neighbours) are skipped.

    Args:
        signal: 1-D array-like of samples.

    Returns:
        Tuple ``(maxima, minima)`` of ascending ``np.intp`` index
        arrays; both empty when the signal has fewer than 3 samples.

    Raises:
        ValueError: if ``signal`` is not 1-D.
    """
    s = np.asarray(signal, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"signal must be 1-D, got shape {s.shape}")
    center = s[1:-1]
    maxima = np.flatnonzero((center > s[:-2]) & (center > s[2:])) + 1
    minima = np.flatnonzero((center < s[:-2]) & (center < s[2:])) + 1
    return maxima, minima


def oscillation_metrics(times, signal) -> tuple[float, float]:
    """Amplitude and period of one oscillating record.

    ``amplitude = 0.5 * (mean of the maxima - mean of the minima)`` is
    independent of any constant offset in the signal; ``period`` is the
    mean spacing of successive maxima, taken from ``times`` (no
    uniform-step assumption).

    Args:
        times: 1-D array-like of sample times, aligned with ``signal``.
        signal: 1-D array-like of samples.

    Returns:
        Tuple ``(amplitude, period)`` of floats.

    Raises:
        ValueError: if ``times`` / ``signal`` are not 1-D or have
            unequal lengths, or the record has fewer than 2 strict
            local maxima or fewer than 1 strict local minimum.
    """
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(signal, dtype=np.float64)
    if t.ndim != 1 or s.ndim != 1:
        raise ValueError(f"times and signal must be 1-D, got shapes "
                         f"{t.shape} and {s.shape}")
    if t.size != s.size:
        raise ValueError(f"times and signal must have equal lengths, "
                         f"got {t.size} and {s.size}")
    maxima, minima = local_extrema(s)
    if maxima.size < 2:
        raise ValueError(f"need at least 2 strict local maxima for a "
                         f"period, got {maxima.size}")
    if minima.size < 1:
        raise ValueError(f"need at least 1 strict local minimum for an "
                         f"amplitude, got {minima.size}")
    amplitude = 0.5 * (float(s[maxima].mean()) - float(s[minima].mean()))
    period = float(np.diff(t[maxima]).mean())
    return amplitude, period


@dataclass(frozen=True)
class BlockStationarity:
    """Per-block limit-cycle statistics of one record.

    See :func:`block_stationarity` for how the blocks are formed.  All
    fields are ``(B,)`` float64 arrays.  The ``dev_*`` arrays hold the
    relative deviations ``value / value[-1] - 1`` against the LAST
    block (the reference window); their last entry is exactly ``0.0``.
    """

    t_start: np.ndarray
    t_end: np.ndarray
    amplitude: np.ndarray
    cd_mean: np.ndarray
    period: np.ndarray
    dev_amplitude: np.ndarray = field(init=False)
    dev_cd_mean: np.ndarray = field(init=False)
    dev_period: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        for name, values in (("dev_amplitude", self.amplitude),
                             ("dev_cd_mean", self.cd_mean),
                             ("dev_period", self.period)):
            values = np.asarray(values, dtype=np.float64)
            dev = values / values[-1] - 1.0
            dev[-1] = 0.0
            object.__setattr__(self, name, dev)

    @property
    def max_deviation(self) -> float:
        """Largest absolute relative deviation over the three ``dev_*``
        arrays."""
        return float(max(np.max(np.abs(self.dev_amplitude)),
                         np.max(np.abs(self.dev_cd_mean)),
                         np.max(np.abs(self.dev_period))))


def block_stationarity(times, cl, cd, n_blocks=6,
                       min_peaks=3) -> BlockStationarity:
    """Windowed limit-cycle statistics of one lift/drag-like record.

    The sample index range ``[0, len(times))`` is split into
    ``n_blocks`` contiguous blocks with ``np.array_split`` (block sizes
    equal up to +/-1).  Per block ``b``: ``amplitude`` and ``period``
    come from :func:`oscillation_metrics` on ``times[blk]`` /
    ``cl[blk]``; ``cd_mean`` is the mean of ``cd[blk]``; ``t_start`` /
    ``t_end`` are the first / last sample times of the block.  The
    deviations ``dev_*`` of the returned :class:`BlockStationarity`
    are relative to the LAST block, so a stationary record shows
    ``max_deviation`` near zero while a block that still carries a
    transient deviates strongly.

    Args:
        times: 1-D array-like of sample times, aligned with ``cl``.
        cl: 1-D array-like of the oscillating signal (e.g. lift).
        cd: 1-D array-like of the slowly varying signal (e.g. drag)
            whose per-block mean tracks the drift of the mean level.
        n_blocks: number of contiguous blocks, must be >= 2.
        min_peaks: minimum number of strict local maxima required per
            block, must be >= 2.

    Returns:
        BlockStationarity over the ``n_blocks`` windows.

    Raises:
        ValueError: if ``n_blocks < 2``, ``min_peaks < 2``, the inputs
            are not 1-D or have unequal lengths, a block is empty or
            has fewer than ``min_peaks`` maxima (the message names the
            block index), or the last block's ``cd_mean`` is zero (the
            relative deviations could not be formed).
    """
    t = np.asarray(times, dtype=np.float64)
    cl_arr = np.asarray(cl, dtype=np.float64)
    cd_arr = np.asarray(cd, dtype=np.float64)
    n_blocks = operator.index(n_blocks)
    min_peaks = operator.index(min_peaks)
    if t.ndim != 1 or cl_arr.ndim != 1 or cd_arr.ndim != 1:
        raise ValueError(f"times, cl and cd must be 1-D, got shapes "
                         f"{t.shape}, {cl_arr.shape} and {cd_arr.shape}")
    if not (t.size == cl_arr.size == cd_arr.size):
        raise ValueError(f"times, cl and cd must have equal lengths, "
                         f"got {t.size}, {cl_arr.size} and {cd_arr.size}")
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2, got {n_blocks}")
    if min_peaks < 2:
        raise ValueError(f"min_peaks must be >= 2, got {min_peaks}")

    blocks = np.array_split(np.arange(t.size), n_blocks)
    t_start = np.empty(n_blocks, dtype=np.float64)
    t_end = np.empty(n_blocks, dtype=np.float64)
    amplitude = np.empty(n_blocks, dtype=np.float64)
    cd_mean = np.empty(n_blocks, dtype=np.float64)
    period = np.empty(n_blocks, dtype=np.float64)
    for b, blk in enumerate(blocks):
        idx = np.asarray(blk)
        if idx.size == 0:
            raise ValueError(f"block {b} is empty: {t.size} samples do "
                             f"not fill {n_blocks} blocks")
        maxima = local_extrema(cl_arr[idx])[0]
        if maxima.size < min_peaks:
            raise ValueError(f"block {b} (samples {idx[0]}..{idx[-1]}) "
                             f"has only {maxima.size} strict local "
                             f"maxima, fewer than min_peaks={min_peaks}")
        try:
            amplitude[b], period[b] = oscillation_metrics(t[idx],
                                                          cl_arr[idx])
        except ValueError as exc:
            raise ValueError(f"block {b}: {exc}") from exc
        cd_mean[b] = float(cd_arr[idx].mean())
        t_start[b] = float(t[idx[0]])
        t_end[b] = float(t[idx[-1]])
    if cd_mean[-1] == 0.0:
        raise ValueError(f"the last block (index {n_blocks - 1}) has "
                         "cd_mean == 0; relative deviations cannot be "
                         "formed")
    return BlockStationarity(t_start=t_start, t_end=t_end,
                             amplitude=amplitude, cd_mean=cd_mean,
                             period=period)
