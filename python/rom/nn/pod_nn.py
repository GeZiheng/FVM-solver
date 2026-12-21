"""Non-intrusive POD-NN: an MLP mapping parameters to POD coefficients.

The regression target is the matrix of POD coefficients built by
projecting snapshots onto one or two POD-like bases; :class:`PodNnRom`
stacks ``Y = [a_u | a_v]``, fits :class:`PodNn` on it and reconstructs
fields through the bases' ``reconstruct``.  Nothing here solves the
FOM equations -- the network only interpolates the coefficient maps.

Shapes follow the ``rom`` conventions: snapshot matrices ``(S, N)``
with one snapshot per row, POD modes as rows ``(r, N)``, coefficients
``(S, r)``.  The network input ``x`` is ``(S,)`` or ``(S, P)`` (a 1-D
``x`` means ``P = 1``); targets ``y`` are ``(S, D)`` and predictions
are ``(S, D)`` float64.

PyTorch is an optional dependency: it is imported lazily inside
``_import_torch``, never at module import time, so this module can be
imported without torch installed.  Constructing :class:`PodNn` or
:class:`PodNnRom` without torch raises ``RuntimeError`` with an
installation hint.  Training runs on CPU in float64 only; every
``fit`` rebuilds the network from the configured seed inside
``torch.random.fork_rng(devices=[])`` so the seeded initialization is
reproducible and never touches a CUDA RNG state (``devices=[]`` is
required: without it, CUDA-enabled builds save and restore that state,
which on machines whose CUDA kernels do not match the GPU prints a
compatibility warning).  torch may still query the GPU once per
process -- its optimizers run an accelerator health check on their
first step -- which prints the same warning; the numerics stay on the
CPU.

The input is standardized per column; the output uses ONE global scale
``y_scale = sqrt(mean(y**2))`` (1.0 for an all-zero target) -- no
per-column or per-mode output normalization, so the loss stays
proportional to the physical field error.  Training is full-batch and
two-phase: Adam followed by L-BFGS with strong-Wolfe line search; a
phase whose cap is 0 is skipped, but the two caps must not both be 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _import_torch():
    """Import torch lazily or fail with an installation hint."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for rom.nn but is not installed; "
            "install it with: pip install torch") from exc
    return torch


@dataclass(frozen=True)
class PodNnConfig:
    """Hyperparameters of :class:`PodNn` (validated in ``__post_init__``).

    Attributes:
        hidden: widths of the tanh hidden layers, one entry per layer;
            the network is ``Linear(P, h1) -> tanh -> ... -> Linear(
            h_last, D)``.
        adam_epochs: full-batch Adam steps (0 skips the Adam phase).
        adam_lr: Adam learning rate (positive and finite).
        lbfgs_iterations: L-BFGS ``max_iter`` (0 skips the L-BFGS
            phase); the two caps must not both be 0.
        seed: torch seed for the weight initialization of every ``fit``.
    """

    hidden: tuple = (64, 64)
    adam_epochs: int = 1000
    adam_lr: float = 1e-2
    lbfgs_iterations: int = 3000
    seed: int = 0

    def __post_init__(self):
        if not isinstance(self.hidden, tuple) or len(self.hidden) == 0:
            raise ValueError(
                "hidden must be a non-empty tuple of positive integers, "
                f"got {self.hidden!r}")
        for width in self.hidden:
            if (isinstance(width, bool) or not isinstance(width, int)
                    or width <= 0):
                raise ValueError(
                    "hidden widths must be positive integers, got "
                    f"{self.hidden!r}")
        for name in ("adam_epochs", "lbfgs_iterations"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value < 0):
                raise ValueError(
                    f"{name} must be a non-negative integer, got {value!r}")
        if self.adam_epochs == 0 and self.lbfgs_iterations == 0:
            raise ValueError(
                "adam_epochs and lbfgs_iterations must not both be zero: "
                "at least one training phase is required")
        if not math.isfinite(self.adam_lr) or self.adam_lr <= 0.0:
            raise ValueError(
                f"adam_lr must be finite and positive, got {self.adam_lr!r}")


class PodNn:
    """MLP regression ``x -> y``: numpy in, numpy out, torch inside.

    The network is a float64 CPU MLP with ``tanh`` hidden layers, one
    per ``PodNnConfig.hidden`` entry, trained full-batch in two phases
    (Adam, then L-BFGS with strong-Wolfe line search).  Every ``fit``
    call rebuilds the network from the configured seed and trains from
    scratch, so same-seed fits are reproducible bit for bit.
    """

    def __init__(self, config: PodNnConfig | None = None):
        # Missing torch fails here, at construction, with the install
        # hint -- never later, mid-training.
        self._torch = _import_torch()
        self._config = PodNnConfig() if config is None else config
        self._net = None
        self._p = None  # fitted input width (number of parameter columns)
        self._d = None  # fitted output width
        self._x_mean = None
        self._x_std = None
        self._y_scale = None
        self._lo = None
        self._hi = None
        self._history = None

    @staticmethod
    def _coerce_x(x, allow_scalar: bool) -> np.ndarray:
        """Convert ``x`` to a 2-D ``(S, P)`` float64 matrix."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 0:
            if not allow_scalar:
                raise ValueError(
                    "x must be (S,) or (S, P); scalars are only accepted "
                    "by predict")
            return arr.reshape(1, 1)
        if arr.ndim == 1:
            return arr[:, None]
        if arr.ndim == 2:
            return arr
        raise ValueError(
            f"x must be 1-D (S,) or 2-D (S, P), got shape {arr.shape}")

    def _build_network(self, p: int, d: int):
        """Build the tanh MLP from the seed, CPU float64, no CUDA.

        The construction (which initializes the weights from the global
        torch RNG) runs inside ``fork_rng(devices=[])`` so the seeded
        initialization is reproducible without saving, restoring or
        initializing any CUDA RNG state.
        """
        torch = self._torch
        layers = []
        width_in = p
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._config.seed)
            for width in self._config.hidden:
                layers.append(torch.nn.Linear(width_in, width))
                layers.append(torch.nn.Tanh())
                width_in = width
            layers.append(torch.nn.Linear(width_in, d))
            net = torch.nn.Sequential(*layers).double()
        return net

    def _loss_value(self, net, x_t, y_t) -> float:
        """MSE of the current network in scaled space (no grad)."""
        torch = self._torch
        with torch.no_grad():
            return float(torch.nn.functional.mse_loss(net(x_t), y_t))

    def fit(self, x, y) -> "PodNn":
        """Rebuild the network from the seed and train it from scratch.

        Args:
            x: (S,) or (S, P) parameters; a 1-D input means ``P = 1``.
                All values must be finite and each column needs a
                nonzero standard deviation.
            y: (S, D) targets (a 1-D input is treated as ``D = 1``).

        Returns:
            self.

        Raises:
            ValueError: on ``S < 2``, ``D < 1``, mismatched row counts,
                non-finite values or a constant ``x`` column.
        """
        torch = self._torch
        x_mat = self._coerce_x(x, allow_scalar=False)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 1:
            y_mat = y_arr[:, None]
        elif y_arr.ndim == 2:
            y_mat = y_arr
        else:
            raise ValueError(
                f"y must be 1-D (S,) or 2-D (S, D), got shape {y_arr.shape}")
        if x_mat.shape[0] != y_mat.shape[0]:
            raise ValueError(
                "x and y must hold the same number of rows, got "
                f"{x_mat.shape[0]} and {y_mat.shape[0]}")
        s = x_mat.shape[0]
        if s < 2:
            raise ValueError(f"need at least 2 training samples, got {s}")
        d = y_mat.shape[1]
        if d < 1:
            raise ValueError(f"y must have at least one column, got {d}")
        if not (np.all(np.isfinite(x_mat)) and np.all(np.isfinite(y_mat))):
            raise ValueError("x and y must be finite (no NaN or Inf)")
        x_std = x_mat.std(axis=0)
        if np.any(x_std == 0.0):
            constant = np.flatnonzero(x_std == 0.0)
            raise ValueError(
                f"x column(s) {constant.tolist()} are constant; each "
                "parameter column needs a nonzero standard deviation")

        p = x_mat.shape[1]
        x_mean = x_mat.mean(axis=0)
        x_norm = (x_mat - x_mean) / x_std
        y_scale = float(np.sqrt(np.mean(y_mat * y_mat)))
        if y_scale == 0.0:
            y_scale = 1.0
        y_norm = y_mat / y_scale

        net = self._build_network(p, d)
        x_t = torch.tensor(x_norm)
        y_t = torch.tensor(y_norm)

        if self._config.adam_epochs > 0:
            adam = torch.optim.Adam(net.parameters(),
                                    lr=self._config.adam_lr)
            for _ in range(self._config.adam_epochs):
                adam.zero_grad()
                loss = torch.nn.functional.mse_loss(net(x_t), y_t)
                loss.backward()
                adam.step()
        # Loss "after the segment": for adam_epochs == 0 this is the
        # initial loss of the freshly initialized network.
        adam_loss = self._loss_value(net, x_t, y_t)

        evaluations = 0
        if self._config.lbfgs_iterations > 0:
            lbfgs = torch.optim.LBFGS(
                net.parameters(), lr=1.0,
                max_iter=self._config.lbfgs_iterations,
                tolerance_grad=1e-12, tolerance_change=1e-14,
                history_size=100, line_search_fn="strong_wolfe")

            def closure():
                nonlocal evaluations
                evaluations += 1
                lbfgs.zero_grad()
                loss = torch.nn.functional.mse_loss(net(x_t), y_t)
                loss.backward()
                return loss

            lbfgs.step(closure)
            lbfgs_loss = self._loss_value(net, x_t, y_t)
        else:
            lbfgs_loss = adam_loss

        with torch.no_grad():
            fitted = net(x_t).numpy() * y_scale
        fit_rmse = float(np.sqrt(np.mean(
            np.sum((y_mat - fitted) ** 2, axis=1))))

        self._net = net
        self._p = p
        self._d = d
        self._x_mean = x_mean
        self._x_std = x_std
        self._y_scale = y_scale
        self._lo = x_mat.min(axis=0)
        self._hi = x_mat.max(axis=0)
        self._history = {
            "adam_epochs": self._config.adam_epochs,
            "adam_loss": adam_loss,
            "lbfgs_evaluations": evaluations,
            "lbfgs_loss": lbfgs_loss,
            "fit_rmse": fit_rmse,
        }
        return self

    def predict(self, x, extrapolate: bool = False) -> np.ndarray:
        """Predict targets for parameters ``x``.

        Args:
            x: scalar, (S,) or (S, P) parameters; ``P`` must match the
                fitted input width (scalar and 1-D inputs mean
                ``P = 1``).
            extrapolate: when False (default), any value outside the
                fitted per-column range ``[lo, hi]`` -- a closed
                interval with tolerance ``1e-12 * max(1, |bound|)`` --
                raises ``ValueError``; the POD-NN does not extrapolate
                by default.

        Returns:
            (S, D) float64 predictions (``S = 1`` for a scalar input).

        Raises:
            RuntimeError: when called before :meth:`fit`.
            ValueError: on an unmatched input width or an
                out-of-range parameter with ``extrapolate=False``.
        """
        if self._net is None:
            raise RuntimeError("PodNn must be fitted before predict")
        x_mat = self._coerce_x(x, allow_scalar=True)
        if x_mat.shape[1] != self._p:
            raise ValueError(
                f"x must have {self._p} parameter column(s) to match the "
                f"fitted network, got shape {x_mat.shape}")
        if not extrapolate:
            tol = 1e-12 * np.maximum(
                1.0, np.maximum(np.abs(self._lo), np.abs(self._hi)))
            below = x_mat < self._lo - tol
            above = x_mat > self._hi + tol
            if np.any(below) or np.any(above):
                raise ValueError(
                    f"x is outside the fitted parameter range "
                    f"[{self._lo}, {self._hi}] (column-wise, closed "
                    "interval); pass extrapolate=True to predict "
                    "outside it")
        torch = self._torch
        x_norm = (x_mat - self._x_mean) / self._x_std
        with torch.no_grad():
            out = self._net(torch.tensor(x_norm)).numpy()
        return out * self._y_scale

    @property
    def parameter_range(self):
        """Fitted per-column parameter range ``(lo (P,), hi (P,))``."""
        if self._net is None:
            raise RuntimeError("parameter_range is only available after fit")
        return (self._lo.copy(), self._hi.copy())

    @property
    def history(self):
        """Training history dict of the last ``fit``.

        Keys: ``adam_epochs`` (steps run), ``adam_loss`` and
        ``lbfgs_loss`` (scaled-space MSE after each phase; the initial
        loss when a phase is skipped), ``lbfgs_evaluations`` (closure
        calls handed to ``optimizer.step``), ``fit_rmse`` (RMSE of the
        original, unscaled targets ``sqrt(mean_i ||y_i - yhat_i||^2)``).
        """
        if self._history is None:
            raise RuntimeError("history is only available after fit")
        return dict(self._history)


class PodNnRom:
    """Non-intrusive POD-NN ROM: parameters -> (a_u, a_v) -> (u, v).

    Wraps two POD-like bases (anything exposing ``modes``, ``mean``,
    ``project`` and ``reconstruct``; a :class:`rom.pod.PodResult`
    qualifies) and one :class:`PodNn`.  ``fit`` projects the snapshot
    matrices onto the bases, stacks the coefficient matrix
    ``Y = [a_u | a_v]`` and trains the network on it; ``reconstruct``
    maps predictions back through the bases' ``reconstruct``.  No FOM
    equation is ever solved here.
    """

    def __init__(self, pod_u, pod_v, config: PodNnConfig | None = None):
        # Missing torch fails here, at construction (the wrapped PodNn
        # performs the same check; keep it explicit on this level too).
        _import_torch()
        self._net = PodNn(config)
        self._pod_u = pod_u
        self._pod_v = pod_v

    def fit(self, x, train_u, train_v) -> "PodNnRom":
        """Project snapshots onto both bases and fit the coefficient map.

        Args:
            x: (S,) or (S, P) parameters, one row per snapshot.
            train_u: (S, N_u) snapshot matrix; the column count must
                equal ``pod_u.modes.shape[1]``.
            train_v: (S, N_v) snapshot matrix, with the same row count
                as ``train_u`` and ``pod_v.modes.shape[1]`` columns.

        Returns:
            self.

        Raises:
            ValueError: on shape mismatches between the snapshot
                matrices and the bases, or differing row counts.
        """
        train_u = np.asarray(train_u, dtype=np.float64)
        train_v = np.asarray(train_v, dtype=np.float64)
        n_u = self._pod_u.modes.shape[1]
        n_v = self._pod_v.modes.shape[1]
        if train_u.ndim != 2 or train_u.shape[1] != n_u:
            raise ValueError(
                f"train_u must be (S, {n_u}) with one snapshot per row, "
                f"got shape {train_u.shape}")
        if train_v.ndim != 2 or train_v.shape[1] != n_v:
            raise ValueError(
                f"train_v must be (S, {n_v}) with one snapshot per row, "
                f"got shape {train_v.shape}")
        if train_u.shape[0] != train_v.shape[0]:
            raise ValueError(
                "train_u and train_v must hold the same number of "
                f"snapshots, got {train_u.shape[0]} and "
                f"{train_v.shape[0]}")
        y = np.hstack((self._pod_u.project(train_u),
                       self._pod_v.project(train_v)))
        self._net.fit(x, y)
        return self

    def coefficients(self, x):
        """Predict the POD coefficients ``(a_u (S, r_u), a_v (S, r_v))``."""
        y = self._net.predict(x)
        r_u = self._pod_u.modes.shape[0]
        return y[:, :r_u], y[:, r_u:]

    def reconstruct(self, x):
        """Predict and reconstruct the fields ``(u (S, N_u), v (S, N_v))``."""
        a_u, a_v = self.coefficients(x)
        return self._pod_u.reconstruct(a_u), self._pod_v.reconstruct(a_v)

    @property
    def net(self) -> PodNn:
        """The underlying :class:`PodNn` coefficient regressor."""
        return self._net
