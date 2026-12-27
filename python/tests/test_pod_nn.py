"""Tests for the optional ``neural`` POD-NN layer (Phase 7.1).

Two dependency-contract tests run everywhere (they never need torch):
importing ``rom`` must not pull torch or ``neural`` in, and the
constructors must fail with an installation hint when torch is
missing.  The three training tests exercise the MLP on a synthetic
smooth snapshot family and are skipped when torch is not installed
(the CI path).

Run:  python -m unittest discover -s python/tests -p "test_pod_nn.py" -v
(also picked up by the ctest entry `pyfvm_tests` when
FVM_BUILD_PYTHON=ON)
"""

import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

# Repository python/ directory on sys.path, for the rom and neural
# packages (the same bootstrap test_rom.py uses).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))

try:
    import torch  # noqa: F401,E402
    HAVE_TORCH = True
except ImportError:  # torch is optional; the contract tests run without it
    torch = None
    HAVE_TORCH = False

# Unconditional: neural imports without torch (only its constructors
# need it), so these lines must also work on the no-torch CI path.
from rom import pod_decompose  # noqa: E402
from neural import PodNn, PodNnConfig, PodNnRom  # noqa: E402


def _synthetic_snapshots(x, basis, phase):
    """Snapshot rows ``0.3 + sum_k 2^-k sin((k+1) x + k + phase) m_k``.

    Args:
        x: (S,) parameter values.
        basis: (K, N) matrix with orthonormal rows (the "POD modes").
        phase: phase shift separating the u family (0.0) from the
            v family (0.7).

    Returns:
        (S, N) snapshot matrix with one snapshot per row.
    """
    k = np.arange(basis.shape[0])
    coeff = 2.0 ** (-k) * np.sin((k + 1) * x[:, None] + k + phase)
    return 0.3 + coeff @ basis


def _make_family(s, n):
    """Synthetic smooth two-family snapshot set on ``s`` parameters.

    Draws an ``(s - 1, n)`` standard-normal matrix with
    ``numpy.random.default_rng(3)``, QR-factorizes its transpose and
    uses the resulting orthonormal rows as the shared basis, so
    ``pod_decompose(...).truncated(s - 1)`` reproduces the families
    exactly (centering removes the constant 0.3 and the row mean).
    """
    rng = np.random.default_rng(3)
    a = rng.standard_normal((s - 1, n))
    q, _ = np.linalg.qr(a.T)
    basis = q.T  # (s - 1, n), orthonormal rows
    x = np.linspace(0.0, 1.0, s)
    train_u = _synthetic_snapshots(x, basis, phase=0.0)
    train_v = _synthetic_snapshots(x, basis, phase=0.7)
    return x, basis, train_u, train_v


def _max_relative_velocity_error(u, v, u_ref, v_ref):
    """Max over snapshots of the combined two-component relative L2.

    Field-space metric (same convention as the drivers report through
    ``relative_velocity_error``): per snapshot,
    ``sqrt((||du||^2 + ||dv||^2) / (||u_ref||^2 + ||v_ref||^2))``.
    """
    num = (np.sum((u - u_ref) ** 2, axis=1)
           + np.sum((v - v_ref) ** 2, axis=1))
    den = np.sum(u_ref ** 2, axis=1) + np.sum(v_ref ** 2, axis=1)
    return float(np.max(np.sqrt(num / den)))


class TestNnDependencyContract(unittest.TestCase):
    """Dependency contracts that hold without torch installed."""

    def test_import_rom_leaves_torch_out(self):
        # CI form: a fresh interpreter imports rom with ONLY the
        # repository python/ directory on sys.path and asserts, by exit
        # code, that neither torch nor neural got pulled in.
        python_dir = os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        code = (
            "import sys\n"
            f"sys.path.insert(0, {python_dir!r})\n"
            "import rom\n"
            "assert 'torch' not in sys.modules, 'rom imported torch'\n"
            "assert 'neural' not in sys.modules, 'rom imported neural'\n"
        )
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True)
        self.assertEqual(
            proc.returncode, 0,
            msg="importing rom must not pull in torch or neural:\n"
                + proc.stderr)

    def test_missing_torch_raises_install_hint(self):
        class _StubPod:
            """POD-like placeholder; never touched before the check."""

        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(RuntimeError) as ctx:
                PodNn()
            self.assertIn("pip install torch", str(ctx.exception))
            with self.assertRaises(RuntimeError) as ctx:
                PodNnRom(_StubPod(), _StubPod())
            self.assertIn("pip install torch", str(ctx.exception))


@unittest.skipIf(not HAVE_TORCH, "PyTorch not installed")
class TestPodNn(unittest.TestCase):
    """Training and validation tests (torch, CPU float64 only)."""

    def test_smooth_family_fit_and_holdout(self):
        x_train, basis, train_u, train_v = _make_family(9, 200)
        pod_u = pod_decompose(train_u).truncated(8)
        pod_v = pod_decompose(train_v).truncated(8)
        for seed in (0, 1, 2):
            config = PodNnConfig(hidden=(32, 32), adam_epochs=300,
                                 lbfgs_iterations=300, seed=seed)
            rom = PodNnRom(pod_u, pod_v, config)
            rom.fit(x_train, train_u, train_v)
            u_fit, v_fit = rom.reconstruct(x_train)
            err_train = _max_relative_velocity_error(
                u_fit, v_fit, train_u, train_v)
            x_hold = np.linspace(0.0, 1.0, 37)
            u_ref = _synthetic_snapshots(x_hold, basis, phase=0.0)
            v_ref = _synthetic_snapshots(x_hold, basis, phase=0.7)
            u_nn, v_nn = rom.reconstruct(x_hold)
            err_hold = _max_relative_velocity_error(
                u_nn, v_nn, u_ref, v_ref)
            self.assertLessEqual(
                err_train, 1e-3,
                msg=f"seed {seed}: training-point error {err_train:.3e}")
            self.assertLessEqual(
                err_hold, 1e-2,
                msg=f"seed {seed}: holdout error {err_hold:.3e}")
            history = rom.net.history
            self.assertEqual(
                set(history),
                {"adam_epochs", "adam_loss", "lbfgs_evaluations",
                 "lbfgs_loss", "fit_rmse"})
            self.assertGreater(history["lbfgs_evaluations"], 0)

    def test_same_seed_is_reproducible(self):
        x_train, _basis, train_u, train_v = _make_family(6, 60)
        pod_u = pod_decompose(train_u).truncated(5)
        pod_v = pod_decompose(train_v).truncated(5)
        config = PodNnConfig(hidden=(16, 16), adam_epochs=150,
                             lbfgs_iterations=150, seed=0)
        rom_a = PodNnRom(pod_u, pod_v, config).fit(x_train, train_u, train_v)
        rom_b = PodNnRom(pod_u, pod_v, config).fit(x_train, train_u, train_v)
        x_probe = np.linspace(0.0, 1.0, 11)
        a_u_a, a_v_a = rom_a.coefficients(x_probe)
        a_u_b, a_v_b = rom_b.coefficients(x_probe)
        self.assertTrue(np.array_equal(a_u_a, a_u_b))
        self.assertTrue(np.array_equal(a_v_a, a_v_b))

    def test_input_validation(self):
        x, _basis, train_u, _train_v = _make_family(4, 20)
        pod_u = pod_decompose(train_u).truncated(3)
        y = pod_u.project(train_u)  # (4, 3) regression targets
        config = PodNnConfig(hidden=(8,), adam_epochs=30,
                             lbfgs_iterations=30)
        net = PodNn(config)
        with self.assertRaises(ValueError):
            net.fit(x[:1], y[:1])  # S < 2
        with self.assertRaises(ValueError):
            net.fit(x, y[:3])  # mismatched row counts
        y_nan = y.copy()
        y_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            net.fit(x, y_nan)  # NaN target
        x_inf = x.copy()
        x_inf[0] = np.inf
        with self.assertRaises(ValueError):
            net.fit(x_inf, y)  # Inf parameter
        with self.assertRaises(ValueError):
            net.fit(np.full(4, 0.5), y)  # constant parameter column
        # Invalid PodNnConfig values.
        with self.assertRaises(ValueError):
            PodNnConfig(hidden=())
        with self.assertRaises(ValueError):
            PodNnConfig(hidden=(0,))
        with self.assertRaises(ValueError):
            PodNnConfig(hidden=(8, -2))
        with self.assertRaises(ValueError):
            PodNnConfig(hidden=(8,), adam_epochs=0, lbfgs_iterations=0)
        with self.assertRaises(ValueError):
            PodNnConfig(adam_lr=0.0)
        with self.assertRaises(ValueError):
            PodNnConfig(adam_lr=-1e-3)
        with self.assertRaises(ValueError):
            PodNnConfig(adam_lr=float("inf"))
        with self.assertRaises(ValueError):
            PodNnConfig(adam_lr=float("nan"))
        # predict before fit.
        with self.assertRaises(RuntimeError):
            net.predict(0.5)
        # A successful fit; the endpoints are inside the closed range.
        net.fit(x, y)
        lo, hi = net.parameter_range
        self.assertEqual(lo.shape, (1,))
        self.assertEqual(hi.shape, (1,))
        np.testing.assert_allclose(lo, [0.0])
        np.testing.assert_allclose(hi, [1.0])
        self.assertEqual(net.predict(0.0).shape, (1, 3))  # scalar input
        self.assertEqual(net.predict(np.array([0.25, 0.75])).shape, (2, 3))
        self.assertEqual(net.predict(np.zeros((3, 1))).shape, (3, 3))
        with self.assertRaises(ValueError):
            net.predict(1.5)  # outside the fitted range
        out = net.predict(1.5, extrapolate=True)
        self.assertEqual(out.shape, (1, 3))
        self.assertTrue(np.all(np.isfinite(out)))
        # parameter_range before fit, and a 1-D y target.
        with self.assertRaises(RuntimeError):
            PodNn(config).parameter_range
        net_1d = PodNn(config)
        net_1d.fit(x, y[:, 0])  # 1-D y is treated as (S, 1)
        self.assertEqual(net_1d.predict(np.array([0.25, 0.75])).shape,
                         (2, 1))

    def test_skipped_phase_history(self):
        # Plan section 11: a skipped phase reports the loss "after the
        # segment" -- the initial loss for adam_epochs == 0, the Adam
        # loss for lbfgs_iterations == 0.  Pinned through the
        # determinism of the same-seed initialization, not internals.
        x = np.linspace(0.0, 1.0, 6)
        y = np.column_stack((np.sin(2.0 * x), 0.5 * x))
        config_a = PodNnConfig(hidden=(8,), adam_epochs=0,
                               lbfgs_iterations=1, seed=0)
        config_b = PodNnConfig(hidden=(8,), adam_epochs=0,
                               lbfgs_iterations=50, seed=0)
        history_a = PodNn(config_a).fit(x, y).history
        history_b = PodNn(config_b).fit(x, y).history
        self.assertEqual(history_a["adam_epochs"], 0)
        # Same seed -> same initialization -> bitwise-identical initial
        # loss, computed before either L-BFGS phase runs.
        self.assertEqual(history_a["adam_loss"], history_b["adam_loss"])
        self.assertGreater(history_a["lbfgs_evaluations"], 0)
        self.assertGreater(history_b["lbfgs_evaluations"], 0)
        self.assertGreater(history_a["adam_loss"], history_a["lbfgs_loss"])
        self.assertGreater(history_b["adam_loss"], history_b["lbfgs_loss"])
        config_c = PodNnConfig(hidden=(8,), adam_epochs=50,
                               lbfgs_iterations=0, seed=0)
        history_c = PodNn(config_c).fit(x, y).history
        self.assertEqual(history_c["lbfgs_evaluations"], 0)
        self.assertEqual(history_c["lbfgs_loss"], history_c["adam_loss"])

    def test_two_parameter_columns(self):
        # P = 2 input path: the 2-D branch of the input coercion, the
        # per-column standardization and the per-column range guard.
        x1, x2 = np.meshgrid(np.linspace(-1.0, 1.0, 5),
                             np.linspace(-1.0, 1.0, 5))
        X = np.column_stack((x1.ravel(), x2.ravel()))
        y = np.column_stack((np.sin(x1 + x2).ravel(),
                             np.cos(x1 - x2).ravel()))
        config = PodNnConfig(hidden=(16, 16), adam_epochs=500,
                             lbfgs_iterations=500, seed=0)
        net = PodNn(config).fit(X, y)
        fitted = net.predict(X)
        self.assertEqual(fitted.shape, (25, 2))
        self.assertLessEqual(float(np.max(np.abs(fitted - y))), 1e-3)
        lo, hi = net.parameter_range
        self.assertEqual(lo.shape, (2,))
        self.assertEqual(hi.shape, (2,))
        np.testing.assert_allclose(lo, X.min(axis=0))
        np.testing.assert_allclose(hi, X.max(axis=0))
        with self.assertRaises(ValueError):
            net.predict(np.zeros((3, 3)))  # wrong column count
        with self.assertRaises(ValueError):
            net.predict([[0.0, 1.5]])  # second column out of range
        out = net.predict([[0.0, 1.5]], extrapolate=True)
        self.assertEqual(out.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(out)))
