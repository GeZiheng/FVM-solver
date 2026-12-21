"""Non-intrusive POD-NN ROM on the lid-driven cavity (Phase 7.1).

The cavity (cavity.py) is a steady case: at the Reynolds numbers it
validates (up to 3200) the 2D flow is a fixed point.  This driver is
the non-intrusive counterpart of cavity_galerkin.py: instead of
fitting reduced operators it trains a multilayer perceptron
(rom.nn, PyTorch, CPU float64) on the POD coefficients of the sweep
family and predicts the held-out --re-target by plain network
evaluation.  No reduced equation is ever solved and the target FOM
state never enters training.  The POD basis construction is
line-for-line the Galerkin driver's (same family, same rank rule,
same deterministic SVD), so the two ROMs share bases and the FOM
cache.

Offline, one steady SIMPLE solution per sweep Reynolds number feeds
the basis and the network; online, the trained map log2(Re) -> (a_u,
a_v) is evaluated at the target and reconstructed through the bases.
Because the POD modes are orthonormal, the coefficient error IS the
field error, so every reported number goes through the reconstruction
and the shared relative_velocity_error metric.

Diagnostics, no physical assertions outside --test: the relative L2
velocity error of every training point and of the target (per seed),
the representability floor (the target FOM state projected on the
basis), the error of plain log-Re interpolation between the
neighbouring sweep FOM states, per-seed training / inference cost,
Ghia centreline metrics at the target (median seed), the
pre-registered acceptance gates and the leave-one-out table (--loo,
diagnostic only).

Outputs under output/cavity_pod_nn/ (nothing is written with --test):
the median seed's velocity field as .vti, a per-seed CSV, a Re-scan
summary CSV, the LOO table CSV (with --loo) and a Ghia centreline
table CSV (when the target has a Ghia key).

Run:  python python/examples/cavity_pod_nn.py
      [--n N] [--re-sweep RE1,RE2,...] [--re-target RE_T] [--rank R]
      [--seeds K] [--hidden W1,W2,...] [--adam-epochs E]
      [--lbfgs-iterations I] [--loo] [--timing] [--test]
"""

import argparse
import math
import time

import numpy as np

from _common import (fvm, output_path, report_test, write_csv,
                     write_results)
from cavity import GHIA_U, GHIA_V, GHIA_X, GHIA_Y, profile_errors
from cavity_galerkin import (GHIA_LIMITS, centrelines, ghia_key,
                             make_boundary_fields, make_mesh,
                             relative_velocity_error, solve_steady,
                             sweep_bracket)
from rom import pod_decompose
from rom.nn import PodNnConfig, PodNnRom

CASE_DIR = "cavity_pod_nn"

# D1: 17 Reynolds numbers, log-uniform on [100, 3200] (delta log2 =
# 5/16); both endpoints are calibrated Ghia anchors, the default
# target 1000 falls between 872 and 1083.
DENSE_SWEEP = ("100,124,154,192,238,295,367,456,566,703,872,1083,"
               "1345,1671,2075,2577,3200")
DEFAULT_TARGET = 1000.0

FIT_TOL = 1e-4      # gate 1: max training-point relative L2 per seed
REPRO_TOL = 1e-10   # gate 5: max|delta a| relative to max|a|

TEST_SWEEP = "50,63,80,100,126,159,200"
TEST_TARGET = 141.0


def build_basis(train_u, train_v, rank):
    """POD bases for u and v over the sweep family.

    The Galerkin driver's construction line for line (D3): one
    mean-centred ``pod_decompose`` per component, rank = family size
    - 1 (or the ``--rank`` override), clamped to [1, available].  The
    leave-one-out folds go through the same function.

    Returns:
        (pod_u_full, pod_v_full, pod_u, pod_v, rank) -- the full and
        rank-truncated PodResult per component and the rank used.
    """
    pod_u_full = pod_decompose(train_u)
    pod_v_full = pod_decompose(train_v)
    available = pod_u_full.modes.shape[0]
    rank = available - 1 if rank is None else rank
    rank = max(1, min(rank, available))
    pod_u = pod_u_full.truncated(rank)
    pod_v = pod_v_full.truncated(rank)
    return pod_u_full, pod_v_full, pod_u, pod_v, rank


def make_config(args, seed):
    """PodNnConfig for one seed from the CLI hyperparameters."""
    return PodNnConfig(hidden=args.hidden, adam_epochs=args.adam_epochs,
                       lbfgs_iterations=args.lbfgs_iterations, seed=seed)


def run_pod_nn(args, res):
    """POD-NN flow: FOM family -> POD basis -> per-seed MLP fits ->
    target prediction; diagnostics, gates and outputs as in the module
    docstring (no physical assertions outside --test)."""
    mesh = make_mesh(args.n)
    bc_u, bc_v, bc_p = make_boundary_fields(mesh)
    x = (np.arange(args.n) + 0.5) * mesh.dx()
    y = (np.arange(args.n) + 0.5) * mesh.dy()
    use_cache = not args.test
    target = args.re_target

    # -- FOM family: every sweep Re plus the held-out reference ---------
    family = {}          # re -> (u, v, p)
    fom_iterations = {}  # re -> SIMPLE iterations
    for re in res + [target]:
        u, v, p, iterations = solve_steady(re, args.n, mesh, bc_u, bc_v,
                                           bc_p, use_cache)
        family[re] = (u, v, p)
        fom_iterations[re] = iterations

    # -- basis over the sweep family (the target stays out) --------------
    train_u = np.stack([family[re][0] for re in res])
    train_v = np.stack([family[re][1] for re in res])
    pod_u_full, _, pod_u, pod_v, rank = build_basis(train_u, train_v,
                                                    args.rank)
    print(f"steady-family POD over {len(res)} sweep states: rank r = {rank}")
    print(f"{'mode':>5} {'energy':>12} {'cumulative':>12} {'err(r)':>12}"
          "   (u basis)")
    for r in range(1, rank + 1):
        print(f"{r:5d} {pod_u_full.energy[r - 1]:12.3e} "
              f"{pod_u_full.cumulative_energy[r - 1]:12.8f} "
              f"{pod_u_full.reconstruction_error(r):12.3e}")

    # -- per-seed fits on the POD coefficients ---------------------------
    x_train = np.log2(np.array(res, dtype=np.float64))
    x_target = np.log2(target)
    u_t, v_t = family[target][0], family[target][1]
    seeds_data = []
    for seed in range(args.seeds):
        model = PodNnRom(pod_u, pod_v, make_config(args, seed))
        tic = time.perf_counter()
        model.fit(x_train, train_u, train_v)
        train_seconds = time.perf_counter() - tic
        u_fit, v_fit = model.reconstruct(x_train)
        err_train = np.array(
            [relative_velocity_error(u_fit[k], v_fit[k],
                                     family[re][0], family[re][1])
             for k, re in enumerate(res)])
        u_nn, v_nn = model.reconstruct(x_target)
        err_target = relative_velocity_error(u_nn[0], v_nn[0], u_t, v_t)
        a_u_t, a_v_t = model.coefficients(x_target)
        a_target = np.concatenate((a_u_t[0], a_v_t[0]))
        best_call = math.inf
        for _ in range(200):
            tic = time.perf_counter()
            model.coefficients(x_target)
            best_call = min(best_call, time.perf_counter() - tic)
        infer_ms = best_call * 1000.0
        if args.timing:
            print(f"seed {seed}: trained in {train_seconds:.1f} s, "
                  f"inference {infer_ms:.3f} ms (min of 200), "
                  f"train max {err_train.max():.3e}, "
                  f"target {err_target:.3e}")
        seeds_data.append({
            "seed": seed,
            "model": model,
            "err_train": err_train,
            "err_train_max": float(err_train.max()),
            "err_target": err_target,
            "a_target": a_target,
            "u_nn": u_nn[0],
            "v_nn": v_nn[0],
            "u_fit": u_fit,
            "v_fit": v_fit,
            "history": model.net.history,
            "train_seconds": train_seconds,
            "infer_ms": infer_ms,
        })
    err_targets = np.array([r["err_target"] for r in seeds_data])

    # -- floor and interpolation baseline at the target ------------------
    lo, hi, weight = sweep_bracket(res, target)
    a_floor_u = pod_u.project(u_t[None, :])[0]
    a_floor_v = pod_v.project(v_t[None, :])[0]
    err_proj = relative_velocity_error(
        pod_u.mean + a_floor_u @ pod_u.modes,
        pod_v.mean + a_floor_v @ pod_v.modes, u_t, v_t)
    u_i = (1.0 - weight) * train_u[lo] + weight * train_u[hi]
    v_i = (1.0 - weight) * train_v[lo] + weight * train_v[hi]
    err_interp = relative_velocity_error(u_i, v_i, u_t, v_t)
    print(f"target Re = {target:g}, relative L2 velocity error: "
          f"representability floor {err_proj:.3e}, log-Re interpolation "
          f"of the neighbouring FOM states {err_interp:.3e}, POD-NN over "
          f"{args.seeds} seeds min {err_targets.min():.3e}, median "
          f"{np.median(err_targets):.3e}, max {err_targets.max():.3e}")

    # -- median seed: target errors ascending, stable, rank (K+1)//2 -----
    order = sorted(range(args.seeds), key=lambda k: err_targets[k])
    median = seeds_data[order[(args.seeds + 1) // 2 - 1]]
    centre_fom = centrelines(args.n, u_t, v_t)
    centre_nn = centrelines(args.n, median["u_nn"], median["v_nn"])

    # -- Ghia centreline metrics at the target (median seed) -------------
    key = ghia_key(target)
    ghia_ok = None
    if key is not None:
        limit, limit_l2 = GHIA_LIMITS[key]
        print(f"Ghia centrelines at the target Re = {target:g} "
              f"(limits L-inf {limit:.1e}, L2 {limit_l2:.1e}):")
        for tag, centre in (("fom", centre_fom), ("nn", centre_nn)):
            print(f"{tag}:")
            metrics = profile_errors(key, x, centre[0], y, centre[1])
            worst = max(metrics["u_linf"], metrics["v_linf"])
            worst_l2 = max(metrics["u_l2"], metrics["v_l2"])
            within = worst <= limit and worst_l2 <= limit_l2
            print(f"   worst L-inf {worst:.4e}, worst L2 {worst_l2:.4e}, "
                  f"{'within' if within else 'OUTSIDE'} the limits")
            if tag == "nn":
                ghia_ok = bool(within)

    # -- gate 5: retrain seed 0, compare the target coefficients ---------
    a_seed0 = seeds_data[0]["a_target"]
    model_check = PodNnRom(pod_u, pod_v, make_config(args, 0))
    model_check.fit(x_train, train_u, train_v)
    a_u_c, a_v_c = model_check.coefficients(x_target)
    a_check = np.concatenate((a_u_c[0], a_v_c[0]))
    repro_scale = max(float(np.max(np.abs(a_seed0))), 1.0)
    repro_dev = float(np.max(np.abs(a_check - a_seed0)))
    repro_ok = bool(repro_dev <= REPRO_TOL * repro_scale)
    print(f"seed-0 retrain: max|delta a| = {repro_dev:.3e} "
          f"(tolerance {REPRO_TOL * repro_scale:.3e})")

    # -- acceptance gates (pre-registered; misses are reported) ----------
    gates = [
        ("fit: max training-point error <= 1e-4",
         all(r["err_train_max"] <= FIT_TOL for r in seeds_data)),
        ("target <= log-Re interpolation baseline",
         bool((err_targets <= err_interp).all())),
        ("target <= 2 x floor (gate-4 criterion)",
         bool((err_targets <= 2.0 * err_proj).all())),
        ("target centreline within Ghia limits (median seed)", ghia_ok),
        ("same-seed retrain reproduces the target", repro_ok),
    ]
    print("acceptance gates (pre-registered; every seed unless noted):")
    for name, ok in gates:
        verdict = "n.a." if ok is None else ("PASS" if ok else "MISS")
        print(f"  {name:<40} {verdict}")
    print(f"target error over {args.seeds} seeds: min "
          f"{err_targets.min():.3e}, median {np.median(err_targets):.3e}, "
          f"max {err_targets.max():.3e}")

    # -- leave-one-out over the internal sweep members (diagnostic) ------
    loo_rows = []
    if args.loo:
        print(f"leave-one-out over the {len(res) - 2} internal sweep "
              f"members ({args.seeds} seeds per fold):")
        print(f"{'Re':>8} {'nn min':>10} {'nn med':>10} {'nn max':>10} "
              f"{'interp':>10} {'floor':>10}")

        def fold_median(name):
            return np.median([row[name] for row in loo_rows])

        for k in range(1, len(res) - 1):
            re_k = res[k]
            fold = res[:k] + res[k + 1:]
            fold_u = np.concatenate((train_u[:k], train_u[k + 1:]))
            fold_v = np.concatenate((train_v[:k], train_v[k + 1:]))
            _, _, pod_u_f, pod_v_f, _ = build_basis(fold_u, fold_v,
                                                    args.rank)
            x_fold = np.log2(np.array(fold, dtype=np.float64))
            x_k = np.log2(re_k)
            errs = []
            for seed in range(args.seeds):
                model = PodNnRom(pod_u_f, pod_v_f, make_config(args, seed))
                model.fit(x_fold, fold_u, fold_v)
                u_k, v_k = model.reconstruct(x_k)
                errs.append(relative_velocity_error(
                    u_k[0], v_k[0], family[re_k][0], family[re_k][1]))
            errs = np.array(errs)
            u_ref, v_ref = family[re_k][0], family[re_k][1]
            a_fu = pod_u_f.project(u_ref[None, :])[0]
            a_fv = pod_v_f.project(v_ref[None, :])[0]
            err_proj_f = relative_velocity_error(
                pod_u_f.mean + a_fu @ pod_u_f.modes,
                pod_v_f.mean + a_fv @ pod_v_f.modes, u_ref, v_ref)
            lo_f, hi_f, w_f = sweep_bracket(fold, re_k)
            u_i_f = (1.0 - w_f) * fold_u[lo_f] + w_f * fold_u[hi_f]
            v_i_f = (1.0 - w_f) * fold_v[lo_f] + w_f * fold_v[hi_f]
            err_interp_f = relative_velocity_error(u_i_f, v_i_f,
                                                   u_ref, v_ref)
            print(f"{re_k:8g} {errs.min():10.3e} "
                  f"{np.median(errs):10.3e} {errs.max():10.3e} "
                  f"{err_interp_f:10.3e} {err_proj_f:10.3e}")
            loo_rows.append({
                "re": re_k,
                "err_nn_min": float(errs.min()),
                "err_nn_median": float(np.median(errs)),
                "err_nn_max": float(errs.max()),
                "err_interp": err_interp_f,
                "err_proj": err_proj_f,
            })
        print(f"fold medians: nn min {fold_median('err_nn_min'):.3e}, "
              f"nn median {fold_median('err_nn_median'):.3e}, "
              f"nn max {fold_median('err_nn_max'):.3e}, "
              f"interpolation {fold_median('err_interp'):.3e}, "
              f"floor {fold_median('err_proj'):.3e}")
        wins = sum(1 for row in loo_rows
                   if row["err_nn_median"] <= row["err_interp"])
        print(f"POD-NN median <= interpolation in {wins} of "
              f"{len(loo_rows)} folds (diagnostic only)")

    # -- outputs ---------------------------------------------------------
    stem = (f"pod_nn_steady_sweep{'-'.join(f'{re:g}' for re in res)}"
            f"_target{target:g}_n{args.n}")
    if not args.test:
        velocity = fvm.VectorField(mesh, "steady_velocity")
        velocity.u.to_numpy()[:] = median["u_nn"]
        velocity.v.to_numpy()[:] = median["v_nn"]
        write_results(mesh, velocity, None, CASE_DIR,
                      f"nn_steady_target{target:g}_n{args.n}.vti",
                      scalars={}, vectors={"velocity": velocity})
        write_csv(CASE_DIR, f"{stem}.seeds.csv", {
            "seed": np.array([r["seed"] for r in seeds_data],
                             dtype=np.float64),
            "err_target": err_targets,
            "err_train_max": np.array([r["err_train_max"]
                                       for r in seeds_data]),
            "fit_rmse": np.array([r["history"]["fit_rmse"]
                                  for r in seeds_data]),
            "adam_loss": np.array([r["history"]["adam_loss"]
                                   for r in seeds_data]),
            "lbfgs_loss": np.array([r["history"]["lbfgs_loss"]
                                    for r in seeds_data]),
            "lbfgs_evaluations": np.array(
                [r["history"]["lbfgs_evaluations"] for r in seeds_data],
                dtype=np.float64),
            "train_seconds": np.array([r["train_seconds"]
                                       for r in seeds_data]),
            "infer_ms": np.array([r["infer_ms"] for r in seeds_data]),
        })
        every = res + [target]
        err_train_med = dict(zip(res, median["err_train"]))
        write_csv(CASE_DIR, f"{stem}.rescan.csv", {
            "re": np.array(every),
            "fom_iterations": np.array(
                [fom_iterations[re] for re in every], dtype=np.float64),
            "err_train": np.array(
                [err_train_med[re] if re in err_train_med else np.nan
                 for re in every]),
            "err_target_min": np.array([np.nan] * len(res)
                                       + [float(err_targets.min())]),
            "err_target_median": np.array(
                [np.nan] * len(res) + [float(np.median(err_targets))]),
            "err_target_max": np.array([np.nan] * len(res)
                                       + [float(err_targets.max())]),
            "err_proj": np.array([np.nan] * len(res) + [err_proj]),
            "err_interp": np.array([np.nan] * len(res) + [err_interp]),
        })
        if loo_rows:
            write_csv(CASE_DIR, f"{stem}.loo.csv", {
                "re": np.array([row["re"] for row in loo_rows]),
                "err_nn_min": np.array(
                    [row["err_nn_min"] for row in loo_rows]),
                "err_nn_median": np.array(
                    [row["err_nn_median"] for row in loo_rows]),
                "err_nn_max": np.array(
                    [row["err_nn_max"] for row in loo_rows]),
                "err_interp": np.array(
                    [row["err_interp"] for row in loo_rows]),
                "err_proj": np.array(
                    [row["err_proj"] for row in loo_rows]),
            })
        if key is not None:
            y_full = np.concatenate(([0.0], y, [1.0]))
            x_full = np.concatenate(([0.0], x, [1.0]))
            columns = {"y": np.array(GHIA_Y)}
            for tag, centre in (("fom", centre_fom), ("nn", centre_nn)):
                columns[f"u_{tag}"] = np.interp(
                    GHIA_Y, y_full,
                    np.concatenate(([0.0], centre[0], [1.0])))
            columns["u_ghia"] = np.array(GHIA_U[key])
            columns["x"] = np.array(GHIA_X)
            for tag, centre in (("fom", centre_fom), ("nn", centre_nn)):
                columns[f"v_{tag}"] = np.interp(
                    GHIA_X, x_full,
                    np.concatenate(([0.0], centre[1], [0.0])))
            columns["v_ghia"] = np.array(GHIA_V[key])
            write_csv(CASE_DIR, f"{stem}.csv", columns)
        names = [f"nn_steady_target{target:g}_n{args.n}.vti",
                 f"{stem}.seeds.csv", f"{stem}.rescan.csv"]
        if loo_rows:
            names.append(f"{stem}.loo.csv")
        if key is not None:
            names.append(f"{stem}.csv")
        print(f"artifacts under {output_path(CASE_DIR, '')}: "
              + ", ".join(names))

    if args.test:
        # Machine-level assertions only: coefficients, fields and
        # centrelines are finite, the training points are fitted to
        # 1e-2, out-of-range parameters are rejected and the same seed
        # retrains to the identical prediction (n = 16 carries no
        # accuracy statement).
        try:
            median["model"].coefficients(res[-1] * 1.5)
            range_rejected = False
        except ValueError:
            range_rejected = True
        checks = {
            "coefficients_finite": bool(all(
                np.isfinite(r["a_target"]).all() for r in seeds_data)),
            "fields_finite": bool(all(
                np.isfinite(r["u_nn"]).all()
                and np.isfinite(r["v_nn"]).all()
                and np.isfinite(r["u_fit"]).all()
                and np.isfinite(r["v_fit"]).all() for r in seeds_data)),
            "centrelines_finite": bool(
                np.isfinite(centre_fom[0]).all()
                and np.isfinite(centre_fom[1]).all()
                and np.isfinite(centre_nn[0]).all()
                and np.isfinite(centre_nn[1]).all()),
            "train_error": all(r["err_train_max"] <= 1e-2
                               for r in seeds_data),
            "range_rejected": range_rejected,
            "same_seed_bitwise": bool(np.array_equal(a_seed0, a_check)),
        }
        report_test(all(checks.values()),
                    f"(n = {args.n}, r = {rank}, seeds = {args.seeds}, "
                    f"checks = {checks})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=128,
                        help="grid resolution (n x n, even; common to "
                             "every Reynolds number; default 128)")
    parser.add_argument("--re-sweep", type=str, default=None,
                        help="comma-separated Reynolds numbers whose "
                             "steady FOM solutions form the parameter "
                             f"family (default {DENSE_SWEEP})")
    parser.add_argument("--re-target", type=float, default=None,
                        help="held-out Reynolds number for the POD-NN "
                             "prediction; must lie inside the sweep "
                             "range (no extrapolation; default "
                             f"{DEFAULT_TARGET:g})")
    parser.add_argument("--rank", type=int, default=None,
                        help="POD rank r per velocity component (default: "
                             "one below the family size)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="number of training seeds (default 5; a "
                             "gate verdict requires every seed to pass)")
    parser.add_argument("--hidden", type=str, default="64,64",
                        help="comma-separated hidden-layer widths "
                             "(default 64,64)")
    parser.add_argument("--adam-epochs", type=int, default=1000,
                        help="full-batch Adam steps (default 1000)")
    parser.add_argument("--lbfgs-iterations", type=int, default=3000,
                        help="L-BFGS max_iter (default 3000)")
    parser.add_argument("--loo", action="store_true",
                        help="leave-one-out diagnostics over the internal "
                             "sweep members (needs a sweep of >= 3)")
    parser.add_argument("--timing", action="store_true",
                        help="print per-seed training seconds and the "
                             "minimum single-point inference time")
    parser.add_argument("--test", action="store_true",
                        help="short machine-level configuration (n = 16, "
                             "sweep 50,...,200 -> target 141, 2 seeds, "
                             "hidden 16,16, 200 + 200); asserts contract "
                             "invariants only, reads and writes no "
                             "caches or artifacts")
    args = parser.parse_args()

    if args.test:
        args.n = 16
        args.seeds = 2
        args.hidden = "16,16"
        args.adam_epochs = 200
        args.lbfgs_iterations = 200
        args.loo = False
    sweep = (args.re_sweep if args.re_sweep is not None
             else (TEST_SWEEP if args.test else DENSE_SWEEP))
    if args.re_target is None:
        args.re_target = TEST_TARGET if args.test else DEFAULT_TARGET

    try:
        res = sorted(float(token) for token in sweep.split(","))
    except ValueError:
        parser.error("--re-sweep must be a comma-separated list of "
                     "Reynolds numbers")
    if args.n < 4:
        parser.error("--n must be at least 4")
    if args.n % 2:
        parser.error("--n must be even: the centreline probe averages the "
                     "two cell columns straddling the centre")
    sweep_ok = all(re > 0.0 and math.isfinite(re) for re in res)
    if len(res) < 2 or not sweep_ok or len(set(res)) != len(res):
        parser.error("--re-sweep needs >= 2 distinct positive finite "
                     "Reynolds numbers")
    if not (args.re_target > 0.0 and math.isfinite(args.re_target)):
        parser.error("--re-target must be positive and finite")
    if args.re_target in res:
        parser.error("--re-target must be held out from --re-sweep")
    if not (min(res) <= args.re_target <= max(res)):
        parser.error("--re-target must lie inside the sweep range: the "
                     "POD-NN does not extrapolate")
    if args.rank is not None and args.rank < 1:
        parser.error("--rank must be at least 1")
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    try:
        args.hidden = tuple(int(token) for token in args.hidden.split(","))
    except ValueError:
        parser.error("--hidden must be a comma-separated list of "
                     "positive integers")
    if any(w <= 0 for w in args.hidden):
        parser.error("--hidden needs comma-separated positive integers")
    if args.adam_epochs < 0 or args.lbfgs_iterations < 0:
        parser.error("--adam-epochs and --lbfgs-iterations must be >= 0")
    if args.adam_epochs == 0 and args.lbfgs_iterations == 0:
        parser.error("at least one of --adam-epochs / --lbfgs-iterations "
                     "must be positive")
    if args.loo and len(res) < 3:
        parser.error("--loo needs a sweep of at least 3 Reynolds numbers")
    run_pod_nn(args, res)


if __name__ == "__main__":
    main()
