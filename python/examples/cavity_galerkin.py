"""Steady-state Re-parametrized POD-Galerkin ROM on the lid-driven cavity.

The cavity (cavity.py) is a steady case: at the Reynolds numbers it
validates (up to 3200) the 2D flow is a fixed point.  This driver is the
steady counterpart of the transient Re-parametrized flow of
vortex_shedding_galerkin.py.

Offline, one steady SIMPLE solution per sweep Reynolds number (the FOM,
with cavity.py's solver settings on ONE common grid) feeds a single joint
fit.  The steady states form a parameter family: POD over that family
gives the basis (the parameter axis takes the place of the time axis of
the transient drivers) and nu = 1/Re enters the quadratic design as the
known parameter (the parameter_mu mechanism).

Online, the reduced steady right-hand side of the pressure-basis ROM
(rom.precomputed.ReducedPressureRom: M1 full pressure solve, M2 reduced
solve) is solved for its zero at the held-out --re-target by Newton
iteration.  That zero is the state a time-marched ROM would relax to,
obtained here without time integration.  The initial guess interpolates
the two neighbouring sweep states in log-Re, so the target FOM solution
never enters the solve - it only serves as the reference afterwards.

dt_p is the transient diagonal of the per-evaluation pressure solve
(a_P + rho V/dt_p; the steady Central diagonal is indefinite at these
cell Peclet numbers).  The steady state depends on it only weakly; the
x 0.5 / x 2 solves quantify that.

Diagnostics, no physical assertions outside --test: the relative L2
velocity error against the target FOM steady state, the representability
floor (the target FOM state projected on the basis), the error of plain
interpolation between the neighbouring sweep FOM states, Ghia centreline
metrics (cavity.profile_errors), the vortex-centre location, the
training-point consistency (the M1 state solved back at every sweep Re)
and the dt_p sensitivity.  Outputs: the FOM and ROM steady fields as
.vti, a centreline table and a Re-scan summary as CSV, all under
output/<case>/.

Run:  python python/examples/cavity_galerkin.py
      [--n N] [--rank R] [--pressure-rank RP] [--dt-p DT]
      [--re-sweep RE1,RE2,...] [--re-target RE_T] [--timing] [--test]
"""

import argparse
import math
import time

import numpy as np

from _common import (fvm, output_path, print_simple_status, report_test,
                     write_csv, write_results)
from cavity import GHIA_U, GHIA_V, GHIA_X, GHIA_Y, profile_errors
from rom import pod_decompose
from rom.precomputed import (ReducedPressureRom, fit_reduced_operators,
                             fit_rhie_chow_fields, make_fit_samples,
                             projected_pressure_snapshots)

RHO = 1.0
CASE_DIR = "cavity_galerkin"

# Cavity.py's --test acceptance limits (L-inf, L2) per Ghia Reynolds
# number: the literature gate of the steady ROM at the target.
GHIA_LIMITS = {100: (2.0e-2, 1.0e-2), 400: (2.0e-2, 1.2e-2),
               1000: (3.0e-2, 1.5e-2), 3200: (9.0e-2, 3.7e-2)}

DEFAULT_SWEEP = "100,200,400,800,1600,3200"
DEFAULT_TARGET = 1000.0


def make_mesh(n):
    """The cavity's n x n Cartesian mesh on the unit square (cavity.run)."""
    return fvm.CartesianMesh(n, n, 0.0, 0.0, 1.0, 1.0)


def make_boundary_fields(mesh):
    """cavity.run's boundary fields: the lid moves with U = 1, the other
    walls are no-slip, the pressure is all-Neumann (closed cavity)."""
    bc_u = fvm.BoundaryField(mesh)
    bc_u.set(fvm.BoundaryField.North, fvm.BCType.Dirichlet, 1.0)
    for side in (fvm.BoundaryField.East, fvm.BoundaryField.West,
                 fvm.BoundaryField.South):
        bc_u.set(side, fvm.BCType.Dirichlet, 0.0)
    bc_v = fvm.BoundaryField(mesh)
    for side in (fvm.BoundaryField.North, fvm.BoundaryField.East,
                 fvm.BoundaryField.West, fvm.BoundaryField.South):
        bc_v.set(side, fvm.BCType.Dirichlet, 0.0)
    return bc_u, bc_v, fvm.BoundaryField(mesh)


def simple_config(re):
    """Steady SIMPLE settings of cavity.run, taken from the lowest
    calibrated tier not below ``re`` (cavity.py calibrates 100/400, 1000
    and 3200): the outer tolerance and the momentum relaxation differ per
    tier, the rest is shared.  The iteration cap is 6000 everywhere:
    cavity.py's 3000 for the lower tiers is calibrated on 64x64, while
    the corner eddies of a 128x128 grid converge more slowly (Re = 100
    needs about 3300 iterations there, measured 2026-11-29)."""
    if re <= 400.0:
        tolerance, max_iterations, relaxation_u = 1e-6, 6000, 0.7
    elif re <= 1000.0:
        tolerance, max_iterations, relaxation_u = 1e-6, 6000, 0.6
    else:
        tolerance, max_iterations, relaxation_u = 2e-5, 6000, 0.7
    cfg = fvm.SimpleConfig()
    cfg.tolerance = tolerance
    cfg.max_iterations = max_iterations
    cfg.relaxation_u = relaxation_u
    cfg.relaxation_p = 0.3
    cfg.scheme = fvm.ConvectionScheme.Central
    cfg.solver_config.tolerance = 1e-9
    cfg.solver_config.max_iterations = 2000
    cfg.pressure_solver_config.tolerance = 1e-9
    cfg.pressure_solver_config.max_iterations = 2000
    return cfg


def pressure_solver_config():
    """Pressure linear-solver settings of the Galerkin drivers (eigen CG,
    tolerance 1e-9), carried on a PisoConfig as in the transient ones."""
    cfg = fvm.PisoConfig()
    cfg.pressure_solver_config.tolerance = 1e-9
    cfg.pressure_solver_config.max_iterations = 20000
    return cfg.pressure_solver_config


def solve_steady(re, n, mesh, bc_u, bc_v, bc_p, use_cache):
    """FOM steady solution at Re on the n x n grid: (u, v, p, iterations).

    Steady SIMPLE from rest with cavity.run's settings; non-convergence
    raises (the tolerances are never loosened here).  Outside --test each
    solution is cached as npz under the case output directory and reused
    while ``re`` and ``n`` match.
    """
    path = (output_path(CASE_DIR, f"steady_re{re:g}_n{n}.npz")
            if use_cache else None)
    if path is not None and path.exists():
        with np.load(path) as npz:
            if float(npz["re"]) == re and int(npz["n"]) == n:
                iterations = int(npz["iterations"])
                print(f"Re = {re:g}: cached steady solution {path.name} "
                      f"({iterations} iterations)")
                return (np.array(npz["u"]), np.array(npz["v"]),
                        np.array(npz["p"]), iterations)
    velocity = fvm.VectorField(mesh, "velocity")
    pressure = fvm.ScalarField(mesh, "pressure")
    flux = fvm.FaceFluxField(mesh, "phi")
    velocity.u.set_constant(0.0)
    velocity.v.set_constant(0.0)
    pressure.set_constant(0.0)
    flux.set_zero()

    tic = time.perf_counter()
    result = fvm.solve_simple(mesh, RHO, RHO / re, bc_u, bc_v, bc_p,
                              simple_config(re), velocity, pressure, flux)
    print_simple_status(f"Re = {re:g}, {n}x{n}", result,
                        suffix=f", {time.perf_counter() - tic:.1f} s wall")
    if not result.converged:
        raise RuntimeError(f"SIMPLE did not converge at Re = {re:g} on the "
                           f"{n}x{n} grid")

    u = np.array(velocity.u.to_numpy(), copy=True)
    v = np.array(velocity.v.to_numpy(), copy=True)
    p = np.array(pressure.to_numpy(), copy=True)
    if path is not None:
        x = (np.arange(n) + 0.5) * mesh.dx()
        y = (np.arange(n) + 0.5) * mesh.dy()
        np.savez(str(path), re=re, n=n, u=u, v=v, p=p, cx=np.tile(x, n),
                 cy=np.repeat(y, n), iterations=int(result.iterations),
                 converged=True)
    return u, v, p, int(result.iterations)


def centrelines(n, u, v):
    """u along x = 0.5 and v along y = 0.5, cavity.run's convention: the
    mean of the two cell columns / rows straddling the centre (cell
    index j*n + i: row j = y, column i = x)."""
    u2 = u.reshape(n, n)
    v2 = v.reshape(n, n)
    return (0.5 * (u2[:, n // 2 - 1] + u2[:, n // 2]),
            0.5 * (v2[n // 2 - 1, :] + v2[n // 2, :]))


def sign_crossing(coord, values, k):
    """Coordinate where ``values`` changes sign nearest to index ``k``
    (linear interpolation between the two cells; ``coord[first]`` when
    both are zero); ``coord[k]`` when no sign change exists."""
    for step in range(1, coord.size):
        for first in (k - step, k + step - 1):
            if 0 <= first and first + 1 < coord.size \
                    and values[first] * values[first + 1] <= 0.0:
                denominator = values[first] - values[first + 1]
                frac = (values[first] / denominator if denominator != 0.0
                        else 0.0)
                return float(coord[first]
                             + frac * (coord[first + 1] - coord[first]))
    return float(coord[k])


def vortex_centre(n, x, y, u, v):
    """Primary vortex centre (x_c, y_c): the u = v = 0 point refined from
    the cell of minimum speed inside the box [0.25, 0.8]^2 - the corner
    vortices carry stagnation points too, the primary one is the one
    nearest the centre.  Near the centre u is close to zero all along the
    row and v all along the column, so x_c is the sign change of v on that
    row and y_c the sign change of u on that column."""
    u2 = u.reshape(n, n)
    v2 = v.reshape(n, n)
    speed = u2 * u2 + v2 * v2
    j0, j1 = np.searchsorted(y, (0.25, 0.8))
    i0, i1 = np.searchsorted(x, (0.25, 0.8))
    inside = np.zeros(speed.shape, dtype=bool)
    inside[j0:j1, i0:i1] = True
    j, i = np.unravel_index(int(np.argmin(np.where(inside, speed, np.inf))),
                            speed.shape)
    return sign_crossing(x, v2[j, :], i), sign_crossing(y, u2[:, i], j)


def relative_velocity_error(u, v, u_ref, v_ref):
    """Relative L2 velocity error over both components."""
    diff2 = (float(np.mean((u - u_ref) ** 2))
             + float(np.mean((v - v_ref) ** 2)))
    ref2 = (float(np.mean(u_ref ** 2)) + float(np.mean(v_ref ** 2)))
    return math.sqrt(diff2 / ref2)


def steady_solve(rom, a_u0, a_v0, nu, rel_tol=1e-8, max_iter=40):
    """Newton solve of the reduced steady rhs ``rom.rhs(a_u, a_v, nu) = 0``.

    The rhs is the M1/M2 reduced right-hand side (the Galerkin-projected
    steady momentum residual with its pressure solve); its zero is the
    state a time-marched ROM would relax to.  The Jacobian is forward
    differenced and the step is halved while the residual norm would
    grow.  Convergence: the residual norm falls below ``rel_tol`` times
    its start, or the accepted update is below 1e-10 (the pressure-solve
    tolerance puts a noise floor under the residual that the update
    criterion is immune to).

    Returns (a_u, a_v, history, evaluations, converged): ``history`` is
    the residual norm per iterate (index 0 = the start), ``evaluations``
    the number of rhs evaluations.
    """
    r_u = a_u0.size
    x = np.concatenate((np.asarray(a_u0, dtype=np.float64),
                        np.asarray(a_v0, dtype=np.float64)))
    evaluations = 0

    def residual(state):
        nonlocal evaluations
        evaluations += 1
        f_u, f_v = rom.rhs(state[:r_u], state[r_u:], nu)
        return np.concatenate((f_u, f_v))

    def tiny(vector):
        return float(np.linalg.norm(vector)) <= 1e-10 * max(
            1.0, float(np.linalg.norm(x)))

    update = np.full(x.size, np.inf)
    f = residual(x)
    history = [float(np.linalg.norm(f))]
    for _ in range(max_iter):
        if not np.isfinite(history[-1]) or history[-1] <= rel_tol * history[0]:
            break
        jac = np.empty((x.size, x.size))
        for k in range(x.size):
            step = 1e-6 * max(1.0, abs(x[k]))
            perturbed = x.copy()
            perturbed[k] += step
            jac[:, k] = (residual(perturbed) - f) / step
        if not np.isfinite(jac).all():
            break  # a perturbed rhs evaluation is not finite
        try:
            delta = np.linalg.solve(jac, -f)
        except np.linalg.LinAlgError:
            break
        scale = 1.0
        for _ in range(10):
            f_new = residual(x + scale * delta)
            norm_new = float(np.linalg.norm(f_new))
            if np.isfinite(norm_new) and norm_new < history[-1]:
                break
            scale *= 0.5
        else:
            break  # no damped step reduces the residual: stalled
        update = scale * delta
        x, f = x + update, f_new
        history.append(norm_new)
        if tiny(update):
            break
    converged = bool(np.isfinite(x).all()) and bool(
        np.isfinite(history[-1])) and (
        history[-1] <= rel_tol * history[0] or tiny(update))
    return x[:r_u], x[r_u:], history, evaluations, converged


def sweep_bracket(res, re_target):
    """Sweep indices (lo, hi) bracketing ``re_target`` in log-Re and the
    upper one's linear weight; outside the sweep range the nearest sweep
    state is returned for both (weight 0)."""
    logs = np.log(np.asarray(res, dtype=np.float64))
    target = math.log(re_target)
    for k in range(logs.size - 1):
        if logs[k] <= target <= logs[k + 1]:
            return k, k + 1, float(
                (target - logs[k]) / (logs[k + 1] - logs[k]))
    nearest = int(np.argmin(np.abs(logs - target)))
    return nearest, nearest, 0.0


def ghia_key(re):
    """Integer key into the Ghia tables for ``re``, None when absent."""
    key = int(re) if float(re).is_integer() else None
    return key if key in GHIA_U else None


def write_steady(mesh, u, v, filename, p=None):
    """Write a steady velocity field (and the pressure when given) as
    .vti under the case output directory."""
    velocity = fvm.VectorField(mesh, "steady_velocity")
    velocity.u.to_numpy()[:] = u
    velocity.v.to_numpy()[:] = v
    if p is None:
        return write_results(mesh, velocity, None, CASE_DIR, filename,
                             scalars={}, vectors={"velocity": velocity})
    pressure = fvm.ScalarField(mesh, "steady_pressure")
    pressure.to_numpy()[:] = p
    return write_results(mesh, velocity, pressure, CASE_DIR, filename)


def run_steady_re_param(args, res):
    """Steady Re-parametrized flow: FOM family on one grid -> POD basis
    over the sweep family -> joint (a, nu) fit -> Newton steady states at
    the held-out target; diagnostics and outputs as in the module
    docstring (no physical assertions outside --test)."""
    mesh = make_mesh(args.n)
    bc_u, bc_v, bc_p = make_boundary_fields(mesh)
    x = (np.arange(args.n) + 0.5) * mesh.dx()
    y = (np.arange(args.n) + 0.5) * mesh.dy()
    use_cache = not args.test
    dt_p = args.dt_p if args.dt_p is not None else 1.0 / args.n
    target = args.re_target

    # -- FOM family: every sweep Re plus the held-out reference ---------
    family = {}          # re -> (u, v, p)
    fom = {}             # re -> (iterations, x_c, y_c, min u, min v)
    every = res + [target]
    for re in every:
        u, v, p, iterations = solve_steady(re, args.n, mesh, bc_u, bc_v,
                                           bc_p, use_cache)
        family[re] = (u, v, p)
        u_c, v_c = centrelines(args.n, u, v)
        centre = vortex_centre(args.n, x, y, u, v)
        fom[re] = (iterations, centre[0], centre[1],
                   float(u_c.min()), float(v_c.min()))
        if not args.test:
            write_steady(mesh, u, v, f"fom_steady_re{re:g}_n{args.n}.vti", p)
        if ghia_key(re) is not None:
            print(f"FOM steady state at Re = {re:g}, Ghia centrelines:")
            profile_errors(ghia_key(re), x, u_c, y, v_c)

    # -- basis over the sweep family (the target stays out) --------------
    train_u = np.stack([family[re][0] for re in res])
    train_v = np.stack([family[re][1] for re in res])
    pod_u_full = pod_decompose(train_u)
    pod_v_full = pod_decompose(train_v)
    available = pod_u_full.modes.shape[0]
    rank = available - 1 if args.rank is None else args.rank
    rank = max(1, min(rank, available))
    pod_u = pod_u_full.truncated(rank)
    pod_v = pod_v_full.truncated(rank)
    print(f"steady-family POD over {len(res)} sweep states: rank r = {rank}")
    print(f"{'mode':>5} {'energy':>12} {'cumulative':>12} {'err(r)':>12}"
          "   (u basis)")
    for r in range(1, rank + 1):
        print(f"{r:5d} {pod_u_full.energy[r - 1]:12.3e} "
              f"{pod_u_full.cumulative_energy[r - 1]:12.8f} "
              f"{pod_u_full.reconstruction_error(r):12.3e}")

    a_u_snap = pod_u.project(train_u)
    a_v_snap = pod_v.project(train_v)
    nu_rows = np.array([RHO / re for re in res])
    rng = np.random.default_rng(1)
    au, av, ap = make_fit_samples(a_u_snap, a_v_snap, parameter=nu_rows,
                                  rng=rng)
    # The graded parameter perturbation scales with the spread of nu,
    # which across a log-spaced family reaches behind zero for the
    # smallest viscosities.  The fits are polynomials in nu and do not
    # mind, but the projection pressures behind the pressure basis solve
    # on the transient diagonal: non-positive viscosities are dropped.
    keep = ap > 0.0
    if not keep.all():
        print(f"fit samples: dropped {int((~keep).sum())} of {keep.size} "
              "rows with a non-positive perturbed viscosity")
    au, av, ap = au[keep], av[keep], ap[keep]

    mu0 = RHO / res[0]
    p_cfg = pressure_solver_config()
    p_proj = projected_pressure_snapshots(
        mesh, mu0, RHO, pod_u, pod_v, bc_u, bc_v, bc_p,
        fvm.ConvectionScheme.Central, au, av, dt_p, solver_config=p_cfg,
        parameter_samples=ap, parameter_mu=float)
    pod_pp = pod_decompose(p_proj)
    rank_p = min(args.pressure_rank, pod_pp.modes.shape[0])
    fit = fit_reduced_operators(
        mesh, mu0, RHO, pod_u, pod_v, bc_u, bc_v,
        fvm.ConvectionScheme.Central, au, av,
        pressure_basis=(pod_pp.modes[:rank_p], pod_pp.mean),
        parameter_samples=ap, parameter_mu=float, rng=rng)
    field_fit = fit_rhie_chow_fields(
        mesh, mu0, RHO, pod_u, pod_v, bc_u, bc_v,
        fvm.ConvectionScheme.Central, au, av,
        parameter_samples=ap, parameter_mu=float, rng=rng)
    print(f"parameterized fit: r_p = {rank_p} (cumulative energy "
          f"{pod_pp.cumulative_energy[rank_p - 1]:.6f}), quadratic "
          f"holdout {fit.holdout_residual:.2e}, Rhie-Chow field holdout "
          f"{field_fit.holdout_residual:.2e}, dt_p = {dt_p:.5g}")

    # -- steady states at the held-out target ---------------------------
    nu_target = RHO / target

    def make_rom(reduced_solve=False, dt=dt_p):
        return ReducedPressureRom(fit, field_fit, mesh, RHO, bc_u, bc_v,
                                  bc_p, dt, solver_config=p_cfg,
                                  reduced_solve=reduced_solve)

    def report_solve(tag, re, outcome):
        history = outcome[2]
        ratio = history[-1] / history[0] if history[0] > 0.0 else 0.0
        print(f"{tag} steady state at Re = {re:g}: {len(history) - 1} "
              f"Newton iterations, {outcome[3]} rhs evaluations, residual "
              f"ratio {ratio:.2e}, "
              f"{'converged' if outcome[4] else 'NOT converged'}")

    def reconstructed(a_u, a_v):
        return pod_u.mean + a_u @ pod_u.modes, pod_v.mean + a_v @ pod_v.modes

    lo, hi, weight = sweep_bracket(res, target)
    a0_u = (1.0 - weight) * a_u_snap[lo] + weight * a_u_snap[hi]
    a0_v = (1.0 - weight) * a_v_snap[lo] + weight * a_v_snap[hi]
    print(f"initial guess: log-Re interpolation of Re = {res[lo]:g} and "
          f"Re = {res[hi]:g} (weight {weight:.3f} on the upper one)")

    states = {}         # tag -> steady_solve outcome
    for tag, reduced_solve in (("m1", False), ("m2", True)):
        tic = time.perf_counter()
        outcome = steady_solve(make_rom(reduced_solve), a0_u, a0_v, nu_target)
        if args.timing:
            print(f"timing ROM {tag}: "
                  f"{(time.perf_counter() - tic) / outcome[3] * 1000:7.1f} "
                  "ms per rhs evaluation")
        report_solve(tag, target, outcome)
        states[tag] = outcome

    # -- diagnostics against the target FOM steady state ----------------
    u_t, v_t = family[target][0], family[target][1]
    a_floor = (pod_u.project(u_t[None, :])[0], pod_v.project(v_t[None, :])[0])
    err_proj = relative_velocity_error(*reconstructed(*a_floor), u_t, v_t)
    u_i = (1.0 - weight) * train_u[lo] + weight * train_u[hi]
    v_i = (1.0 - weight) * train_v[lo] + weight * train_v[hi]
    err_interp = relative_velocity_error(u_i, v_i, u_t, v_t)
    fields = {tag: reconstructed(state[0], state[1])
              for tag, state in states.items()}
    err_target = {tag: relative_velocity_error(*field, u_t, v_t)
                  for tag, field in fields.items()}
    err_m12 = relative_velocity_error(*fields["m2"], *fields["m1"])
    print(f"target Re = {target:g}, relative L2 velocity error: "
          f"representability floor {err_proj:.3e}, log-Re interpolation "
          f"of the neighbouring FOM states {err_interp:.3e}, "
          + ", ".join(f"{tag} {err_target[tag]:.3e}" for tag in states)
          + f"; |M1 - M2| {err_m12:.3e}")

    train_err = {}      # re -> (error, converged)
    if not args.test:
        rom_train = make_rom()
        for k, re in enumerate(res):
            outcome = steady_solve(rom_train, a_u_snap[k], a_v_snap[k],
                                   RHO / re)
            report_solve("m1 (training point)", re, outcome)
            field = reconstructed(outcome[0], outcome[1])
            train_err[re] = (relative_velocity_error(*field, family[re][0],
                                                     family[re][1]),
                             outcome[4])
            print(f"   training-point error vs its own FOM state: "
                  f"{train_err[re][0]:.3e}")
            write_steady(mesh, field[0], field[1],
                         f"rom_steady_m1_re{re:g}_n{args.n}.vti")

    dt_sens = {}        # dt_p factor -> (deviation, converged)
    if not args.test:
        for factor in (0.5, 2.0):
            outcome = steady_solve(make_rom(dt=factor * dt_p), a0_u, a0_v,
                                   nu_target)
            report_solve(f"m1 (dt_p x {factor:g})", target, outcome)
            dt_sens[factor] = (relative_velocity_error(
                *reconstructed(outcome[0], outcome[1]), *fields["m1"]),
                outcome[4])
            print(f"   deviation from the dt_p solution: "
                  f"{dt_sens[factor][0]:.3e}")

    # -- centreline metrics at the target ------------------------------
    key = ghia_key(target)
    centre = {tag: centrelines(args.n, field[0], field[1])
              for tag, field in fields.items()}
    centre["fom"] = centrelines(args.n, u_t, v_t)
    ghia = None         # tag -> (metrics, within limits)
    if key is not None:
        limit, limit_l2 = GHIA_LIMITS[key]
        print(f"Ghia centrelines at the target Re = {target:g} "
              f"(limits L-inf {limit:.1e}, L2 {limit_l2:.1e}):")
        ghia = {}
        for tag in ("fom", "m1", "m2"):
            u_c, v_c = centre[tag]
            print(f"{tag}:")
            metrics = profile_errors(key, x, u_c, y, v_c)
            worst = max(metrics["u_linf"], metrics["v_linf"])
            worst_l2 = max(metrics["u_l2"], metrics["v_l2"])
            within = worst <= limit and worst_l2 <= limit_l2
            print(f"   worst L-inf {worst:.4e}, worst L2 {worst_l2:.4e}, "
                  f"{'within' if within else 'OUTSIDE'} the limits")
            ghia[tag] = (metrics, within)

    # -- acceptance gates (pre-registered; misses are reported) ---------
    newton_ok = (all(state[4] for state in states.values())
                 and all(ok for _, ok in train_err.values())
                 and all(ok for _, ok in dt_sens.values()))
    gates = [
        ("1 fit holdouts <= 1e-10",
         max(fit.holdout_residual, field_fit.holdout_residual) <= 1e-10),
        ("2 every Newton solve converged", newton_ok),
        ("3 target centreline within Ghia limits",
         None if ghia is None else ghia["m1"][1] and ghia["m2"][1]),
        ("4 err(M1) <= 2 x floor", err_target["m1"] <= 2.0 * err_proj),
        ("5 |M1 - M2| <= 1e-2", err_m12 <= 1e-2),
        ("6 dt_p x 0.5 / x 2 deviation <= 1e-2",
         None if not dt_sens
         else all(dev <= 1e-2 for dev, _ in dt_sens.values())),
    ]
    print("acceptance gates (diagnostics only):")
    for name, ok in gates:
        verdict = "n.a." if ok is None else ("PASS" if ok else "MISS")
        print(f"  {name:<40} {verdict}")

    # -- outputs ---------------------------------------------------------
    stem = (f"reparam_steady_sweep{'-'.join(f'{re:g}' for re in res)}"
            f"_target{target:g}_n{args.n}")
    if not args.test:
        for tag, field in fields.items():
            write_steady(mesh, field[0], field[1],
                         f"rom_steady_{tag}_target{target:g}_n{args.n}.vti")
        cols = list(zip(*(fom[re] for re in every)))
        train_only = len(res)
        rescan = {
            "re": np.array(every),
            "fom_iterations": np.array(cols[0], dtype=np.float64),
            "vortex_x": np.array(cols[1]),
            "vortex_y": np.array(cols[2]),
            "min_u": np.array(cols[3]),
            "min_v": np.array(cols[4]),
            "rom_train_err": np.array([train_err[re][0] if re in train_err
                                       else np.nan for re in every]),
            "err_target_m1": np.array([np.nan] * train_only
                                      + [err_target["m1"]]),
            "err_target_m2": np.array([np.nan] * train_only
                                      + [err_target["m2"]]),
            "err_proj": np.array([np.nan] * train_only + [err_proj]),
            "err_interp": np.array([np.nan] * train_only + [err_interp]),
        }
        write_csv(CASE_DIR, f"{stem}.rescan.csv", rescan)
        if key is not None:
            y_full = np.concatenate(([0.0], y, [1.0]))
            x_full = np.concatenate(([0.0], x, [1.0]))
            columns = {"y": np.array(GHIA_Y)}
            for tag in ("fom", "m1", "m2"):
                columns[f"u_{tag}"] = np.interp(
                    GHIA_Y, y_full, np.concatenate(([0.0], centre[tag][0],
                                                    [1.0])))
            columns["u_ghia"] = np.array(GHIA_U[key])
            columns["x"] = np.array(GHIA_X)
            for tag in ("fom", "m1", "m2"):
                columns[f"v_{tag}"] = np.interp(
                    GHIA_X, x_full, np.concatenate(([0.0], centre[tag][1],
                                                    [0.0])))
            columns["v_ghia"] = np.array(GHIA_V[key])
            write_csv(CASE_DIR, f"{stem}.csv", columns)

    if args.test:
        # Machine-level assertions only: the fits are exact on holdout,
        # both target solves converged, and the states and centreline
        # metrics are finite (n = 16 carries no accuracy statement).
        checks = {
            "holdouts": gates[0][1],
            "newton_target": all(state[4] for state in states.values()),
            "coefficients_finite": bool(all(
                np.isfinite(state[0]).all() and np.isfinite(state[1]).all()
                for state in states.values())),
            "centrelines_finite": bool(all(
                np.isfinite(u_c).all() and np.isfinite(v_c).all()
                for u_c, v_c in centre.values())),
        }
        report_test(all(checks.values()),
                    f"(n = {args.n}, r = {rank}, r_p = {rank_p}, "
                    f"checks = {checks})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=128,
                        help="grid resolution (n x n, even; common to "
                             "every Reynolds number; default 128)")
    parser.add_argument("--re-sweep", type=str, default=None,
                        help="comma-separated Reynolds numbers whose "
                             "steady FOM solutions form the parameter "
                             f"family (default {DEFAULT_SWEEP})")
    parser.add_argument("--re-target", type=float, default=None,
                        help="held-out Reynolds number of the steady ROM "
                             f"solve (default {DEFAULT_TARGET:g})")
    parser.add_argument("--rank", type=int, default=None,
                        help="POD rank r per velocity component (default: "
                             "one below the family size)")
    parser.add_argument("--pressure-rank", type=int, default=16,
                        help="pressure POD rank r_p (default 16; 4 with "
                             "--test)")
    parser.add_argument("--dt-p", type=float, default=None,
                        help="transient diagonal of the pressure solve, "
                             "a_P + rho V/dt (default 1/n = h/U_lid)")
    parser.add_argument("--timing", action="store_true",
                        help="print the cost of each Newton rhs evaluation")
    parser.add_argument("--test", action="store_true",
                        help="short machine-level configuration (n = 16, "
                             "sweep 50,100,200 -> target 141); asserts "
                             "contract invariants only")
    args = parser.parse_args()

    if args.test:
        args.n = 16
        args.pressure_rank = 4
    sweep = (args.re_sweep if args.re_sweep is not None
             else ("50,100,200" if args.test else DEFAULT_SWEEP))
    if args.re_target is None:
        args.re_target = 141.0 if args.test else DEFAULT_TARGET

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
    if args.pressure_rank < 1:
        parser.error("--pressure-rank must be at least 1")
    if args.rank is not None and args.rank < 1:
        parser.error("--rank must be at least 1")
    if args.dt_p is not None and not (args.dt_p > 0.0
                                      and math.isfinite(args.dt_p)):
        parser.error("--dt-p must be positive and finite")
    run_steady_re_param(args, res)


if __name__ == "__main__":
    main()
