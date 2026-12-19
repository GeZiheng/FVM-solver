"""Velocity-only POD-Galerkin ROM diagnostic on cylinder vortex shedding.

Elastic target of phase 6.3: diagnostics only, NO physical assertions
(a pure-velocity ROM has no pressure constraint, so limit-cycle
preservation is not guaranteed -- plan risk 4).

Runs the same coarse Re = 100 shedding FOM as vortex_shedding_rom.py
(make_mesh grid, cylinder far-field static BCs, deterministic
asymmetric seed, u/v/p snapshots every --snap-every steps), takes a
windowed POD over the last --window-frac fraction, and integrates the
Galerkin ROM from the window start with rom.galerkin.GalerkinRom
(explicit RK4, static BCs so no bc_refresh).  The oscillation frequency
of the first two POD coefficients (a_1, a_2) is extracted with an FFT
of the mean-removed a_2 record (a_2 has no DC offset issues on the
window; method noted because peak-counting would work equally well)
and converted into a Strouhal number St = f * D / U_inf (D = 1, U = 1),
printed against the FOM St from the force-coefficient history and the
literature band 0.164-0.167.  --projection additionally integrates a
second ROM on the same windowed basis with a per-stage predictive FOM
pressure projection (Phase 6.4) and prints the zero-pressure vs
projective comparison (St, coefficient std, relative error vs the FOM
snapshots) -- still diagnostics only, NO physical assertions.  --test
runs a short machine-level configuration (advance completes,
coefficients finite, projection round-trip) and asserts nothing
physical.  --re-sweep/--re-target switch to the Re-parametrized flow
(one windowed FOM collection per sweep Reynolds number feeding a joint
fit with nu = 1/Re as the known parameter, online advance at the
held-out target Reynolds number against a fresh FOM reference; every
sweep member and the target run first pass a stationarity guard --
check_stationarity splits each POD window into six blocks and rejects
the run when a block's Cl amplitude, Cd mean or period deviates from
the last block's by more than --stationarity-tol, 0 disables the
check; the coefficient / error and Strouhal-spectrum curves go to CSV
under output/<case>/, and --frames writes the reconstruction frames).
With --fom-cache each Reynolds number's FOM collection is stored once
as a contract-v1 .npz under output/<case>/fom_cache/ and reloaded by
later runs (only the FOM solve is skipped).

Run:  python python/examples/vortex_shedding_galerkin.py
      [--grid {coarse,medium,fine}] [--dt DT] [--end-time T] [--re RE]
      [--snap-every K] [--window-frac F] [--rank R] [--dt-rom DT]
      [--projection] [--precomputed] [--pressure-basis]
      [--pressure-rank RP] [--reduced-pressure] [--timing] [--frames N]
      [--re-sweep RE1,RE2,...] [--re-target RE_T]
      [--stationarity-tol TOL] [--fom-cache] [--test]
"""

import argparse
import math
import time

import numpy as np

from _common import fvm, output_path, report_test, write_csv, write_results

from rom import SnapshotCollector, pod_decompose
from rom import fom_cache
from rom.galerkin import GalerkinRom
from rom.limit_cycle import block_stationarity, oscillation_metrics
from rom.precomputed import (PrecomputedGalerkinRom, ReducedPressureRom,
                             fit_reduced_operators, fit_rhie_chow_fields,
                             make_fit_samples,
                             projected_pressure_snapshots)

from cylinder import (GRIDS, configure_boundary_conditions,
                      force_coefficients)
from vortex_shedding import DIAMETER, RE, make_mesh, periodic_metrics

# U_inf = 1 (inflow Dirichlet u = 1, force_coefficients default u_in).
U_INF = 1.0
LITERATURE_ST = (0.164, 0.167)
CASE_DIR = "vortex_shedding_galerkin"
# --fom-cache: one contract-v1 .npz per Reynolds number under
# output/<CASE_DIR>/<FOM_CACHE_DIR>/ (git-ignored).
FOM_CACHE_DIR = "fom_cache"
# Force-coefficient history cadence of the --re-sweep flow, in steps.
FOM_SAMPLE = 10


def make_piso_config(dt):
    cfg = fvm.PisoConfig()
    cfg.dt = dt
    cfg.n_steps = 1
    cfg.n_correctors = 2
    cfg.time_scheme = fvm.TimeScheme.CrankNicolson
    cfg.scheme = fvm.ConvectionScheme.Central
    cfg.solver_config.tolerance = 1e-9
    cfg.solver_config.max_iterations = 20000
    cfg.pressure_solver_config.tolerance = 1e-9
    cfg.pressure_solver_config.max_iterations = 20000
    return cfg


def run(re, grid, dt, end_time, snap_every, sample):
    """FOM collection, mirroring vortex_shedding_rom.run (same seed);
    returns (mesh, collector, history=[(t, Cd, Cl)])."""
    mesh = make_mesh(grid)
    rho = 1.0
    mu = rho / re

    velocity = fvm.VectorField(mesh, "velocity")
    pressure = fvm.ScalarField(mesh, "pressure")
    flux = fvm.FaceFluxField(mesh, "phi")
    velocity.u.set_constant(1.0)
    # Deterministic asymmetric seed, identical to
    # vortex_shedding.run_case / vortex_shedding_rom.run.
    v_view = velocity.v.to_numpy()
    for cell in range(mesh.cell_count()):
        x, y = mesh.cell_centroid(cell)
        v_view[cell] = (1.0e-3 * math.sin(math.pi * x / 6.0)
                        * math.exp(-(x * x + y * y)))
    pressure.set_constant(0.0)
    flux.set_zero()

    bc_u, bc_v, bc_p = configure_boundary_conditions(mesh)
    cfg = make_piso_config(dt)

    steps = round(end_time / dt)
    collector = SnapshotCollector()
    collector.append(0.0, velocity.u.to_numpy(), velocity.v.to_numpy(),
                     pressure.to_numpy())
    history = []
    for step in range(steps):
        fvm.solve_piso(mesh, rho, mu, bc_u, bc_v, bc_p, cfg,
                       velocity, pressure, flux)
        if (step + 1) % snap_every == 0:
            collector.append((step + 1) * dt, velocity.u.to_numpy(),
                             velocity.v.to_numpy(),
                             pressure.to_numpy())
        if (step + 1) % sample == 0:
            cd, cl = force_coefficients(mesh, velocity, pressure,
                                        rho=rho, mu=mu)
            history.append(((step + 1) * dt, cd, cl))
        if (step + 1) % 500 == 0:
            print(f"t = {(step + 1) * dt:7.2f}  ({step + 1}/{steps})",
                  flush=True)
    return mesh, collector, history, (bc_u, bc_v, bc_p)


def fom_run(re, args):
    """--re-sweep FOM collection behind the opt-in --fom-cache disk
    cache (rom.fom_cache); returns the same tuple as run().

    Without --fom-cache this is a plain run() call (bit-identical to
    the previous behaviour, nothing is written).  With --fom-cache the
    collection is keyed by (Re, grid, dt, end time, snapshot stride,
    history cadence, rho) and stored once as a contract-v1 .npz under
    output/<case>/fom_cache/: a hit rebuilds the mesh and boundary
    conditions (both deterministic) and restores the history, so only
    the FOM solve is skipped.  The cache stores the FULL sequence, so
    --window-frac, the ranks and --stationarity-tol are NOT part of
    the key; the version-bump rule for numerics-changing edits is
    documented in the rom.fom_cache module docstring.
    """
    if not args.fom_cache:
        return run(re, args.grid, args.dt, args.end_time, args.snap_every,
                   sample=FOM_SAMPLE)
    params = fom_cache.fom_params(re=re, grid=args.grid, dt=args.dt,
                                  end_time=args.end_time,
                                  snap_every=args.snap_every,
                                  sample=FOM_SAMPLE, rho=1.0)
    path = fom_cache.cache_path(output_path(CASE_DIR, FOM_CACHE_DIR),
                                params)
    cached = fom_cache.load_fom(path, params)
    if cached is not None:
        print(f"Re = {re:g}: FOM cache hit {path.name} "
              f"({len(cached)} snapshots)", flush=True)
        mesh = make_mesh(args.grid)
        bc_u, bc_v, bc_p = configure_boundary_conditions(mesh)
        history = [(float(t), float(cd), float(cl))
                   for t, cd, cl in zip(cached.history_t,
                                        cached.history_cd,
                                        cached.history_cl)]
        return mesh, cached, history, (bc_u, bc_v, bc_p)
    print(f"Re = {re:g}: FOM cache miss, collecting the FOM run",
          flush=True)
    mesh, collector, history, (bc_u, bc_v, bc_p) = run(
        re, args.grid, args.dt, args.end_time, args.snap_every,
        sample=FOM_SAMPLE)
    # Cell-centre coordinates, the same call pattern as run()'s seed
    # loop (the contract cx/cy keys).
    cx = np.empty(mesh.cell_count())
    cy = np.empty(mesh.cell_count())
    for cell in range(mesh.cell_count()):
        x, y = mesh.cell_centroid(cell)
        cx[cell], cy[cell] = x, y
    saved = fom_cache.save_fom(path, collector, history, params,
                               cx=cx, cy=cy)
    print(f"Re = {re:g}: FOM cache wrote {saved.name} "
          f"({saved.stat().st_size / 2**20:.0f} MiB)", flush=True)
    return mesh, collector, history, (bc_u, bc_v, bc_p)


def relative_velocity_error(u, v, u_ref, v_ref):
    """Relative L2 velocity error over both components."""
    diff2 = (float(np.mean((u - u_ref) ** 2))
             + float(np.mean((v - v_ref) ** 2)))
    ref2 = (float(np.mean(u_ref ** 2)) + float(np.mean(v_ref ** 2)))
    return math.sqrt(diff2 / ref2)


def coefficient_strouhal(times, a_record):
    """Strouhal number of a mean-removed coefficient record via FFT.

    The dominant nonzero rfft bin of the detrended signal is the
    oscillation frequency; St = f * D / U with D = U = 1.  FFT is used
    over peak-counting because it stays well-defined when the record
    is too short for clean peaks (a pure diagnostic either way).
    """
    signal = np.asarray(a_record, dtype=np.float64)
    signal = signal - signal.mean()
    spectrum = np.abs(np.fft.rfft(signal))
    dt = times[1] - times[0]
    freqs = np.fft.rfftfreq(signal.size, d=dt)
    dominant = int(np.argmax(spectrum[1:])) + 1  # skip the DC bin
    return freqs[dominant] * DIAMETER / U_INF


def window_start(count, window_frac):
    """First index of the periodic window (last window_frac fraction)."""
    return int(count * (1.0 - window_frac))


def snapshot_rows(n_fom, snap_dt, dt_rom, n_steps):
    """Recorded ROM rows (0-based) matching FOM snapshots m = 1..n_fom-1.

    The record holds n_steps rows at t0 + n*dt_rom; snapshot m sits at
    t0 + m*snap_dt and takes the row nearest in time, clamped to the
    first and last record (a dt_rom of two snap_dt or more would
    otherwise reach behind the first row).
    """
    return np.array([max(1, min(round(m * snap_dt / dt_rom), n_steps)) - 1
                     for m in range(1, n_fom)], dtype=np.intp)


def check_stationarity(label, history, t_window, tol):
    """--re-sweep flow guard: reject a run whose POD window is not
    stationary.

    Splits the force-coefficient history rows ``(t, Cd, Cl)`` from
    ``t_window`` on into 6 blocks (rom.limit_cycle.block_stationarity)
    and compares each block's Cl amplitude, Cd mean and period with the
    last block's; the per-block table is always printed when the check
    is on.  A relative deviation beyond ``tol`` ends the program
    (SystemExit) before anything is fitted; ``tol == 0`` disables the
    check.
    """
    if tol == 0:
        print(f"{label}: stationarity check disabled (--stationarity-tol 0)")
        return
    hist = np.asarray(history, dtype=np.float64).reshape(-1, 3)
    hist_t = hist[:, 0]
    hist_cd = hist[:, 1]
    hist_cl = hist[:, 2]
    sample_dt = float(np.median(np.diff(hist_t)))
    keep = hist_t >= t_window - 0.5 * sample_dt
    win_t = hist_t[keep]
    win_cl = hist_cl[keep]
    win_cd = hist_cd[keep]
    try:
        blocks = block_stationarity(win_t, win_cl, win_cd)
    except ValueError as exc:
        print(f"{label}: stationarity check failed: {exc}")
        raise SystemExit(
            f"{label}: the window from t = {t_window:.2f} is too short "
            "to hold a periodic signal (the six stationarity blocks "
            "need several shedding periods each); lengthen --end-time "
            "or raise --window-frac, or disable the check with "
            "--stationarity-tol 0") from exc
    print(f"{label}: stationarity check, {blocks.amplitude.size} blocks "
          f"from t = {blocks.t_start[0]:.2f} on (deviations in % vs the "
          f"last block, tol {100 * tol:.2f}%):")
    print(f"{'block':>5} {'t_start':>8} {'t_end':>8} {'Cl amp':>9} "
          f"{'amp%':>8} {'Cd mean':>9} {'Cd%':>8} {'period':>8} "
          f"{'period%':>8}")
    for b in range(blocks.amplitude.size):
        print(f"{b + 1:>5d} {blocks.t_start[b]:8.2f} "
              f"{blocks.t_end[b]:8.2f} {blocks.amplitude[b]:9.4f} "
              f"{100 * blocks.dev_amplitude[b]:+8.2f} "
              f"{blocks.cd_mean[b]:9.4f} "
              f"{100 * blocks.dev_cd_mean[b]:+8.2f} "
              f"{blocks.period[b]:8.4f} "
              f"{100 * blocks.dev_period[b]:+8.2f}")
    quantity, devs = max(
        (("Cl amp", blocks.dev_amplitude),
         ("Cd mean", blocks.dev_cd_mean),
         ("period", blocks.dev_period)),
        key=lambda item: float(np.max(np.abs(item[1]))))
    k = int(np.argmax(np.abs(devs)))
    max_dev = float(abs(devs[k]))
    if max_dev > tol:
        print(f"{label}: NOT STATIONARY: max deviation "
              f"{100 * max_dev:.2f}% "
              f"({quantity}, block {k + 1}, "
              f"t in [{blocks.t_start[k]:.2f}, {blocks.t_end[k]:.2f}])")
        raise SystemExit(
            f"{label}: POD window is not stationary (max deviation "
            f"{100 * max_dev:.2f}% > tol {100 * tol:.2f}%); lengthen "
            "--end-time or lower --window-frac so the window lies on "
            "the settled limit cycle, drop or replace this member, or "
            "raise --stationarity-tol knowingly")
    print(f"{label}: stationary: max deviation {100 * max_dev:.2f}% "
          f"(<= tol {100 * tol:.2f}%)")
    return None


def cycle_columns(times, column, t0):
    """(amplitude, period, envelope) of one coefficient record.

    Amplitude and period are the oscillation metrics over the second
    half of the record (``t >= t0 + 0.5 * (t1 - t0)``); the envelope is
    the amplitude of the last quarter (``t >= t0 + 0.75 * (t1 - t0)``)
    divided by the amplitude of the third quarter (from the half time
    up to, not including, the three-quarter time).  All three are
    ``math.nan`` when a stretch does not oscillate.
    """
    times = np.asarray(times, dtype=np.float64)
    column = np.asarray(column, dtype=np.float64)
    t1 = float(times[-1])
    half = t0 + 0.5 * (t1 - t0)
    three_quarter = t0 + 0.75 * (t1 - t0)
    third = (times >= half) & (times < three_quarter)
    try:
        amp, period = oscillation_metrics(times[times >= half],
                                          column[times >= half])
        last_quarter = oscillation_metrics(
            times[times >= three_quarter],
            column[times >= three_quarter])[0]
        third_quarter = oscillation_metrics(times[third], column[third])[0]
    except ValueError:
        return math.nan, math.nan, math.nan
    return float(amp), float(period), float(last_quarter / third_quarter)


def metric_text(value, width, spec):
    """Right-aligned column text of one comparison-table metric; a
    non-finite value (nan or inf) prints as plain ``nan`` without a
    sign, in the same column width."""
    if math.isfinite(value):
        return format(value, spec).rjust(width)
    return "nan".rjust(width)


def run_re_parametrized(args, res):
    """--re-sweep flow (Re-parametrized ROM, the Phase 6.4 registered
    item): one windowed FOM collection per sweep Re feeds ONE joint fit
    with the kinematic viscosity nu = 1/Re as the known parameter (the
    ``parameter_mu`` hook maps it to the dynamic viscosity mu = rho*nu;
    the parameter joins the joint quadratic design, so the fitted
    operators interpolate across the sweep).  Every sweep member and
    the target run first pass the check_stationarity guard (six-block
    Cl amplitude / Cd mean / period comparison against the last block;
    a deviation beyond --stationarity-tol ends the program before any
    fit).  The
    online ROM advances at the held-out --re-target through
    ``parameter_fn`` (a constant viscosity), seeded from the target
    run's first window snapshot, and is compared against that run's
    snapshots and force-coefficient metrics (the variant table gains
    the amp% / period% / envelope columns of cycle_columns on the a_1
    records; nan when a stretch does not oscillate) - diagnostics
    only, no
    physical assertions (same evidence protocol as the fixed-Re
    variants).  Outputs: the coefficient / error and Strouhal-spectrum
    curves as CSV, and with --frames the reconstruction frames."""
    rho = 1.0
    dt_rom = args.dt if args.dt_rom is None else args.dt_rom

    # -- offline: windowed snapshots per sweep Re, one union basis -----
    mesh = bc_u = bc_v = bc_p = None
    parts_u, parts_v, nu_parts = [], [], []
    for re in res:
        run_mesh, collector, run_history, run_bc = fom_run(re, args)
        if mesh is None:
            mesh, (bc_u, bc_v, bc_p) = run_mesh, run_bc
        first = window_start(len(collector), args.window_frac)
        print(f"Re = {re:g}: collected {len(collector)} snapshots, "
              f"window t in [{collector.times[first]:.2f}, "
              f"{collector.times[-1]:.2f}] "
              f"({len(collector) - first} windowed)")
        check_stationarity(f"Re = {re:g}", run_history,
                           collector.times[first], args.stationarity_tol)
        parts_u.append(collector.u[first:])
        parts_v.append(collector.v[first:])
        nu_parts.append(np.full(len(collector) - first, rho / re))
    snap_u = np.vstack(parts_u)
    snap_v = np.vstack(parts_v)
    nu_rows = np.concatenate(nu_parts)

    pod_u_full = pod_decompose(snap_u)
    pod_v_full = pod_decompose(snap_v)
    pod_u = pod_u_full.truncated(args.rank)
    pod_v = pod_v_full.truncated(args.rank)
    print(f"union POD rank r = {pod_u.modes.shape[0]} over "
          f"{snap_u.shape[0]} windowed snapshots (u reconstruction "
          f"error "
          f"{pod_u_full.reconstruction_error(pod_u.modes.shape[0]):.3e})")

    a_u_snap = pod_u.project(snap_u)
    a_v_snap = pod_v.project(snap_v)
    rng = np.random.default_rng(1)
    au, av, ap = make_fit_samples(a_u_snap, a_v_snap, parameter=nu_rows,
                                  rng=rng)
    # The parameter IS the viscosity, so the consumption hook is the
    # identity on the sampled value; the top-level mu of the fit
    # functions only pins the mu-independent G-source block.
    p_cfg = make_piso_config(args.dt).pressure_solver_config
    p_proj = projected_pressure_snapshots(
        mesh, rho / res[0], rho, pod_u, pod_v, bc_u, bc_v, bc_p,
        fvm.ConvectionScheme.Central, a_u_snap, a_v_snap, dt_rom,
        solver_config=p_cfg, parameter_samples=nu_rows,
        parameter_mu=float)
    pod_pp = pod_decompose(p_proj)
    rank_p = min(args.pressure_rank, pod_pp.modes.shape[0])
    fit = fit_reduced_operators(
        mesh, rho / res[0], rho, pod_u, pod_v, bc_u, bc_v,
        fvm.ConvectionScheme.Central, au, av,
        pressure_basis=(pod_pp.modes[:rank_p], pod_pp.mean),
        parameter_samples=ap, parameter_mu=float, rng=rng)
    field_fit = fit_rhie_chow_fields(
        mesh, rho / res[0], rho, pod_u, pod_v, bc_u, bc_v,
        fvm.ConvectionScheme.Central, au, av,
        parameter_samples=ap, parameter_mu=float, rng=rng)
    print(f"parameterized fit: r_p = {rank_p} (cumulative energy "
          f"{pod_pp.cumulative_energy[rank_p - 1]:.6f}), quadratic "
          f"holdout {fit.holdout_residual:.2e}, Rhie-Chow field holdout "
          f"{field_fit.holdout_residual:.2e}")

    # -- online: advance at the held-out target Re ---------------------
    _, target, target_history, _ = fom_run(args.re_target, args)
    t_first = window_start(len(target), args.window_frac)
    t0 = target.times[t_first]
    check_stationarity(f"target Re = {args.re_target:g}", target_history,
                       t0, args.stationarity_tol)
    nu_target = rho / args.re_target
    target_u = target.u
    target_v = target.v
    initial = fvm.VectorField(mesh, "rom_initial")
    initial.u.to_numpy()[:] = target_u[t_first]
    initial.v.to_numpy()[:] = target_v[t_first]
    # The tag names the variant's curve CSV columns and --frames prefix.
    roms = [("re-param M1", "m1",
             ReducedPressureRom(fit, field_fit, mesh, rho, bc_u, bc_v,
                                bc_p, dt_rom, solver_config=p_cfg,
                                parameter_fn=lambda t: nu_target))]
    if args.reduced_pressure:
        roms.append(("re-param M2", "m2",
                     ReducedPressureRom(fit, field_fit, mesh, rho,
                                        bc_u, bc_v, bc_p, dt_rom,
                                        solver_config=p_cfg,
                                        reduced_solve=True,
                                        parameter_fn=lambda t: nu_target)))
    for _, _, rom_obj in roms:
        rom_obj.set_state_from_fields(initial)
    n_steps = round((target.times[-1] - t0) / dt_rom)

    hists = []
    for name, tag, rom_obj in roms:
        tic = time.perf_counter() if args.timing else None
        rec_times, a_u_hist, a_v_hist = rom_obj.advance(
            t0, dt_rom, n_steps, record_every=1)
        if args.timing:
            print(f"timing ROM {name:<11}: "
                  f"{(time.perf_counter() - tic) / n_steps * 1000.0:7.1f} "
                  f"ms/step ({n_steps} steps)")
        hists.append((name, tag, rec_times, a_u_hist, a_v_hist))
    rec_times = hists[0][2]
    print(f"target Re = {args.re_target:g}: ROM advanced {n_steps} RK4 "
          f"steps of dt = {dt_rom} (t in [{t0:.2f}, "
          f"{rec_times[-1]:.2f}])")

    # Diagnostics against the target run (same protocol as the fixed-Re
    # variants: St from the a_1 oscillation, err|FOM meaned over the
    # last 20% of the record against the nearest target snapshot).  The
    # collector stacks its snapshots on every field access, so the
    # stacked target fields are taken out once here.
    snap_dt = args.dt * args.snap_every
    tail0 = int(0.8 * rec_times.size)
    t_fom = target.times[t_first:]

    def nearest_snapshot(row):
        """Target snapshot nearest to ROM record row ``row``."""
        return min(t_first + round((rec_times[row] - t0) / snap_dt),
                   len(target) - 1)

    def state_error(a_u_row, a_v_row, idx):
        """Relative L2 velocity error of a reconstructed ROM state
        against target snapshot ``idx``."""
        return relative_velocity_error(
            pod_u.mean + a_u_row @ pod_u.modes,
            pod_v.mean + a_v_row @ pod_v.modes,
            target_u[idx], target_v[idx])

    series = {}
    for _, tag, _, a_u_hist, a_v_hist in hists:
        series[tag] = [
            state_error(a_u_hist[row], a_v_hist[row],
                        nearest_snapshot(row))
            for row in range(rec_times.size)]

    try:
        st, cd_mean, cl_amp, peaks = periodic_metrics(target_history)
        print(f"target FOM St = {st:.4f} (Cd_mean={cd_mean:.4f}, "
              f"Cl_amp={cl_amp:.4f}, {peaks} Cl peaks)")
    except RuntimeError as exc:
        print(f"target FOM St: not established ({exc})")
    # Variant table: the FOM projection of the target snapshots is the
    # reference row (amp% / period% are relative to it); the ROM rows
    # add the amplitude ratio, the signed period deviation and the
    # late/early amplitude envelope of cycle_columns on the a_1 records
    # (nan when a stretch does not oscillate).
    fom_a_u = pod_u.project(target_u[t_first:])
    fom_a_v = pod_v.project(target_v[t_first:])
    fom_amp, fom_period, fom_env = cycle_columns(t_fom, fom_a_u[:, 0], t0)
    print(f"{'variant':>12} {'St(a1 FFT)':>12} {'std(a1)':>12} "
          f"{'err|FOM(tail)':>14} {'amp%':>8} {'period%':>9} "
          f"{'envelope':>9}")
    print(f"{'FOM proj.':>12} "
          f"{coefficient_strouhal(t_fom, fom_a_u[:, 0]):12.4f} "
          f"{np.std(fom_a_u[:, 0]):12.3e} "
          f"{'-':>14} {100.0:8.1f} {0.0:+9.2f} "
          f"{metric_text(fom_env, 9, '.3f')}")
    for name, tag, _, a_u_hist, a_v_hist in hists:
        amp_rom, period_rom, env_rom = cycle_columns(
            rec_times, a_u_hist[:, 0], t0)
        print(f"{name:>12} "
              f"{coefficient_strouhal(rec_times, a_u_hist[:, 0]):12.4f} "
              f"{np.std(a_u_hist[:, 0]):12.3e} "
              f"{float(np.mean(series[tag][tail0:])):14.4f} "
              f"{metric_text(100 * amp_rom / fom_amp, 8, '.1f')} "
              f"{metric_text(100 * (period_rom / fom_period - 1), 9, '+.2f')} "
              f"{metric_text(env_rom, 9, '.3f')}"
              f"   (mean over the last 20%, vs nearest FOM snapshot)")
    if len(hists) == 2:
        rel_u = (np.linalg.norm(hists[1][3] - hists[0][3])
                 / np.linalg.norm(hists[0][3]))
        rel_v = (np.linalg.norm(hists[1][4] - hists[0][4])
                 / np.linalg.norm(hists[0][4]))
        print(f"M2 vs M1 trajectory rel dev: u {rel_u:.3e}, "
              f"v {rel_v:.3e}")

    # Curve CSVs at the snapshot cadence, ROM and FOM on one time column:
    # row m <-> target snapshot t_first + m.  m = 0 is the seed state
    # (the projected seed snapshot, the same for every variant); the
    # other rows take the recorded ROM row nearest to the snapshot time.
    n_fom = t_fom.size
    rows = snapshot_rows(n_fom, snap_dt, dt_rom, n_steps)
    columns = {"t": t_fom}
    for comp, fom_a in (("u", fom_a_u), ("v", fom_a_v)):
        for k in range(fom_a.shape[1]):
            columns[f"fom_{comp}{k + 1:02d}"] = fom_a[:, k]
    for _, tag, _, a_u_hist, a_v_hist in hists:
        for comp, a_hist, fom_a in (("u", a_u_hist, fom_a_u),
                                    ("v", a_v_hist, fom_a_v)):
            a_snap = np.vstack((fom_a[0], a_hist[rows]))
            for k in range(a_hist.shape[1]):
                columns[f"{tag}_{comp}{k + 1:02d}"] = a_snap[:, k]
        columns[f"{tag}_err"] = np.concatenate(
            ([state_error(fom_a_u[0], fom_a_v[0], t_first)],
             np.asarray(series[tag])[rows]))
    stem = (f"reparam_sweep{'-'.join(f'{re:g}' for re in res)}"
            f"_target{args.re_target:g}")
    write_csv(CASE_DIR, f"{stem}.csv", columns)

    # Strouhal spectrum of the mean-removed first coefficients on the
    # snapshot times after the seed row (an exact decimation of the ROM
    # record when dt_rom divides snap_dt, with the bins of the full-rate
    # St printed above); the amplitudes are |rfft| / N so ROM and FOM
    # are comparable.
    def amplitude(a_column):
        signal = np.asarray(a_column, dtype=np.float64)
        return np.abs(np.fft.rfft(signal - signal.mean())) / signal.size

    if n_fom > 2:
        spectrum = {"st": np.fft.rfftfreq(n_fom - 1, d=snap_dt)
                    * DIAMETER / U_INF,
                    "fom_u01": amplitude(fom_a_u[1:, 0]),
                    "fom_v01": amplitude(fom_a_v[1:, 0])}
        for _, tag, _, _, _ in hists:
            spectrum[f"{tag}_u01"] = amplitude(columns[f"{tag}_u01"][1:])
            spectrum[f"{tag}_v01"] = amplitude(columns[f"{tag}_v01"][1:])
        write_csv(CASE_DIR, f"{stem}.spectrum.csv", spectrum)

    if args.frames > 0:
        # ROM reconstructions at recorded rows plus the matching target
        # snapshots (same times), as in the single-Re frame block, under
        # a reparam_ prefix so the two flows never overwrite each other.
        stride = max(1, len(rec_times) // args.frames)
        frame_velocity = fvm.VectorField(mesh, "rom_frame")
        fom_velocity = fvm.VectorField(mesh, "fom_frame")
        frame_roms = [rom + hist[3:] for rom, hist in zip(roms, hists)]
        for row in list(range(0, len(rec_times), stride))[:args.frames]:
            for _, tag, rom_obj, a_u_hist, a_v_hist in frame_roms:
                rom_obj.a_u = a_u_hist[row].copy()
                rom_obj.a_v = a_v_hist[row].copy()
                frame_u, frame_v = rom_obj.reconstruct_arrays()
                frame_velocity.u.to_numpy()[:] = frame_u
                frame_velocity.v.to_numpy()[:] = frame_v
                write_results(mesh, frame_velocity, None, CASE_DIR,
                              f"reparam_rom_{tag}_{row:04d}.vtu",
                              scalars={},
                              vectors={"velocity": frame_velocity})
            idx = nearest_snapshot(row)
            fom_velocity.u.to_numpy()[:] = target_u[idx]
            fom_velocity.v.to_numpy()[:] = target_v[idx]
            write_results(mesh, fom_velocity, None, CASE_DIR,
                          f"reparam_fom_{row:04d}.vtu", scalars={},
                          vectors={"velocity": fom_velocity})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=sorted(GRIDS), default="coarse")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--end-time", type=float, default=250.0)
    parser.add_argument("--re", type=float, default=None,
                        help="single-Re flow Reynolds number (default "
                             f"{RE}); rejected with --re-sweep")
    parser.add_argument("--snap-every", type=int, default=5)
    parser.add_argument("--window-frac", type=float, default=0.6)
    parser.add_argument("--rank", type=int, default=None,
                        help="velocity POD rank r (default 16; the "
                             "--re-sweep flow defaults to 32 - on the "
                             "stationary two-member basis the "
                             "target-Re amplitude is 94.4%% / 97.2%% / "
                             "97.9%% and err|FOM 0.1208 / 0.0681 / "
                             "0.0438 at r = 16 / 24 / 32, measured "
                             "2026-12-03)")
    parser.add_argument("--stationarity-tol", type=float, default=0.02,
                        help="--re-sweep flow: reject a run whose POD "
                             "window is not stationary, i.e. one of the "
                             "six per-block Cl amplitude / Cd mean / "
                             "period values deviates from the last "
                             "block's by more than this relative "
                             "tolerance; 0 disables the check")
    parser.add_argument("--fom-cache", action="store_true",
                        help="--re-sweep flow: store each Reynolds "
                             "number's FOM collection (snapshots + "
                             "force-coefficient history) once under "
                             "output/<case>/fom_cache/ and reload it on "
                             "later runs with the same Re, grid, dt, "
                             "end time and snapshot stride")
    parser.add_argument("--dt-rom", type=float, default=None,
                        help="ROM RK4 step (default: the FOM dt)")
    parser.add_argument("--projection", action="store_true",
                        help="also integrate a per-stage FOM pressure "
                             "projection ROM (Phase 6.4) on the same "
                             "windowed basis and print the comparison "
                             "(diagnostics only)")
    parser.add_argument("--precomputed", action="store_true",
                        help="also integrate the offline-precomputed ROM "
                             "(Phase 6.5b: fitted quadratic operators + "
                             "pressure closure, no per-stage FOM work) "
                             "and print the comparison")
    parser.add_argument("--pressure-rank", type=int, default=None,
                        help="pressure POD rank r_p of the precomputed "
                             "closure / pressure basis (default 16; the "
                             "--re-sweep flow defaults to 32 - a "
                             "three-attractor pressure manifold leaves "
                             "r_p = 16 at 0.990 energy and the "
                             "interpolated advance diverges near t = 120, "
                             "measured 2026-11-23)")
    parser.add_argument("--pressure-basis", action="store_true",
                        help="also integrate the Phase 6.5c M1 ROM: "
                             "precomputed quadratic operators + a "
                             "per-stage full pressure solve on "
                             "offline-fitted Rhie-Chow fields (pressure "
                             "applied through a projection-solution "
                             "basis)")
    parser.add_argument("--reduced-pressure", action="store_true",
                        help="also integrate the Phase 6.5c M2 twin of "
                             "--pressure-basis: the per-stage pressure "
                             "equation is exported and solved as its "
                             "Galerkin projection onto the pressure basis "
                             "(dense r_p x r_p, no sparse solve; requires "
                             "--pressure-basis)")
    parser.add_argument("--timing", action="store_true",
                        help="print per-step wall-clock costs of the FOM "
                             "snapshot collection and of each ROM "
                             "variant's advance")
    parser.add_argument("--frames", type=int, default=0,
                        help="write the first N ROM reconstruction frames "
                             "(both variants with --projection; the "
                             "--re-sweep flow writes its M1 / M2 variants "
                             "under a reparam_ prefix) plus the FOM "
                             "snapshots at the same times as .vtu "
                             "(0 disables; ignored with --test)")
    parser.add_argument("--re-sweep", type=str, default=None,
                        help="Re-parametrized ROM flow (the Phase 6.4 "
                             "registered item): comma-separated Reynolds "
                             "numbers whose windowed snapshots feed ONE "
                             "joint fit (the viscosity nu = 1/Re is the "
                             "known parameter, consumed per sample row); "
                             "requires --re-target, implies the M1 "
                             "pressure-basis machinery")
    parser.add_argument("--re-target", type=float, default=None,
                        help="held-out Reynolds number of the --re-sweep "
                             "flow: a fresh FOM run provides the initial "
                             "state and the err|FOM / St reference")
    parser.add_argument("--test", action="store_true",
                        help="run the short machine-level configuration "
                             "(coarse, dt=0.01, T=20, rank 8); "
                             "asserts contract invariants only")
    args = parser.parse_args()
    if args.pressure_rank is None:
        # 16 saturates a single-attractor pressure manifold; the sweep
        # family (three attractors) needs 32 (see --pressure-rank).
        args.pressure_rank = 32 if args.re_sweep else 16
    if args.rank is None:
        # 16 saturates a single-attractor basis; the sweep family needs 32
        # (see --rank).
        args.rank = 32 if args.re_sweep else 16
    if args.rank < 1:
        parser.error("--rank must be >= 1")
    if not 0.0 <= args.stationarity_tol < 1.0:
        parser.error("--stationarity-tol must be in [0, 1)")
    if not 0.0 < args.window_frac <= 1.0:
        parser.error("--window-frac must be in (0, 1]")
    if args.fom_cache and not args.re_sweep:
        parser.error("--fom-cache is a --re-sweep flow option")
    if args.reduced_pressure and not args.pressure_basis \
            and not args.re_sweep:
        parser.error("--reduced-pressure requires --pressure-basis "
                     "(it reuses that variant's fitted operators)")
    if args.re_sweep:
        try:
            res = [float(tok) for tok in args.re_sweep.split(",")]
        except ValueError:
            parser.error("--re-sweep must be a comma-separated list of "
                         "Reynolds numbers")
        if args.re_target is None:
            parser.error("--re-sweep needs --re-target (the held-out "
                         "reference Reynolds number)")
        if args.re_target <= 0.0:
            parser.error("--re-target must be positive")
        if len(res) < 2 or any(re <= 0.0 for re in res) \
                or len(set(res)) != len(res):
            parser.error("--re-sweep needs >= 2 distinct positive "
                         "Reynolds numbers")
        if args.re_target in res:
            parser.error("--re-target must be held out from --re-sweep")
        if args.re is not None:
            parser.error("--re is the single-Re flow's Reynolds number "
                         "(the sweep flow takes its Reynolds numbers "
                         "from --re-sweep)")
        if args.test:
            parser.error("--test is not supported with --re-sweep (the "
                         "shedding limit cycle needs the full horizon)")
        if args.projection or args.precomputed or args.pressure_basis:
            parser.error("--projection/--precomputed/--pressure-basis "
                         "are single-Re variants (the sweep flow always "
                         "builds its own pressure-basis fit)")
        return run_re_parametrized(args, res)

    args.re = RE if args.re is None else args.re
    end_time = 20.0 if args.test else args.end_time
    rank = 8 if args.test else args.rank
    dt_rom = args.dt if args.dt_rom is None else args.dt_rom

    fom_steps = round(end_time / args.dt)
    tic = time.perf_counter() if args.timing else None
    mesh, collector, history, (bc_u, bc_v, bc_p) = run(
        args.re, args.grid, args.dt, end_time, args.snap_every,
        sample=FOM_SAMPLE)
    if args.timing:
        print(f"timing FOM collection  : "
              f"{(time.perf_counter() - tic) / fom_steps * 1000.0:7.1f} "
              f"ms/step ({fom_steps} steps, mesh/BC setup included)")
    print(f"collected {len(collector)} snapshots of "
          f"{mesh.cell_count()} cells (snap-every {args.snap_every})")
    # stacked once: collection has finished, stacked arrays are read-only
    snap_u = collector.u
    snap_v = collector.v

    first = window_start(len(collector), args.window_frac)
    times = collector.times
    window_len = len(collector) - first
    print(f"periodic window: t in [{times[first]:.2f}, "
          f"{times[-1]:.2f}] ({window_len} snapshots)")

    pod_u_full = pod_decompose(snap_u[first:])
    pod_v_full = pod_decompose(snap_v[first:])
    pod_u = pod_u_full.truncated(rank)
    pod_v = pod_v_full.truncated(rank)
    print(f"windowed POD rank r = {pod_u.modes.shape[0]} of "
          f"{pod_u_full.modes.shape[0]} (u reconstruction error "
          f"{pod_u_full.reconstruction_error(pod_u.modes.shape[0]):.3e})")

    # ROM from the window start: initial state = the first window
    # snapshot; static BCs, so no bc_refresh.
    rom = GalerkinRom(mesh, 1.0 / args.re, 1.0, pod_u, pod_v,
                      bc_u, bc_v, fvm.ConvectionScheme.Central)
    initial = fvm.VectorField(mesh, "rom_initial")
    initial.u.to_numpy()[:] = snap_u[first]
    initial.v.to_numpy()[:] = snap_v[first]
    rom.set_state_from_fields(initial)

    # Optional projective twin (Phase 6.4, revised D1): same windowed
    # basis and initial state, but every RK4 stage first runs one FOM
    # pressure projection (case pressure BCs and the FOM pressure solver
    # precision; the pressure outflow patch is Dirichlet, so the
    # pressure equation takes its well-posed path).  The projection uses
    # the transient diagonal (projection_dt = the ROM stage dt): the
    # steady Central operator is indefinite on this mesh at Re = 100
    # (Pe >> 2; 60/4224 cells with a_P <= 0, min -0.0303, d min -671,
    # CG/BiCGSTAB both fail to converge) while the FOM is immune through
    # its transient rho*V/dt diagonal (min +0.1997) - see
    # .agents/notes/phase6-4-g3.md for the measurements.
    rom_projective = None
    if args.projection:
        rom_projective = GalerkinRom(
            mesh, 1.0 / args.re, 1.0, pod_u, pod_v, bc_u, bc_v,
            fvm.ConvectionScheme.Central, pressure_projection=True,
            pressure_solver_config=make_piso_config(
                args.dt).pressure_solver_config,
            bc_p=bc_p, projection_dt=dt_rom)
        rom_projective.set_state_from_fields(initial)

    # Optional precomputed twin (Phase 6.5b): the quadratic operators are
    # sampled offline on the same windowed basis (zero-pressure GalerkinRom
    # rhs at snapshot coefficients + perturbations); the pressure closure
    # is fitted from the paired windowed velocity/pressure snapshots.  The
    # online advance is pure numpy - no per-stage FOM calls.
    rom_precomputed = None
    if args.precomputed:
        rng = np.random.default_rng(0)
        au_samples, av_samples = make_fit_samples(
            pod_u.project(snap_u[first:]),
            pod_v.project(snap_v[first:]), rng=rng)
        snap_p = collector.p
        fit = fit_reduced_operators(
            mesh, 1.0 / args.re, 1.0, pod_u, pod_v, bc_u, bc_v,
            fvm.ConvectionScheme.Central, au_samples, av_samples,
            velocity_snapshots=(snap_u[first:], snap_v[first:]),
            pressure_snapshots=snap_p[first:],
            pressure_rank=args.pressure_rank, rng=rng)
        rom_precomputed = PrecomputedGalerkinRom(fit)
        rom_precomputed.set_state_from_fields(initial)
        print(f"precomputed fit: r_p = {fit.rank_pressure} "
              f"(cumulative energy {fit.pressure_cumulative_energy:.6f}), "
              f"quadratic holdout residual {fit.holdout_residual:.2e}, "
              f"closure train residual {fit.closure_train_residual:.2e}")

    # Optional pressure-basis twin (Phase 6.5c M1): precomputed quadratic
    # operators + per-stage FULL pressure solve on offline-fitted
    # Rhie-Chow fields (transient diagonal dt_p = dt_rom, the projection
    # twin's configuration); the solved pressure acts through a basis
    # built from projection-solution pressures (FOM pressure snapshots
    # measurably do not span them).
    rom_pressure_basis = None
    if args.pressure_basis:
        rng = np.random.default_rng(1)
        au_samples, av_samples = make_fit_samples(
            pod_u.project(snap_u[first:]),
            pod_v.project(snap_v[first:]), rng=rng)
        p_cfg = make_piso_config(args.dt).pressure_solver_config
        p_proj = projected_pressure_snapshots(
            mesh, 1.0 / args.re, 1.0, pod_u, pod_v, bc_u, bc_v, bc_p,
            fvm.ConvectionScheme.Central,
            pod_u.project(snap_u[first:]),
            pod_v.project(snap_v[first:]), dt_rom,
            solver_config=p_cfg)
        pod_pp = pod_decompose(p_proj)
        rank_pb = min(args.pressure_rank, pod_pp.modes.shape[0])
        fit_pb = fit_reduced_operators(
            mesh, 1.0 / args.re, 1.0, pod_u, pod_v, bc_u, bc_v,
            fvm.ConvectionScheme.Central, au_samples, av_samples,
            pressure_basis=(pod_pp.modes[:rank_pb], pod_pp.mean), rng=rng)
        field_fit = fit_rhie_chow_fields(
            mesh, 1.0 / args.re, 1.0, pod_u, pod_v, bc_u, bc_v,
            fvm.ConvectionScheme.Central, au_samples, av_samples, rng=rng)
        rom_pressure_basis = ReducedPressureRom(
            fit_pb, field_fit, mesh, 1.0, bc_u, bc_v, bc_p, dt_rom,
            solver_config=p_cfg)
        rom_pressure_basis.set_state_from_fields(initial)
        print(f"pressure-basis fit: r_p = {rank_pb} "
              f"(cumulative energy "
              f"{pod_pp.cumulative_energy[rank_pb - 1]:.6f}), "
              f"quadratic holdout {fit_pb.holdout_residual:.2e}, "
              f"Rhie-Chow field holdout "
              f"{field_fit.holdout_residual:.2e}")

    # Optional reduced-solve twin (Phase 6.5c M2): the same pressure-basis
    # fit, but the per-stage pressure equation is exported uneliminated and
    # solved as its Galerkin projection onto the pressure basis
    # (A_r = Psi A_p Psi^T, dense r_p x r_p) - the M1 mechanism with the
    # sparse solve replaced by the reduced one.
    rom_pressure_reduced = None
    if args.reduced_pressure:
        rom_pressure_reduced = ReducedPressureRom(
            fit_pb, field_fit, mesh, 1.0, bc_u, bc_v, bc_p, dt_rom,
            solver_config=p_cfg, reduced_solve=True)
        rom_pressure_reduced.set_state_from_fields(initial)

    t0 = times[first]
    duration = times[-1] - t0
    n_steps = round(duration / dt_rom)

    def timed_advance(label, rom_obj):
        if not args.timing:
            return rom_obj.advance(t0, dt_rom, n_steps, record_every=1)
        tic = time.perf_counter()
        hist = rom_obj.advance(t0, dt_rom, n_steps, record_every=1)
        print(f"timing ROM {label:<11}: "
              f"{(time.perf_counter() - tic) / n_steps * 1000.0:7.1f} "
              f"ms/step ({n_steps} steps)")
        return hist

    hist = timed_advance("zero-pressure", rom)
    rec_times, a_u_hist, a_v_hist = hist
    a_up_hist = a_vp_hist = None
    if rom_projective is not None:
        _, a_up_hist, a_vp_hist = timed_advance("projection",
                                                rom_projective)
    a_pc_u_hist = a_pc_v_hist = None
    if rom_precomputed is not None:
        _, a_pc_u_hist, a_pc_v_hist = timed_advance("precomputed",
                                                    rom_precomputed)
    a_pb_u_hist = a_pb_v_hist = None
    if rom_pressure_basis is not None:
        _, a_pb_u_hist, a_pb_v_hist = timed_advance("pressure-basis",
                                                    rom_pressure_basis)
    a_pr_u_hist = a_pr_v_hist = None
    if rom_pressure_reduced is not None:
        _, a_pr_u_hist, a_pr_v_hist = timed_advance("pressure-reduced",
                                                    rom_pressure_reduced)
    print(f"ROM advanced {n_steps} RK4 steps of dt = {dt_rom} "
          f"(t in [{t0:.2f}, {rec_times[-1]:.2f}])")

    # Diagnostics: ROM St from the a_1/a_2 oscillation, FOM St from
    # the force-coefficient history, literature band for context.
    st_a1 = coefficient_strouhal(rec_times, a_u_hist[:, 0])
    st_a2 = coefficient_strouhal(rec_times, a_v_hist[:, 0])
    print(f"ROM St (a_1 FFT) = {st_a1:.4f}   ROM St (a_2 FFT) = "
          f"{st_a2:.4f}   (literature Re=100 band "
          f"{LITERATURE_ST[0]:.3f}-{LITERATURE_ST[1]:.3f}, "
          f"diagnostic only)")
    try:
        st, cd_mean, cl_amp, peaks = periodic_metrics(history)
        print(f"FOM St = {st:.4f} (Cd_mean={cd_mean:.4f}, "
              f"Cl_amp={cl_amp:.4f}, {peaks} Cl peaks)")
    except RuntimeError as exc:
        print(f"FOM St: not established ({exc})")
    # Coefficient-boundedness drift diagnostic (no assertion).
    span = (float(np.abs(a_u_hist).max()), float(np.abs(a_v_hist).max()))
    print(f"coefficient envelope max|a_u| = {span[0]:.3e}, "
          f"max|a_v| = {span[1]:.3e} (limit-cycle preservation is NOT "
          f"guaranteed for a velocity-only ROM)")

    twins = []
    if rom_projective is not None:
        twins.append(("projective", a_up_hist, a_vp_hist))
    if rom_precomputed is not None:
        twins.append(("precomputed", a_pc_u_hist, a_pc_v_hist))
    if rom_pressure_basis is not None:
        twins.append(("pressure-basis", a_pb_u_hist, a_pb_v_hist))
    if rom_pressure_reduced is not None:
        twins.append(("pressure-reduced", a_pr_u_hist, a_pr_v_hist))
    if twins:
        # Variant comparison (diagnostics only; the std rows are the
        # persistent-amplitude metric behind the documented limit-cycle
        # collapse, err|FOM is the mean relative L2 velocity error
        # against the nearest FOM snapshot over the last 20% of the
        # record).
        snap_dt = args.dt * args.snap_every
        tail0 = int(0.8 * rec_times.size)

        def tail_err(a_uh, a_vh):
            errs = []
            for row in range(tail0, rec_times.size):
                idx = min(first + round((rec_times[row] - t0) / snap_dt),
                          len(collector) - 1)
                errs.append(relative_velocity_error(
                    pod_u.mean + a_uh[row] @ pod_u.modes,
                    pod_v.mean + a_vh[row] @ pod_v.modes,
                    snap_u[idx], snap_v[idx]))
            return float(np.mean(errs))

        print("ROM variant comparison (no physical assertions):")
        print(f"{'':>14} {'zero':>12} "
              + " ".join(f"{name:>12}" for name, _, _ in twins))
        print(f"{'St(a1 FFT)':>14} {st_a1:12.4f} "
              + " ".join(f"{coefficient_strouhal(rec_times, hu[:, 0]):12.4f}"
                         for _, hu, _ in twins))
        print(f"{'St(a2 FFT)':>14} {st_a2:12.4f} "
              + " ".join(f"{coefficient_strouhal(rec_times, hv[:, 0]):12.4f}"
                         for _, _, hv in twins))
        print(f"{'std(a1)':>14} {np.std(a_u_hist[:, 0]):12.3e} "
              + " ".join(f"{np.std(hu[:, 0]):12.3e}" for _, hu, _ in twins))
        print(f"{'std(a2)':>14} {np.std(a_v_hist[:, 0]):12.3e} "
              + " ".join(f"{np.std(hv[:, 0]):12.3e}" for _, _, hv in twins))
        print(f"{'err|FOM(1)':>14} {tail_err(a_u_hist, a_v_hist):12.4f} "
              + " ".join(f"{tail_err(hu, hv):12.4f}" for _, hu, hv in twins)
              + "   (mean over the last 20% of the record, vs nearest "
              "FOM snapshot)")
        if rom_projective is not None:
            print(f"projective last-stage projection (imb, du, dv, dp): "
                  f"{rom_projective.last_projection}")
    if rom_pressure_basis is not None and rom_pressure_reduced is not None:
        # D9 gate: the reduced solve must track the M1 full solve's
        # trajectory (relative history deviation; the gap is the pressure
        # POD truncation of the projection solutions).
        rel_u = (np.linalg.norm(a_pr_u_hist - a_pb_u_hist)
                 / np.linalg.norm(a_pb_u_hist))
        rel_v = (np.linalg.norm(a_pr_v_hist - a_pb_v_hist)
                 / np.linalg.norm(a_pb_v_hist))
        print(f"M2 vs M1 trajectory rel dev: u {rel_u:.3e}, v {rel_v:.3e} "
              f"(gate 1e-3)")

    if args.frames > 0 and not args.test:
        # ROM reconstructions at recorded rows plus the matching FOM
        # snapshots (same times) for side-by-side comparison.  The FOM
        # snapshot is shared between the variants; each ROM writes its
        # own frame series (rom_recon = zero-pressure, rom_projective =
        # the projection twin, --projection only).
        snap_dt = args.dt * args.snap_every
        stride = max(1, len(rec_times) // args.frames)
        frame_velocity = fvm.VectorField(mesh, "rom_frame")
        fom_velocity = fvm.VectorField(mesh, "fom_frame")
        frame_roms = [("rom_recon", rom, a_u_hist, a_v_hist)]
        if rom_projective is not None:
            frame_roms.append(("rom_projective", rom_projective,
                               a_up_hist, a_vp_hist))
        for row in list(range(0, len(rec_times), stride))[:args.frames]:
            for name, frame_rom, au_hist, av_hist in frame_roms:
                frame_rom.a_u = au_hist[row].copy()
                frame_rom.a_v = av_hist[row].copy()
                frame_rom.write_state(frame_velocity)
                write_results(mesh, frame_velocity, None, CASE_DIR,
                              f"{name}_{row:04d}.vtu", scalars={},
                              vectors={"velocity": frame_velocity})
            idx = min(first + round((rec_times[row] - t0) / snap_dt),
                      len(collector) - 1)
            fom_velocity.u.to_numpy()[:] = snap_u[idx]
            fom_velocity.v.to_numpy()[:] = snap_v[idx]
            write_results(mesh, fom_velocity, None, CASE_DIR,
                          f"fom_snap_{row:04d}.vtu", scalars={},
                          vectors={"velocity": fom_velocity})

    if args.test:
        # Machine-level assertions only: the advance completed, all
        # recorded coefficients are finite, and the projection onto the
        # row-orthonormal basis is idempotent (project of a
        # reconstruction reproduces the coefficients exactly).
        checks = {}
        detail = []
        checks["advance_completed"] = (
            rec_times.size == n_steps
            and abs(rec_times[-1] - (t0 + n_steps * dt_rom)) < 1e-9)
        checks["coefficients_finite"] = bool(
            np.isfinite(a_u_hist).all() and np.isfinite(a_v_hist).all())
        detail.append(f"steps={rec_times.size}, max|a_u|={span[0]:.3e}")
        if rom_projective is not None:
            # machine-level only: the projection-mode twin completed its
            # advance with finite coefficients (same record schedule).
            checks["projective_finite"] = bool(
                np.isfinite(a_up_hist).all() and np.isfinite(a_vp_hist).all())
        if rom_precomputed is not None:
            # machine-level only: same for the precomputed twin.
            checks["precomputed_finite"] = bool(
                np.isfinite(a_pc_u_hist).all()
                and np.isfinite(a_pc_v_hist).all())
        if rom_pressure_basis is not None:
            # machine-level only: same for the pressure-basis twin.
            checks["pressure_basis_finite"] = bool(
                np.isfinite(a_pb_u_hist).all()
                and np.isfinite(a_pb_v_hist).all())
        if rom_pressure_reduced is not None:
            # machine-level only: same for the reduced-solve twin.
            checks["pressure_reduced_finite"] = bool(
                np.isfinite(a_pr_u_hist).all()
                and np.isfinite(a_pr_v_hist).all())
        rom.write_state(initial)
        rom.set_state_from_fields(initial)
        np.testing.assert_allclose(rom.a_u, a_u_hist[-1], atol=1e-12)
        np.testing.assert_allclose(rom.a_v, a_v_hist[-1], atol=1e-12)
        checks["projection_roundtrip"] = True
        ok = all(checks.values())
        report_test(ok, f"({', '.join(detail)}, checks={checks})")


if __name__ == "__main__":
    main()
