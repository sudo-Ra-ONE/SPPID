import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import lax

jax.config.update("jax_enable_x64", True)

RESULTS_DIR = os.environ.get("SPPID_RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_convex_withWallClock"))
N_iter = int(os.environ.get("N_ITER", 30))        # closed-loop MPC steps (3 s)
N_LIST = [int(v) for v in os.environ.get("N_LIST", "1000,5000,10000,50000,100000,500000").split(",")]   # SPPID iterations
X_INIT = [0.4, 0.0]
CONV_LOG_EVERY = int(os.environ.get("CONV_LOG_EVERY", 1000))  
CONV_TOL = float(os.environ.get("CONV_TOL", 1e-6))            

N = 20
dt = 0.1
nx = 2
nu = 1
nz = (N + 1) * nx + N * nu
U0_IDX = (N + 1) * nx
g = 9.81
L = 1.0
m = 1.0
b = 0.1
Q = jnp.diag(jnp.array([10.0, 1.0]))
R = jnp.diag(jnp.array([0.1]))
P = Q * 50.0
u_max = 5.0
U_SUM_MAX = 100.0
DELTA_U_MAX = 10.0
M_EQ, M_IN = (N + 1) * nx, 4 * N + 1


def f_lin(x, u):          # linearised dynamics
    return jnp.array([x[1], (g / L) * x[0] - (b / (m * L ** 2)) * x[1] + u[0] / (m * L ** 2)])


def f_nonlin(x, u):       # plant dynamics
    return jnp.array([x[1], (g / L) * jnp.sin(x[0]) - (b / (m * L ** 2)) * x[1] + u[0] / (m * L ** 2)])


def rk4_step(f, x, u, h):
    k1 = f(x, u); k2 = f(x + 0.5 * h * k1, u); k3 = f(x + 0.5 * h * k2, u); k4 = f(x + h * k3, u)
    return x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def model_step(x, u):                 #  RK4 step of the linear ODE
    return rk4_step(f_lin, x, u, dt)


@jax.jit
def plant_step(x, u, substeps=10):    # simulated plant: nonlinear, RK4 with substeps
    h = dt / substeps
    return lax.fori_loop(0, substeps, lambda i, x: rk4_step(f_nonlin, x, u, h), x)

A_d = np.asarray(jax.jacobian(model_step, 0)(jnp.zeros(nx), jnp.zeros(nu)))
B_d = np.asarray(jax.jacobian(model_step, 1)(jnp.zeros(nx), jnp.zeros(nu)))

def unpack(z):
    return z[:(N + 1) * nx].reshape((N + 1, nx)), z[(N + 1) * nx:].reshape((N, nu))


def objective(z):
    xs, us = unpack(z)
    stage = jax.vmap(lambda x, u: x @ Q @ x + u @ R @ u)(xs[:-1], us)
    return jnp.sum(stage) + xs[-1] @ P @ xs[-1]


def eq_constraints(z, x_init):
    xs, us = unpack(z)
    dyn = jax.vmap(model_step)(xs[:-1], us)              
    return jnp.concatenate([xs[0] - x_init, (xs[1:] - dyn).ravel()])


def ineq_constraints(z, u_prev):                        
    _, us = unpack(z)
    u = us.ravel()
    du = jnp.concatenate([u_prev[None, :], us], axis=0)
    du = (du[1:] - du[:-1]).ravel()
    return jnp.concatenate([u_max - u, u + u_max, DELTA_U_MAX - du, du + DELTA_U_MAX,
                            jnp.array([U_SUM_MAX - jnp.sum(jnp.abs(u))])])

def f_fn(z, p): return objective(z)
def h_fn(z, p): return eq_constraints(z, p[0])
def g_fn(z, p): return -ineq_constraints(z, p[1])        

def make_params(x_init, u_prev):
    return (jnp.asarray(x_init, dtype=jnp.float64).reshape(nx),
            jnp.asarray(u_prev, dtype=jnp.float64).reshape(nu))


def shift_z(z):
    xs, us = unpack(z)
    return jnp.concatenate([jnp.concatenate([xs[1:], xs[-1:]]).ravel(),
                            jnp.concatenate([us[1:], us[-1:]]).ravel()])


def shift_nu(v):
    bb = v.reshape(N + 1, nx)
    return jnp.concatenate([bb[1:2], bb[2:], bb[-1:]]).ravel()


# DAQP Solution

SUM_IMPLIED = U_SUM_MAX >= N * u_max
NS = 0 if SUM_IMPLIED else N
NW = nz + NS
INF = 1e30                                             


def _build_daqp():
    H = np.zeros(NW)
    H[:N * nx] = np.tile(2 * np.diag(np.asarray(Q)), N)
    H[N * nx:(N + 1) * nx] = 2 * np.diag(np.asarray(P))
    H[U0_IDX:nz] = 2 * float(R[0, 0])
    Aeq = np.zeros((M_EQ, NW)); Aeq[:nx, :nx] = np.eye(nx)
    for k in range(N):
        r = nx * (k + 1)
        Aeq[r:r + nx, r:r + nx] = np.eye(nx)
        Aeq[r:r + nx, nx * k:nx * (k + 1)] = -A_d
        Aeq[r:r + nx, U0_IDX + k] = -B_d[:, 0]
    Au = np.zeros((2 * N, NW))
    Au[:N, U0_IDX:nz] = np.eye(N)                                 
    Au[N:, U0_IDX:nz] = np.eye(N) - np.eye(N, k=-1)                
    lo_u, up_u = np.full(2 * N, -u_max), np.full(2 * N, u_max)
    lo_u[N:], up_u[N:] = -DELTA_U_MAX, DELTA_U_MAX
    blocks, lo, up = [Aeq, Au], [np.zeros(M_EQ), lo_u], [np.zeros(M_EQ), up_u]
    if not SUM_IMPLIED:                                           
        As = np.zeros((2 * N + 1, NW))
        As[:N, U0_IDX:nz] = np.eye(N); As[N:2 * N, U0_IDX:nz] = -np.eye(N)
        As[:2 * N, nz:] = np.vstack([-np.eye(N), -np.eye(N)]); As[-1, nz:] = 1
        blocks.append(As); lo.append(np.full(2 * N + 1, -INF)); up.append(np.r_[np.zeros(2 * N), U_SUM_MAX])
    sense = np.zeros(M_EQ + sum(b.shape[0] for b in blocks[1:]), dtype=np.int32)
    sense[:M_EQ] = 5                                              
    return np.diag(H), np.zeros(NW), np.vstack(blocks), np.concatenate(lo), np.concatenate(up), sense


DAQP_H, DAQP_F, DAQP_A, DAQP_LO, DAQP_UP, DAQP_SENSE = _build_daqp()
DAQP_OPTS = dict(primal_tol=1e-10, dual_tol=1e-12) if SUM_IMPLIED else \
    dict(primal_tol=1e-10, dual_tol=1e-12, eps_prox=1e-6, eta_prox=1e-10)  
DAQP_EXIT = {1: "optimal", 2: "soft_optimal", -1: "infeasible", -2: "cycling", -3: "unbounded",
             -4: "iter_limit", -5: "nonconvex", -6: "overdetermined_init"}


def daqp_solve(x_init, u_prev):
    import daqp
    lo, up = DAQP_LO.copy(), DAQP_UP.copy()
    lo[:nx] = up[:nx] = np.asarray(x_init).ravel()                
    up_prev = float(np.asarray(u_prev).ravel()[0])
    lo[M_EQ + N] += up_prev; up[M_EQ + N] += up_prev              
    t0, c0 = time.perf_counter(), time.process_time()
    w, _, flag, _ = daqp.solve(DAQP_H, DAQP_F, DAQP_A, up, lo, DAQP_SENSE, **DAQP_OPTS)
    el, cpu = time.perf_counter() - t0, time.process_time() - c0
    if flag != 1:
        raise RuntimeError(f"DAQP failed: exitflag {flag} ({DAQP_EXIT.get(flag, '?')})")
    z = np.asarray(w)[:nz]
    return dict(z=z, f=float(objective(jnp.asarray(z))), time=el, cpu=cpu, status=DAQP_EXIT[flag])


@partial(jax.jit, static_argnums=(1, 2, 3, 17))
def fast_sppid_solver(x, f_fn, h_fn, g_fn, params, nu0, xi0, kp_eq, ki_eq, kd_eq, kp_in, ki_in,
                      dt_init, dt_min, dt_max, growth, shrink, N_steps):
    nu, xi = nu0, xi0
    grad_f_fn = jax.grad(f_fn); jac_h_fn = jax.jacobian(h_fn); jac_g_fn = jax.jacobian(g_fn)
    x0 = jnp.copy(x)

    def sppid_step(carry, _):
        x, nu, xi, dt, prev_gap = carry
        grad_f = grad_f_fn(x, params)
        J_h = jac_h_fn(x, params).reshape((-1, len(x)))
        J_g = jac_g_fn(x, params).reshape((-1, len(x)))
        M = jnp.eye(len(x)) + kd_eq * J_h.T @ J_h
        M_inv = jnp.linalg.inv(M)
        h_val = h_fn(x, params); g_val = g_fn(x, params)
        eq_term = nu + kp_eq * h_val
        ineq_term = jnp.maximum(0.0, xi + kp_in * g_val)
        dot_x = M_inv @ (-grad_f.flatten() - J_h.T @ eq_term - J_g.T @ ineq_term)
        dot_nu = ki_eq * h_val
        dot_xi = ki_in * (ineq_term - xi)
        x_next = x + dt * dot_x.reshape(x.shape)
        nu_next = nu + dt * dot_nu.reshape(nu.shape)
        xi_next = xi + dt * dot_xi.reshape(xi.shape)
        KKT_GAP = jnp.maximum(jnp.linalg.norm(dot_x),
                              jnp.maximum(jnp.abs(nu_next @ h_val), jnp.maximum(jnp.max(g_val), 0.0)))
        dt_next = dt * shrink
        return (x_next, nu_next, xi_next, dt_next, KKT_GAP), (f_fn(x, params), KKT_GAP)

    final_carry, (f_hist, kkt_hist) = lax.scan(sppid_step, (x, nu, xi, dt_init, jnp.inf), None, length=N_steps)
    return final_carry[0], {"f_x": f_hist, "kkt_gap": kkt_hist}, final_carry[1], final_carry[2]


# Gain sets: (kp_eq, ki_eq, kd_eq, kp_in, ki_in, dt). The first four are what your sweep
CONFIGS = {
    "SPPID: kd=40, dt=1e-3, ki_in=1500":   (2e4, 15000., 40., 2000., 1500., 1e-3),
    "SPPID: kd=0, dt=1e-4, ki_in=1500":   (2e3, 15000., 0., 2000., 1500., 1e-4),
    "SPPID: kd=40, dt=1e-4, ki_in=1500":   (2e4, 15000., 40., 2000., 1500., 1e-4),
    "SPPID: kd=0, dt=1e-5, ki_in=1500":   (2e4, 15000., 0., 2000., 1500., 1e-5),
    "SPPID: kd=40, dt=1e-5, ki_in=1500":   (2e4, 15000., 40., 2000., 1500., 1e-5),
}
UNUSED = (8e-5, 0.5, 1.05, 1.0)  


def sppid_solve(z0, params, nu0, xi0, gains, N_steps):
    kp_eq, ki_eq, kd_eq, kp_in, ki_in, h = gains
    return fast_sppid_solver(z0, f_fn, h_fn, g_fn, params, nu0, xi0, kp_eq, ki_eq, kd_eq, kp_in, ki_in,
                             h, *UNUSED, N_steps)

def violations(z, p):
    return float(jnp.max(jnp.abs(h_fn(z, p)))), float(jnp.maximum(jnp.max(g_fn(z, p)), 0.0))

@jax.jit
def _metrics(z, p, z_ref):
    """rel ||z - z*||, |u0 - u0*|, f(z), max|h|, max(g, 0) -- evaluated OUTSIDE the timed part."""
    return jnp.array([jnp.linalg.norm(z - z_ref) / jnp.linalg.norm(z_ref),
                      jnp.abs(z[U0_IDX] - z_ref[U0_IDX]),
                      f_fn(z, p),
                      jnp.max(jnp.abs(h_fn(z, p))),
                      jnp.maximum(jnp.max(g_fn(z, p)), 0.0)])


def _chunk_sizes(N_steps):
    n = min(CONV_LOG_EVERY, N_steps)
    sizes = {n}
    if N_steps % n:
        sizes.add(N_steps % n)
    return sizes


def compile_chunks(gains, N_steps, params):
    """Compile the solver for the chunk length(s) once, so compile time is never timed."""
    z, nu0, xi0 = jnp.ones(nz), jnp.zeros(M_EQ), jnp.zeros(M_IN)
    for n in _chunk_sizes(N_steps):
        jax.block_until_ready(sppid_solve(z, params, nu0, xi0, gains, n))


def sppid_solve_logged(z0, params, nu0, xi0, gains, N_steps, z_ref, f_ref):
    h, shrink = gains[5], UNUSED[3]
    z, nu, xi = z0, nu0, xi0
    chunk = min(CONV_LOG_EVERY, N_steps)
    zr = jnp.asarray(z_ref)

    def log_row(it, t_cum, t_iter, kkt):
        mtr = np.asarray(_metrics(z, params, zr))
        return dict(iter=it, wall_time_s=t_cum, cpu_time_s=c_cum, time_per_iter_s=t_iter, rel_z_err=mtr[0], u0_err=mtr[1],
                    f=mtr[2], rel_f_err=abs(mtr[2] - f_ref) / abs(f_ref), eq_viol=mtr[3], ineq_viol=mtr[4],
                    kkt_gap=kkt, dt=h * shrink ** it)

    it, t_cum, c_cum, kkt_last = 0, 0.0, 0.0, np.nan
    rows = [log_row(0, 0.0, np.nan, np.nan)]
    while it < N_steps:
        n = min(chunk, N_steps - it)
        g_now = gains[:5] + (h * shrink ** it,)         
        t0, c0 = time.perf_counter(), time.process_time()  
        z, hist, nu, xi = sppid_solve(z, params, nu, xi, g_now, n)
        jax.block_until_ready(z)
        tc = time.perf_counter() - t0
        c_cum += time.process_time() - c0
        t_cum += tc; it += n
        kkt_last = float(hist["kkt_gap"][-1])
        rows.append(log_row(it, t_cum, tc / n, kkt_last))
    return z, nu, xi, rows, t_cum, c_cum, kkt_last


def closed_loop(gains, N_steps, name):
    rows, conv = [], []
    x, up = jnp.asarray(X_INIT), jnp.zeros(nu)
    z, nu_ws, xi_ws = jnp.ones(nz), jnp.zeros(M_EQ), jnp.zeros(M_IN)   
    compile_chunks(gains, N_steps, make_params(x, up))
    for k in range(N_iter):
        p = make_params(x, up)
        ref = daqp_solve(x, up)
        zf, nuf, xif, crows, ts, cs, kkt_last = sppid_solve_logged(z, p, nu_ws, xi_ws, gains, N_steps,
                                                               ref["z"], ref["f"])
        c = pd.DataFrame(crows).assign(config=name, N_steps=N_steps, mpc_step=k)
        conv.append(c)
        zs, zr = np.asarray(zf), ref["z"]
        eqv, inv = violations(zf, p)
        u = zs[U0_IDX:U0_IDX + 1]
        hit = c[c.rel_z_err < CONV_TOL]
        rows.append(dict(config=name, N_steps=N_steps, k=k, theta=float(x[0]), dtheta=float(x[1]),
                         u=float(u[0]), u_ref=float(zr[U0_IDX]), u0_err=float(abs(u[0] - zr[U0_IDX])),
                         rel_z_err=float(np.linalg.norm(zs - zr) / np.linalg.norm(zr)),
                         rel_f_err=abs(float(f_fn(zf, p)) - ref["f"]) / ref["f"],
                         eq_viol=eqv, ineq_viol=inv, kkt_gap_last=kkt_last,
                         sppid_time_s=ts, sppid_cpu_s=cs, time_per_iter_s=ts / N_steps,
                         iters_to_tol=int(hit.iter.iloc[0]) if len(hit) else np.nan,
                         time_to_tol_s=float(hit.wall_time_s.iloc[0]) if len(hit) else np.nan,
                         ref_time_s=ref["time"], ref_cpu_s=ref["cpu"]))
        print(f"{name:36s} N={N_steps:7d} step {k:2d}: {ts*1e3:8.1f} ms ({1e6*ts/N_steps:6.2f} us/it) "
              f"| rel z err {rows[-1]['rel_z_err']:.1e} | to {CONV_TOL:g}: "
              f"{rows[-1]['iters_to_tol'] if len(hit) else 'not reached'} it "
              f"| u0 {u[0]:+.4f} (opt {zr[U0_IDX]:+.4f}) | eq {eqv:.1e} in {inv:.1e}", flush=True)
        z, nu_ws, xi_ws = zf, shift_nu(nuf), xif        # your warm start
        x = plant_step(x, jnp.asarray(u)); up = jnp.asarray(u)
    return pd.DataFrame(rows), pd.concat(conv, ignore_index=True)


def reference_closed_loop():
    rows = []
    x, up = jnp.asarray(X_INIT), jnp.zeros(nu)
    for k in range(N_iter):
        ref = daqp_solve(x, up)
        u = ref["z"][U0_IDX:U0_IDX + 1]
        rows.append(dict(k=k, theta=float(x[0]), dtheta=float(x[1]), u=float(u[0]), time_s=ref["time"], cpu_s=ref["cpu"],
                         status=ref["status"]))
        x = plant_step(x, jnp.asarray(u)); up = jnp.asarray(u)
    return pd.DataFrame(rows)


def stage_cost(d):
    """MPC stage cost l(x, u) = x'Qx + u'Ru along a logged closed loop (columns theta, dtheta, u)."""
    q, r = np.diag(np.asarray(Q)), float(R[0, 0])
    return (q[0] * d.theta ** 2 + q[1] * d.dtheta ** 2 + r * d.u ** 2).to_numpy()


def summarize(loop, ref_loop):
    rows = []
    ids = {c: i for i, c in enumerate(CONFIGS)}
    ref_loop = ref_loop.sort_values("k"); l_ref = stage_cost(ref_loop)
    for (c, n), l in loop.groupby(["config", "N_steps"], sort=False):
        l = l.sort_values("k")
        dev = np.abs(l.theta.to_numpy() - ref_loop.theta.to_numpy()[:len(l)])
        J, J_opt = stage_cost(l).sum(), l_ref[:len(l)].sum()
        gains = dict(zip(["kp_eq", "ki_eq", "kd_eq", "kp_in", "ki_in", "dt"], CONFIGS.get(c, [np.nan] * 6)))
        rows.append(dict(cfg_id=ids.get(c, -1), config=c.replace(",", ""), N_steps=n, **gains,
                         cl_cost=J, cl_cost_opt=J_opt, cl_subopt=J - J_opt, rel_cl_subopt=(J - J_opt) / J_opt,
                         rel_z_err_mean=l.rel_z_err.mean(), rel_z_err_max=l.rel_z_err.max(),
                         u0_err_mean=l.u0_err.mean(), u0_err_max=l.u0_err.max(),
                         rel_f_err_mean=l.rel_f_err.mean(),
                         eq_viol_max=l.eq_viol.max(), ineq_viol_max=l.ineq_viol.max(),
                         frac_steps_at_tol=l.iters_to_tol.notna().mean(),
                         iters_to_tol_mean=l.iters_to_tol.mean(), time_to_tol_mean_s=l.time_to_tol_s.mean(),
                         sppid_time_mean_s=l.sppid_time_s.mean(),
                         wall_time_mean_ms=1e3 * l.sppid_time_s.mean(),     # wall clock per MPC step (perf_counter)
                         wall_time_total_s=l.sppid_time_s.sum(),           # wall clock of all solves in the loop
                         time_per_iter_mean_s=l.time_per_iter_s.mean(),
                         daqp_time_mean_s=l.ref_time_s.mean(),
                         theta_dev_from_daqp_loop_max=dev.max(), theta_final=l.theta.iloc[-1]))
    return pd.DataFrame(rows)


def plot_results(results_dir=RESULTS_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conv = pd.read_csv(os.path.join(results_dir, "convex_sppid_convergence.csv"))
    loop = pd.read_csv(os.path.join(results_dir, "convex_sppid_loop.csv"))
    summ = pd.read_csv(os.path.join(results_dir, "convex_sppid_summary.csv"))
    keys = list(loop.groupby("config", sort=False).N_steps.max().items())
    lab = lambda c, n: f"{c}, N={n}"

    steps = sorted({0, int(conv.mpc_step.max()) // 2})
    fig, ax = plt.subplots(len(steps), 2, figsize=(13, 4.2 * len(steps)), squeeze=False)
    for r, k in enumerate(steps):
        for c, n in keys:
            e = conv[(conv.config == c) & (conv.N_steps == n) & (conv.mpc_step == k)]
            e = e[e.rel_z_err > 0]
            ax[r, 0].loglog(e.iter.clip(lower=1), e.rel_z_err, label=lab(c, n))
            ax[r, 1].loglog(e.wall_time_s.clip(lower=1e-5), e.rel_z_err, label=lab(c, n))
        ax[r, 0].set(xlabel="SPPID iteration", ylabel="||z - z*|| / ||z*||",
                     title=f"MPC step {k}" + (" (cold start)" if k == 0 else " (warm start)"))
        ax[r, 1].set(xlabel="wall-clock time (s)", ylabel="||z - z*|| / ||z*||", title=f"MPC step {k}")
        for a in ax[r]:
            a.axhline(CONV_TOL, color="gray", ls=":", lw=1)
            a.grid(True, which="major", alpha=0.3)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(results_dir, "convergence_vs_iterations.png"), dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for c, n in keys:
        e = conv[(conv.config == c) & (conv.N_steps == n) & conv.time_per_iter_s.notna()]
        ax[0].plot(e.groupby("mpc_step").time_per_iter_s.mean() * 1e6, marker="o", ms=3, label=lab(c, n))
        l = loop[(loop.config == c) & (loop.N_steps == n)]
        ax[1].semilogy(l.k, l.rel_z_err, marker="o", ms=3, label=lab(c, n))
    ax[0].set(xlabel="MPC step", ylabel="wall-clock time per iteration (us)", title="Time per SPPID iteration")
    ax[1].set(xlabel="MPC step", ylabel="||z - z*|| / ||z*|| at the end of the solve", title="Final error per MPC step")
    ax[1].axhline(CONV_TOL, color="gray", ls=":", lw=1)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(results_dir, "time_per_iteration.png"), dpi=150)

    # 3. outer sweep: accuracy and cost vs iteration budget
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    for c, e in summ.groupby("config", sort=False):
        ax[0].loglog(e.N_steps, e.rel_z_err_mean, marker="o", label=c)
        ax[1].loglog(e.N_steps, e.u0_err_mean, marker="o", label=c)
        ax[2].loglog(e.N_steps, e.sppid_time_mean_s * 1e3, marker="o", label=c)
    ax[2].axhline(summ.daqp_time_mean_s.mean() * 1e3, color="k", ls="--", lw=1, label="DAQP")
    ax[0].axhline(CONV_TOL, color="gray", ls=":", lw=1)
    ax[0].set(xlabel="SPPID iterations per MPC step", ylabel="mean ||z - z*|| / ||z*||", title="Accuracy vs budget")
    ax[1].set(xlabel="SPPID iterations per MPC step", ylabel="mean |u0 - u0*|", title="Applied-input error vs budget")
    ax[2].set(xlabel="SPPID iterations per MPC step", ylabel="mean solve time per MPC step (ms)", title="Cost vs budget")
    for a in ax:
        a.grid(True, which="major", alpha=0.3)
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(results_dir, "summary_vs_iterations.png"), dpi=150)
    plt.close("all")


if __name__ == "__main__":
    import sys
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = lambda f: os.path.join(RESULTS_DIR, f)
    if sys.argv[1:] == ["plot"]:
        plot_results(); raise SystemExit
    if sys.argv[1:] == ["summary"]:      
        summarize(pd.read_csv(out("convex_sppid_loop.csv")), pd.read_csv(out("convex_daqp_loop.csv"))) \
            .to_csv(out("convex_sppid_summary.csv"), index=False, na_rep="nan")
        print("rewrote", out("convex_sppid_summary.csv")); raise SystemExit
    ref_loop = reference_closed_loop()
    ref_loop.to_csv(out("convex_daqp_loop.csv"), index=False)
    frames, convs = [], []
    for N_steps in N_LIST:                                 # outer loop: iteration budget
        for name, gains in CONFIGS.items():                # inner loop: gain configuration
            f, c = closed_loop(gains, N_steps, name)
            frames.append(f); convs.append(c)
            loop = pd.concat(frames)
            loop.to_csv(out("convex_sppid_loop.csv"), index=False)
            pd.concat(convs).to_csv(out("convex_sppid_convergence.csv"), index=False)
            summarize(loop, ref_loop).to_csv(out("convex_sppid_summary.csv"), index=False, na_rep="nan")
    summ = pd.read_csv(out("convex_sppid_summary.csv"))
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.2e}".format):
        print(summ[["config", "N_steps", "rel_z_err_mean", "u0_err_mean", "eq_viol_max", "ineq_viol_max",
                    "frac_steps_at_tol", "cl_subopt", "sppid_time_mean_s", "daqp_time_mean_s",
                    "theta_dev_from_daqp_loop_max"]].to_string(index=False))
    plot_results()