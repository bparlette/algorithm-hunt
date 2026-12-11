# squares_v1_core.py — Packing N Unit Squares in a Minimum Square
# Standalone 16-dp SAT Verifier + Bilevel Analytic-Grad L-BFGS-B Starter
# Always run workers with:
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
import math
import os
import time
import numpy as np
from scipy.optimize import minimize


# =============================================================================
# 1. INDEPENDENT STRICT 16-DP CORNER-BASED SAT VERIFIER (ZERO SHARED MATH)
# =============================================================================
def format_squares_16dp(xy_th: np.ndarray, S: float) -> str:
    header = f"{S:.16f}"
    body = "\n".join(f"{x:.16f} {y:.16f} {th:.16f}" for x, y, th in xy_th)
    return header + "\n" + body


def verify_squares_16dp(xy_th: np.ndarray, S: float, n: int):
    """
    Independent zero-tolerance verifier.
    1) Serializes S and (x, y, theta) to 16-dp ASCII and reloads fresh float64.
    2) Computes all 4 explicit corners of every unit square.
    3) Verifies all corners lie inside [0, S]^2 (min_wall_gap >= 0.0).
    4) Runs textbook 4-axis Separating Axis Theorem on all n*(n-1)/2 pairs
       using explicit corner projections (min_pair_gap >= 0.0).
    Returns: (is_valid, S_reloaded, min_wall_gap, min_pair_gap, text_16dp)
    """
    xy_th = np.asarray(xy_th, dtype=np.float64)
    if xy_th.shape != (n, 3) or not np.isfinite(S) or S <= 0.0 or not np.all(np.isfinite(xy_th)):
        return False, float("inf"), -1.0, -1.0, ""

    text = format_squares_16dp(xy_th, float(S))
    lines = text.splitlines()
    S_val = float(lines[0])
    arr = np.fromstring(" ".join(lines[1:]), sep=" ", dtype=np.float64).reshape(n, 3)
    x, y, th = arr[:, 0], arr[:, 1], arr[:, 2]

    c, s = np.cos(th), np.sin(th)
    ux, uy = 0.5 * c, 0.5 * s
    vx, vy = -0.5 * s, 0.5 * c

    cx = np.stack([x + ux + vx, x + ux - vx, x - ux + vx, x - ux - vx], axis=1)
    cy = np.stack([y + uy + vy, y + uy - vy, y - uy + vy, y - uy - vy], axis=1)

    min_wall = float(min(np.min(cx), np.min(S_val - cx), np.min(cy), np.min(S_val - cy)))

    ii, jj = np.triu_indices(n, k=1)
    ax = np.stack([c[ii], -s[ii], c[jj], -s[jj]], axis=1)
    ay = np.stack([s[ii],  c[ii], s[jj],  c[jj]], axis=1)

    pi = cx[ii, None, :] * ax[:, :, None] + cy[ii, None, :] * ay[:, :, None]
    pj = cx[jj, None, :] * ax[:, :, None] + cy[jj, None, :] * ay[:, :, None]

    axis_gaps = np.maximum(np.min(pi, axis=2) - np.max(pj, axis=2),
                           np.min(pj, axis=2) - np.max(pi, axis=2))
    pair_gaps = np.max(axis_gaps, axis=1)
    min_pair = float(np.min(pair_gaps)) if len(pair_gaps) > 0 else float("inf")

    valid = (min_wall >= 0.0) and (min_pair >= 0.0)
    return valid, (S_val if valid else float("inf")), min_wall, min_pair, text


# =============================================================================
# 2. STRICT 16-DP CERTIFIER (UNIFORM CENTER INFLATION — UNIT SQUARES UNCHANGED)
# =============================================================================
def certify_squares_16dp(xy_th: np.ndarray, base_pad: float = 5e-14):
    """
    Certifies strict non-overlap and containment at 16-dp ASCII precision.
    Keeps every square at exact unit side 1.0 by uniformly scaling centers by
    alpha >= 1.0 to clear any solver residual overlap, then rounding S up at 16 dp.
    """
    arr = np.array(xy_th, dtype=np.float64, copy=True)
    n = arr.shape[0]
    arr[:, 2] = np.mod(arr[:, 2], 0.5 * math.pi)

    ii, jj = np.triu_indices(n, k=1)
    c, s = np.cos(arr[:, 2]), np.sin(arr[:, 2])
    dth = arr[jj, 2] - arr[ii, 2]
    R_ij = 0.5 * (1.0 + np.abs(np.cos(dth)) + np.abs(np.sin(dth)))

    dx = arr[jj, 0] - arr[ii, 0]
    dy = arr[jj, 1] - arr[ii, 1]
    s0 = dx * c[ii] + dy * s[ii]
    s1 = -dx * s[ii] + dy * c[ii]
    s2 = dx * c[jj] + dy * s[jj]
    s3 = -dx * s[jj] + dy * c[jj]
    M_ij = np.maximum.reduce([np.abs(s0), np.abs(s1), np.abs(s2), np.abs(s3)])

    if np.any(M_ij < 1e-9):
        return False, float("inf"), arr, -1.0, -1.0, ""

    pad = base_pad
    for _ in range(6):
        ratios = (R_ij + pad) / M_ij
        alpha = max(1.0, float(np.max(ratios)))

        cand = arr.copy()
        cand[:, :2] *= alpha
        ext = 0.5 * (np.abs(np.cos(cand[:, 2])) + np.abs(np.sin(cand[:, 2])))

        min_x = float(np.min(cand[:, 0] - ext))
        min_y = float(np.min(cand[:, 1] - ext))
        cand[:, 0] -= (min_x - pad)
        cand[:, 1] -= (min_y - pad)

        span_x = float(np.max(cand[:, 0] + ext)) + pad
        span_y = float(np.max(cand[:, 1] + ext)) + pad
        S_ceil = math.ceil(max(span_x, span_y) * 1e16) / 1e16

        valid, S_val, mw, mp, text = verify_squares_16dp(cand, S_ceil, n)
        if valid:
            return True, S_val, cand, mw, mp, text
        pad *= 10.0

    return False, float("inf"), arr, -1.0, -1.0, ""


# =============================================================================
# 3. INNER CONTINUOUS ENGINE: ANALYTIC-GRADIENT SAT ENERGY + L-BFGS-B SQUEEZE
# =============================================================================
def overlap_energy_and_grad(z: np.ndarray, S: float, ii: np.ndarray, jj: np.ndarray, eps: float = 1e-11):
    """
    Exact analytic gradient of E = 0.5 * sum(wall_viol^2) + 0.5 * sum(sat_pen^2).
    Uses smooth |u| = sqrt(u^2 + eps) on trig terms so axis-aligned contacts (dth=0)
    do not stall L-BFGS-B line searches.
    """
    n = z.size // 3
    x = z[:n]
    y = z[n : 2 * n]
    th = z[2 * n :]

    gx = np.zeros(n, dtype=np.float64)
    gy = np.zeros(n, dtype=np.float64)
    gt = np.zeros(n, dtype=np.float64)

    c = np.cos(th)
    s = np.sin(th)
    sc = np.sqrt(c * c + eps)
    ss = np.sqrt(s * s + eps)

    ext = 0.5 * (sc + ss)
    dext = 0.5 * c * s * (1.0 / ss - 1.0 / sc)

    vL = np.maximum(0.0, ext - x)
    vR = np.maximum(0.0, x + ext - S)
    vB = np.maximum(0.0, ext - y)
    vT = np.maximum(0.0, y + ext - S)

    energy = 0.5 * float(np.dot(vL, vL) + np.dot(vR, vR) + np.dot(vB, vB) + np.dot(vT, vT))
    gx += vR - vL
    gy += vT - vB
    gt += (vL + vR + vB + vT) * dext

    dx_all = x[jj] - x[ii]
    dy_all = y[jj] - y[ii]
    near = (dx_all * dx_all + dy_all * dy_all) < 2.05
    if not np.any(near):
        return energy, np.concatenate([gx, gy, gt])

    ia, ja = ii[near], jj[near]
    dx, dy = dx_all[near], dy_all[near]

    ci, si = c[ia], s[ia]
    cj, sj = c[ja], s[ja]

    s0 = dx * ci + dy * si
    s1 = -dx * si + dy * ci
    s2 = dx * cj + dy * sj
    s3 = -dx * sj + dy * cj

    S_mat = np.stack([s0, s1, s2, s3], axis=1)
    k_star = np.argmax(np.abs(S_mat), axis=1)
    ar = np.arange(len(ia))
    s_star = S_mat[ar, k_star]
    M_val = np.sqrt(s_star * s_star + 1e-16)

    dth = th[ja] - th[ia]
    cd, sd = np.cos(dth), np.sin(dth)
    scd = np.sqrt(cd * cd + eps)
    ssd = np.sqrt(sd * sd + eps)
    R_val = 0.5 * (1.0 + scd + ssd)

    pen = R_val - M_val
    ov = pen > 0.0
    if not np.any(ov):
        return energy, np.concatenate([gx, gy, gt])

    ia, ja = ia[ov], ja[ov]
    pen = pen[ov]
    ks = k_star[ov]
    sig = s_star[ov] / M_val[ov]

    s0, s1, s2, s3 = s0[ov], s1[ov], s2[ov], s3[ov]
    ci, si, cj, sj = ci[ov], si[ov], cj[ov], sj[ov]
    dR = 0.5 * cd[ov] * sd[ov] * (1.0 / ssd[ov] - 1.0 / scd[ov])

    energy += 0.5 * float(np.dot(pen, pen))

    ux = np.where(ks == 0, ci, np.where(ks == 1, -si, np.where(ks == 2, cj, -sj)))
    uy = np.where(ks == 0, si, np.where(ks == 1,  ci, np.where(ks == 2, sj,  cj)))
    ds_dti = np.where(ks == 0, s1, np.where(ks == 1, -s0, 0.0))
    ds_dtj = np.where(ks == 2, s3, np.where(ks == 3, -s2, 0.0))

    fx = pen * sig * ux
    fy = pen * sig * uy
    gti = pen * (-dR - sig * ds_dti)
    gtj = pen * ( dR - sig * ds_dtj)

    np.add.at(gx, ia,  fx)
    np.add.at(gx, ja, -fx)
    np.add.at(gy, ia,  fy)
    np.add.at(gy, ja, -fy)
    np.add.at(gt, ia, gti)
    np.add.at(gt, ja, gtj)

    return energy, np.concatenate([gx, gy, gt])


def minimize_overlap(xy_th: np.ndarray, S: float, maxiter: int = 120, eps: float = 1e-11):
    """Run analytic-gradient L-BFGS-B to pack squares into container of side S."""
    n = xy_th.shape[0]
    ii, jj = np.triu_indices(n, k=1)
    z0 = np.concatenate([xy_th[:, 0], xy_th[:, 1], xy_th[:, 2]])
    res = minimize(
        overlap_energy_and_grad,
        z0,
        args=(S, ii, jj, eps),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-12},
    )
    out = np.column_stack([res.x[:n], res.x[n : 2 * n], np.mod(res.x[2 * n :], 0.5 * math.pi)])
    return out, float(res.fun)


def per_square_stress(xy_th: np.ndarray, S: float) -> np.ndarray:
    """Return local overlap + wall stress per square (drives targeted kicks)."""
    n = xy_th.shape[0]
    x, y, th = xy_th[:, 0], xy_th[:, 1], xy_th[:, 2]
    ext = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    stress = (
        np.maximum(0.0, ext - x)
        + np.maximum(0.0, x + ext - S)
        + np.maximum(0.0, ext - y)
        + np.maximum(0.0, y + ext - S)
    )
    ii, jj = np.triu_indices(n, k=1)
    dx, dy = x[jj] - x[ii], y[jj] - y[ii]
    near = (dx * dx + dy * dy) < 2.05
    if np.any(near):
        ia, ja = ii[near], jj[near]
        c, s = np.cos(th), np.sin(th)
        dth = th[ja] - th[ia]
        R = 0.5 * (1.0 + np.abs(np.cos(dth)) + np.abs(np.sin(dth)))
        M = np.maximum.reduce([
            np.abs(dx[near] * c[ia] + dy[near] * s[ia]),
            np.abs(-dx[near] * s[ia] + dy[near] * c[ia]),
            np.abs(dx[near] * c[ja] + dy[near] * s[ja]),
            np.abs(-dx[near] * s[ja] + dy[near] * c[ja]),
        ])
        pen = np.maximum(0.0, R - M)
        np.add.at(stress, ia, pen)
        np.add.at(stress, ja, pen)
    return stress


def binary_squeeze(xy_th: np.ndarray, S_start: float, deadline: float, step_init: float = 0.04, min_step: float = 1e-6):
    """
    Adaptive container squeeze: progressively reduces S while L-BFGS-B finds zero-overlap
    states, finishing with a tight eps=1e-14 polish and exact 16-dp certification.
    """
    best_valid, best_S, best_state, _, _, _ = certify_squares_16dp(xy_th)
    cur_state = best_state if best_valid else xy_th.copy()
    S_cur = best_S if best_valid else S_start
    step = step_init

    while time.perf_counter() < deadline - 0.15 and step >= min_step:
        S_try = S_cur - step
        if S_try <= math.sqrt(len(cur_state)):
            step *= 0.5
            continue
        scaled = cur_state.copy()
        scaled[:, :2] *= (S_try / S_cur)
        eps_use = 1e-13 if step < 1e-3 else 1e-11
        cand, energy = minimize_overlap(scaled, S_try, maxiter=140, eps=eps_use)
        if energy < 1e-11:
            ok, S_cert, cert_state, _, _, _ = certify_squares_16dp(cand)
            if ok and S_cert < S_cur - 1e-12:
                best_valid, best_S, best_state = True, S_cert, cert_state
                cur_state, S_cur = cert_state, S_cert
                step = min(step * 1.15, step_init)
                continue
        step *= 0.5

    return best_valid, best_S, best_state


# =============================================================================
# 4. OUTER BILEVEL STARTER (WHAT QWEN3-CODER-30B-A3B EVOLVES)
# =============================================================================
def tilted_strip_seed(n: int, rng: np.random.Generator, tilted_frac: float = 0.25, tilt_angle: float = 0.25 * math.pi):
    """
    Hybrid initializer combining an orthogonal grid block with a tilted strip
    (the key geometric motif behind non-trivial records for N=30..70).
    """
    S_est = math.sqrt(n) + 0.35
    k_tilt = max(0, min(n - 4, int(round(n * tilted_frac))))
    k_orth = n - k_tilt

    pts = []
    cols = max(1, int(math.ceil(math.sqrt(k_orth))))
    rows = max(1, int(math.ceil(k_orth / cols)))
    xs = np.linspace(0.55, max(0.6, S_est - 0.55), cols)
    ys = np.linspace(0.55, max(0.6, S_est - 0.55 - (0.9 if k_tilt > 0 else 0.0)), rows)
    for r in range(rows):
        for c_idx in range(cols):
            if len(pts) < k_orth:
                pts.append((xs[c_idx], ys[r], 0.0))

    if k_tilt > 0:
        tx = np.linspace(0.75, max(0.8, S_est - 0.75), k_tilt)
        ty = S_est - 0.75 - 0.15 * np.sin(np.linspace(0.0, math.pi, k_tilt))
        for x0, y0 in zip(tx, ty):
            pts.append((x0, y0, tilt_angle))

    arr = np.array(pts, dtype=np.float64)
    arr[:, :2] += rng.normal(0.0, 0.08, size=(n, 2))
    arr[:, 2] = np.mod(arr[:, 2] + rng.normal(0.0, 0.05, size=n), 0.5 * math.pi)
    return arr, S_est


def stress_block_kick(xy_th: np.ndarray, S: float, rng: np.random.Generator, n_kick: int = 3) -> np.ndarray:
    """
    Topology-breaking kick:
    - Perturbs the most stressed squares strongly in (x, y, theta).
    - Coherently rotates a spatial cluster by a shared angle jump.
    """
    out = xy_th.copy()
    n = len(out)
    stress = per_square_stress(out, S)
    hot = np.argsort(stress)[::-1][: max(1, min(n_kick, n))]
    out[hot, :2] += rng.normal(0.0, 0.25, size=(len(hot), 2))
    out[hot, 2] = np.mod(out[hot, 2] + rng.uniform(-0.4, 0.4, size=len(hot)), 0.5 * math.pi)

    pivot = out[int(rng.integers(0, n)), :2]
    d2 = np.sum((out[:, :2] - pivot) ** 2, axis=1)
    cluster = np.argsort(d2)[: max(3, n // 7)]
    d_ang = float(rng.uniform(-0.35, 0.35))
    out[cluster, 2] = np.mod(out[cluster, 2] + d_ang, 0.5 * math.pi)
    out[:, :2] = np.clip(out[:, :2], 0.5, max(0.51, S - 0.5))
    return out


def reference_squares_solver(n: int, seed: int = 0, budget_sec: float = 21.0, salvage_path: str | None = None):
    """Reference 21s anytime bilevel solver (also your matched Pure-CPU control)."""
    rng = np.random.default_rng(seed)
    deadline = time.perf_counter() + budget_sec
    best_S, best_state = float("inf"), None

    while time.perf_counter() < deadline - 0.4:
        tfrac = float(rng.choice([0.0, 0.15, 0.25, 0.40]))
        tang = float(rng.uniform(0.15, 0.785))
        state, S_est = tilted_strip_seed(n, rng, tilted_frac=tfrac, tilt_angle=tang)

        state, _ = minimize_overlap(state, S_est, maxiter=90, eps=1e-10)
        ok, S_cur, state = binary_squeeze(state, S_est, deadline=min(deadline, time.perf_counter() + 2.5), step_init=0.06)

        for _ in range(4):
            if time.perf_counter() >= deadline - 0.4:
                break
            S_target = (S_cur if ok else S_est) - float(rng.uniform(0.01, 0.05))
            kicked = stress_block_kick(state, S_target, rng, n_kick=int(rng.integers(2, 6)))
            cand, energy = minimize_overlap(kicked, S_target, maxiter=140, eps=1e-11)
            if energy < 1e-4:
                ok2, S_new, st_new = binary_squeeze(cand, S_target + 0.02, deadline=min(deadline, time.perf_counter() + 1.8), step_init=0.02)
                if ok2 and S_new < S_cur:
                    ok, S_cur, state = True, S_new, st_new

        if ok and S_cur < best_S:
            best_S, best_state = S_cur, state.copy()
            if salvage_path is not None:
                tmp = salvage_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(format_squares_16dp(best_state, best_S))
                os.replace(tmp, salvage_path)

    return best_S, best_state


# =============================================================================
# SMOKE TEST + ANALYTIC GRADIENT VERIFICATION
# =============================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n_chk = 12
    z_chk = np.concatenate([rng.uniform(0.5, 3.3, n_chk), rng.uniform(0.5, 3.3, n_chk), rng.uniform(0.05, 1.5, n_chk)])
    ii_c, jj_c = np.triu_indices(n_chk, k=1)
    _, g_ana = overlap_energy_and_grad(z_chk, 3.8, ii_c, jj_c, eps=1e-11)
    g_num = np.zeros_like(z_chk)
    h = 1e-7
    for k in range(len(z_chk)):
        zp, zm = z_chk.copy(), z_chk.copy()
        zp[k] += h
        zm[k] -= h
        g_num[k] = (overlap_energy_and_grad(zp, 3.8, ii_c, jj_c, eps=1e-11)[0]
                    - overlap_energy_and_grad(zm, 3.8, ii_c, jj_c, eps=1e-11)[0]) / (2.0 * h)
    rel_err = float(np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_num) + 1e-12))
    print(f"Gradient check (N={n_chk}): rel_err = {rel_err:.2e} (target < 1e-5)")

    for target_n in (31, 53):
        t0 = time.perf_counter()
        S_best, st_best = reference_squares_solver(target_n, seed=42, budget_sec=8.0)
        ok, S_ver, mw, mp, _ = verify_squares_16dp(st_best, S_best, target_n)
        print(f"N={target_n} | valid={ok} | S={S_ver:.12f} | min_wall={mw:.2e} | min_pair={mp:.2e} | {time.perf_counter()-t0:.1f}s")
