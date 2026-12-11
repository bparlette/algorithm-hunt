# harness_v3_upgrades.py — Append to (or import from) harness_v3_core.py
# Reuses lp_radii, slp_optimize, apollonian_seed, certify_16dp, verify_packing_16dp.
# Always run workers with OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1.
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError

try:
    from harness_v3_core import (lp_radii, slp_optimize, apollonian_seed,
                                 certify_16dp, verify_packing_16dp)
except ImportError:  # package-style import
    from src.harness_v3_core import (lp_radii, slp_optimize, apollonian_seed,
                                     certify_16dp, verify_packing_16dp)


# 1. POWER-DIAGRAM (LAGUERRE) + EXACT 3-CIRCLE APOLLONIAN VOID FINDER
def radical_largest_voids(xy, r, grid_res=40, top_k=5, min_sep=None, return_radii=False):
    """Top_k distinct highest-clearance voids: power-diagram vertices via 3D
    lower convex hull lifting, exact Apollonian tangent centers per lower
    triangle, coarse grid fallback, greedy spatial deduplication."""
    xy = np.asarray(xy, dtype=np.float64); r = np.asarray(r, dtype=np.float64)
    n = xy.shape[0]
    g = np.linspace(0.015, 0.985, grid_res); gx, gy = np.meshgrid(g, g)
    cand_blocks = [np.column_stack([gx.ravel(), gy.ravel()])]
    if n >= 4:
        try:
            z = xy[:, 0] ** 2 + xy[:, 1] ** 2 - r ** 2
            hull = ConvexHull(np.column_stack([xy[:, 0], xy[:, 1], z]))
            eq = hull.equations; lower = eq[:, 2] < -1e-12
            if np.any(lower):
                eq_l = eq[lower]; simp = hull.simplices[lower]
                p0 = -eq_l[:, :2] / (2.0 * eq_l[:, 2:3])
                in_p0 = (p0[:, 0] > 1e-4) & (p0[:, 0] < 1 - 1e-4) & (p0[:, 1] > 1e-4) & (p0[:, 1] < 1 - 1e-4)
                if np.any(in_p0):
                    cand_blocks.append(p0[in_p0])
                p1, p2, p3 = xy[simp[:, 0]], xy[simp[:, 1]], xy[simp[:, 2]]
                r1, r2, r3 = r[simp[:, 0]], r[simp[:, 1]], r[simp[:, 2]]
                x21, y21 = p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1]
                x31, y31 = p3[:, 0] - p1[:, 0], p3[:, 1] - p1[:, 1]
                det = x21 * y31 - y21 * x31; ok_tri = np.abs(det) > 1e-12
                if np.any(ok_tri):
                    x21, y21, x31, y31 = x21[ok_tri], y21[ok_tri], x31[ok_tri], y31[ok_tri]
                    det = det[ok_tri]; p0_t, p1_t = p0[ok_tri], p1[ok_tri]; r1_t = r1[ok_tri]
                    dr21 = r2[ok_tri] - r1_t; dr31 = r3[ok_tri] - r1_t
                    ax = (-y31 * dr21 + y21 * dr31) / det
                    ay = (x31 * dr21 - x21 * dr31) / det
                    dx0 = p0_t[:, 0] - p1_t[:, 0]; dy0 = p0_t[:, 1] - p1_t[:, 1]
                    A = ax * ax + ay * ay - 1.0
                    B = 2.0 * (dx0 * ax + dy0 * ay - r1_t)
                    C = dx0 * dx0 + dy0 * dy0 - r1_t * r1_t
                    for sign in (-1.0, 1.0):
                        quad = np.abs(A) > 1e-12
                        disc = np.where(quad, B * B - 4.0 * A * C, 0.0)
                        valid_q = quad & (disc >= 0.0)
                        rho = np.full(len(A), -1.0)
                        if np.any(valid_q):
                            rho[valid_q] = (-B[valid_q] + sign * np.sqrt(disc[valid_q])) / (2.0 * A[valid_q])
                        if sign < 0.0:
                            lin = (~quad) & (np.abs(B) > 1e-12)
                            if np.any(lin):
                                rho[lin] = -C[lin] / B[lin]
                        good_r = (rho > 1e-6) & (rho < 0.5)
                        if np.any(good_r):
                            ap_x = p0_t[good_r, 0] + ax[good_r] * rho[good_r]
                            ap_y = p0_t[good_r, 1] + ay[good_r] * rho[good_r]
                            in_ap = (ap_x > 1e-4) & (ap_x < 1 - 1e-4) & (ap_y > 1e-4) & (ap_y < 1 - 1e-4)
                            if np.any(in_ap):
                                cand_blocks.append(np.column_stack([ap_x[in_ap], ap_y[in_ap]]))
        except QhullError:
            pass
    pts = np.vstack(cand_blocks)
    wall = np.minimum.reduce([pts[:, 0], 1 - pts[:, 0], pts[:, 1], 1 - pts[:, 1]])
    dist = np.hypot(pts[:, None, 0] - xy[None, :, 0], pts[:, None, 1] - xy[None, :, 1])
    void_r = np.minimum(wall, np.min(dist - r[None, :], axis=1))
    order = np.argsort(void_r)[::-1]
    sep = (0.28 / np.sqrt(max(n, 4))) if min_sep is None else float(min_sep)
    sep2 = sep * sep; chosen_idx = []
    for idx in order:
        p = pts[idx]
        if all((p[0] - pts[j, 0]) ** 2 + (p[1] - pts[j, 1]) ** 2 >= sep2 for j in chosen_idx):
            chosen_idx.append(int(idx))
            if len(chosen_idx) >= top_k:
                break
    if len(chosen_idx) < top_k:
        for idx in order:
            if int(idx) not in chosen_idx:
                chosen_idx.append(int(idx))
                if len(chosen_idx) >= top_k:
                    break
    sel = np.array(chosen_idx[:top_k], dtype=np.int32)
    return (pts[sel], void_r[sel]) if return_radii else pts[sel]


# 2. ANALYTIC-JACOBIAN SLSQP QUADRATIC FINISH (POST-SLP)
class _SLSQPDeadline(Exception):
    pass


def slsqp_polish(xy_init, r_init, deadline, max_iters=80, ftol=1e-11,
                 prune_above_n=38, active_margin=0.14):
    """Quadratic SLSQP polish over [x, y, r], exact analytic Jacobian,
    active-pair pruning + lazy-cut retry for N > 38, deadline abort via
    callback, strict 16-dp recertification, never degrades input."""
    xy0 = np.clip(np.asarray(xy_init, dtype=np.float64), 1e-9, 1 - 1e-9)
    n = xy0.shape[0]
    r0 = lp_radii(xy0, safety_eps=1e-13) if r_init is None else np.asarray(r_init, dtype=np.float64)
    ok_base, base_score, best_xy, best_r, _, _, _ = certify_16dp(xy0, r0, recompute_lp=True)
    if not ok_base:
        base_score, best_xy, best_r = 0.0, xy0.copy(), r0.copy()
    if time.perf_counter() >= deadline - 0.15:
        return best_xy, best_r
    ii_all, jj_all = np.triu_indices(n, k=1)
    if n > prune_above_n:
        d0 = np.hypot(best_xy[ii_all, 0] - best_xy[jj_all, 0], best_xy[ii_all, 1] - best_xy[jj_all, 1])
        mask = (d0 - (best_r[ii_all] + best_r[jj_all])) <= active_margin
        ii, jj = ii_all[mask], jj_all[mask]
    else:
        ii, jj = ii_all, jj_all
    grad_obj = np.zeros(3 * n); grad_obj[2 * n:] = -1.0
    ar = np.arange(n, dtype=np.int32)
    J_wall = np.zeros((4 * n, 3 * n))
    J_wall[ar, ar] = 1.0; J_wall[ar, 2 * n + ar] = -1.0
    J_wall[n + ar, ar] = -1.0; J_wall[n + ar, 2 * n + ar] = -1.0
    J_wall[2 * n + ar, n + ar] = 1.0; J_wall[2 * n + ar, 2 * n + ar] = -1.0
    J_wall[3 * n + ar, n + ar] = -1.0; J_wall[3 * n + ar, 2 * n + ar] = -1.0
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.0, 0.5)] * n
    z_start = np.concatenate([best_xy[:, 0], best_xy[:, 1], best_r])
    for _retry in range(2):
        if time.perf_counter() >= deadline - 0.15:
            break
        m = len(ii); p_rows = np.arange(m, dtype=np.int32)

        def fun(z):
            return -float(np.sum(z[2 * n:]))

        def jac_fun(z):
            return grad_obj

        def cons_val(z):
            x, y, rad = z[:n], z[n:2 * n], z[2 * n:]
            w = np.concatenate([x - rad, 1 - x - rad, y - rad, 1 - y - rad])
            if m == 0:
                return w
            p = np.hypot(x[ii] - x[jj], y[ii] - y[jj]) - (rad[ii] + rad[jj])
            return np.concatenate([w, p])

        def cons_jac(z):
            if m == 0:
                return J_wall
            x, y = z[:n], z[n:2 * n]
            dx = x[ii] - x[jj]; dy = y[ii] - y[jj]
            d = np.maximum(np.hypot(dx, dy), 1e-12); u = dx / d; v = dy / d
            J_pair = np.zeros((m, 3 * n))
            J_pair[p_rows, ii] = u; J_pair[p_rows, jj] = -u
            J_pair[p_rows, n + ii] = v; J_pair[p_rows, n + jj] = -v
            J_pair[p_rows, 2 * n + ii] = -1.0; J_pair[p_rows, 2 * n + jj] = -1.0
            return np.vstack([J_wall, J_pair])

        last_z = [z_start.copy()]

        def cb(zk):
            last_z[0] = zk.copy()
            if time.perf_counter() >= deadline - 0.10:
                raise _SLSQPDeadline()

        try:
            res = minimize(fun, z_start, method="SLSQP", jac=jac_fun, bounds=bounds,
                           constraints=[{"type": "ineq", "fun": cons_val, "jac": cons_jac}],
                           callback=cb, options={"maxiter": max_iters, "ftol": ftol, "disp": False})
            z_out = res.x
        except _SLSQPDeadline:
            z_out = last_z[0]
        xy_out = np.clip(np.column_stack([z_out[:n], z_out[n:2 * n]]), 1e-12, 1 - 1e-12)
        r_out = np.maximum(0.0, z_out[2 * n:])
        if n > prune_above_n:
            d_all = np.hypot(xy_out[ii_all, 0] - xy_out[jj_all, 0], xy_out[ii_all, 1] - xy_out[jj_all, 1])
            viol = (d_all - (r_out[ii_all] + r_out[jj_all])) < -1e-9
            if np.any(viol):
                ii = np.concatenate([ii, ii_all[viol]]); jj = np.concatenate([jj, jj_all[viol]])
                z_start = z_out.copy(); continue
        ok_new, new_score, xy_c, r_c, _, _, _ = certify_16dp(xy_out, r_out, recompute_lp=True)
        if ok_new and new_score > base_score:
            return xy_c, r_c
        break
    return best_xy, best_r


# 3. EXHAUSTIVE (N+1) -> N DELETION WARM-STARTER
def delete_n_plus_1_warmstart(n, deadline, xy_parent=None, rng=None, top_k=3,
                              fast_iters=10, deep_iters=60, use_slsqp=True):
    """Rank all N+1 deletions by 0-step LP rebound, fast SLP compaction,
    dedupe symmetric basins, deep-polish top_k with SLP + SLSQP.
    Returns (best_score, best_xy, best_r, top_results_list)."""
    if rng is None:
        rng = np.random.default_rng(0)
    now = time.perf_counter(); rem_budget = max(0.5, deadline - now)
    if xy_parent is None:
        xy_p = apollonian_seed(n + 1, rng, small_frac=float(rng.uniform(0.15, 0.28)), pre_slp_iters=10)
        xy_p, _ = slp_optimize(xy_p, deadline=now + 0.20 * rem_budget, delta_init=0.04, max_iters=35)
    else:
        xy_p = np.asarray(xy_parent, dtype=np.float64)
        assert xy_p.shape == (n + 1, 2), f"Expected xy_parent shape ({n+1}, 2), got {xy_p.shape}"
    rebound = np.empty(n + 1)
    for k in range(n + 1):
        rebound[k] = float(lp_radii(np.delete(xy_p, k, axis=0)).sum())
    del_order = np.argsort(rebound)[::-1]
    t_after_parent = time.perf_counter()
    screen_deadline = t_after_parent + 0.65 * max(0.3, deadline - t_after_parent)
    screened = []; seen_sigs = set()
    for k in del_order:
        if time.perf_counter() >= screen_deadline:
            break
        xy_del = np.delete(xy_p, int(k), axis=0)
        xy_c, r_c = slp_optimize(xy_del, deadline=min(screen_deadline, time.perf_counter() + 0.40),
                                 delta_init=0.035, max_iters=fast_iters)
        sig = tuple(np.round(np.sort(r_c), 3))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        screened.append((float(r_c.sum()), int(k), xy_c, r_c))
    screened.sort(key=lambda t: t[0], reverse=True)
    shortlist = screened[:max(1, top_k)]
    results = []
    for idx_slot, (_, del_k, xy_c, r_c) in enumerate(shortlist):
        t_cur = time.perf_counter()
        if t_cur >= deadline - 0.25:
            break
        slots_left = len(shortlist) - idx_slot
        slot_deadline = t_cur + (deadline - 0.15 - t_cur) / slots_left
        slp_cut = t_cur + (0.65 if use_slsqp else 0.95) * (slot_deadline - t_cur)
        xy_d, r_d = slp_optimize(xy_c, deadline=slp_cut, delta_init=0.025, max_iters=deep_iters)
        if use_slsqp and time.perf_counter() < slot_deadline - 0.15:
            xy_d, r_d = slsqp_polish(xy_d, r_d, deadline=slot_deadline, max_iters=60)
        ok, score, xy_f, r_f, _, _, _ = certify_16dp(xy_d, r_d, recompute_lp=True)
        if ok:
            results.append((score, xy_f, r_f, del_k))
    results.sort(key=lambda t: t[0], reverse=True)
    if not results:
        return 0.0, None, None, []
    best_score, best_xy, best_r, _ = results[0]
    return best_score, best_xy, best_r, results


if __name__ == "__main__":
    rng = np.random.default_rng(7); n_chk = 10
    xy_t = rng.uniform(0.1, 0.9, size=(n_chk, 2)); r_t = lp_radii(xy_t)
    z_t = np.concatenate([xy_t[:, 0], xy_t[:, 1], r_t])
    ii_t, jj_t = np.triu_indices(n_chk, k=1)

    def _pair_g(z):
        x, y, rad = z[:n_chk], z[n_chk:2 * n_chk], z[2 * n_chk:]
        return np.hypot(x[ii_t] - x[jj_t], y[ii_t] - y[jj_t]) - (rad[ii_t] + rad[jj_t])

    dx, dy = xy_t[ii_t, 0] - xy_t[jj_t, 0], xy_t[ii_t, 1] - xy_t[jj_t, 1]
    d = np.maximum(np.hypot(dx, dy), 1e-12)
    J_ana = np.zeros((len(ii_t), 3 * n_chk)); pr = np.arange(len(ii_t))
    J_ana[pr, ii_t] = dx / d; J_ana[pr, jj_t] = -dx / d
    J_ana[pr, n_chk + ii_t] = dy / d; J_ana[pr, n_chk + jj_t] = -dy / d
    J_ana[pr, 2 * n_chk + ii_t] = -1; J_ana[pr, 2 * n_chk + jj_t] = -1
    J_num = np.zeros_like(J_ana); h = 1e-7
    for c_idx in range(3 * n_chk):
        zp, zm = z_t.copy(), z_t.copy(); zp[c_idx] += h; zm[c_idx] -= h
        J_num[:, c_idx] = (_pair_g(zp) - _pair_g(zm)) / (2.0 * h)
    print(f"SLSQP pair Jacobian rel_err = {np.linalg.norm(J_ana - J_num) / np.linalg.norm(J_num):.2e}")

    t0 = time.perf_counter()
    score, xy_best, r_best, top3 = delete_n_plus_1_warmstart(30, deadline=t0 + 10.0, rng=rng)
    ok, v_score, mw, mp, _ = verify_packing_16dp(xy_best, r_best, 30)
    voids, vr = radical_largest_voids(xy_best, r_best, top_k=5, return_radii=True)
    print(f"N=30 (31->30 del) | valid={ok} | score={v_score:.12f} | min_w={mw:.2e} | min_p={mp:.2e} | {time.perf_counter()-t0:.1f}s")
    print(f"Top-5 distinct radical/Apollonian void radii: {np.round(vr, 5)}")
    record = 2.842668747462; gen0 = 2.836627
    print(f"gap vs record {record}: {(v_score/record-1)*100:+.4f}% | vs gen0 {gen0}: {v_score-gen0:+.6f}")
