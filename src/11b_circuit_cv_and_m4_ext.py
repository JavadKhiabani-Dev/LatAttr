#!/usr/bin/env python3
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import differential_evolution
from scipy.interpolate import RegularGridInterpolator

t0 = time.time()
ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
att0 = json.load(open(ROOT / "outputs" / "03_attractor.json"))

LANG_TASKS = ["LANG_SENTCORE_PROD", "LANG_SENTCORE_LISN", "LANG_SENTCORE_READ",
              "LANG_SENTHUBS_PROD", "LANG_SENTHUBS_LISN", "LANG_SENTHUBS_READ"]
d_all = f["DER_lang_direction"].to_numpy(float)
cA_all = f["DER_att_commit"].to_numpy(float)
cN_all = f["DER_num_commit"].to_numpy(float)
m0 = np.isfinite(d_all) & np.isfinite(cA_all) & np.isfinite(cN_all)

d_obs = d_all[m0]; cA_obs = cA_all[m0]; cN_obs = cN_all[m0]
y_obs = (f.loc[m0, "LABEL_MMHC2"] == "ATYP").astype(int).to_numpy()
T_obs = f.loc[m0, LANG_TASKS].to_numpy(float)
agr_obs = (np.sign(T_obs) == np.sign(d_obs)[:, None]).mean(axis=1)
N_POP = len(d_obs)

JS, JC = 1.0, 0.55
PHI = np.tanh

def _fp_exact(g, b):
    kL = np.zeros_like(g); kR = np.zeros_like(g)
    for _ in range(300):
        nL = -kL + PHI(g * (JS * kL - JC * kR) + b / 2.0)
        nR = -kR + PHI(g * (JS * kR - JC * kL) - b / 2.0)
        kL = kL + 0.4 * nL; kR = kR + 0.4 * nR
    return kL - kR

_g_grid = np.linspace(0.01, 4.0, 120)
_b_grid = np.linspace(-6.0, 6.0, 160)
_GG, _BB = np.meshgrid(_g_grid, _b_grid, indexing="ij")
_AA = _fp_exact(_GG, _BB)
_fp_interp = RegularGridInterpolator((_g_grid, _b_grid), _AA, bounds_error=False, fill_value=None)

# interpolate fixed points from lookup table
def fp_asym_lut(g, b):
    gc = np.clip(g, 0.01, 4.0)
    bc = np.clip(b, -6.0, 6.0)
    return _fp_interp(np.column_stack([gc.ravel(), bc.ravel()])).reshape(g.shape)

_tg = np.array([0.4, 1.0, 1.8]); _tb = np.array([-0.5, 0.3, 1.0])
_err = np.max(np.abs(fp_asym_lut(_tg, _tb) - _fp_exact(_tg, _tb)))
print(f"LUT built in {time.time()-t0:.2f}s (max abs error vs 300-iter exact = {_err:.2e})")

def _partial_r_quad(x, y, z):
    A = np.column_stack([np.ones_like(z), z, z ** 2])
    bx, *_ = np.linalg.lstsq(A, x, rcond=None)
    by, *_ = np.linalg.lstsq(A, y, rcond=None)
    rx, ry = x - A @ bx, y - A @ by
    sx, sy = np.std(rx), np.std(ry)
    if sx < 1e-9 or sy < 1e-9:
        return 0.0
    return float(np.dot(rx - rx.mean(), ry - ry.mean()) / (len(rx) * sx * sy))

def group_agr(d_1d, agr_1d):
    right = d_1d < 0
    nr, nl = right.sum(), (~right).sum()
    agrR = float(agr_1d[right].mean()) if nr >= 3 else 0.5
    agrL = float(agr_1d[~right].mean()) if nl >= 3 else 0.97
    return agrR, agrL

def summary_stats(d, cA, cN, agrR=0.5, agrL=0.97):
    def sc(x, y):
        sx, sy = np.std(x), np.std(y)
        if sx < 1e-9 or sy < 1e-9: return 0.0
        return float(np.dot(x - x.mean(), y - y.mean()) / (len(x) * sx * sy))
    cNL = (cA + cN) / 2.0
    med = np.median(cNL)
    lo, hi = cNL < med, cNL >= med
    dm = d - d.mean(); dsd = np.std(d, ddof=0)
    skew_d = float(np.mean((dm / max(dsd, 1e-9)) ** 3))
    return np.array([
        d.mean(), d.std(ddof=1), skew_d, float(np.mean(d < 0)),
        cA.mean(), cA.std(ddof=1), cN.mean(), cN.std(ddof=1),
        sc(np.abs(d), cA), sc(np.abs(d), cN), sc(cA, cN), sc(d, cNL),
        _partial_r_quad(d, cA, np.abs(d)),
        d[lo].std(ddof=1) if lo.sum() > 2 else 0.25,
        d[hi].std(ddof=1) if hi.sum() > 2 else 0.20,
        float(np.mean(d[lo] < 0)) if lo.sum() > 0 else 0.1,
        float(np.mean(d[hi] < 0)) if hi.sum() > 0 else 0.05,
        agrR, agrL,
    ])

def gmm2_delta_bic(x):
    x = np.asarray(x, float); n = len(x)
    ll1 = np.sum(stats.norm.logpdf(x, x.mean(), max(x.std(ddof=0), 1e-6)))
    bic1 = 2 * np.log(n) - 2 * ll1
    best_ll2 = -np.inf
    for q_init in [(0.2, 0.7), (0.35, 0.8)]:
        mu = np.array([np.quantile(x, q_init[0]), np.quantile(x, q_init[1])])
        sd = np.array([max(x.std() * 0.7, 1e-3), max(x.std() * 0.7, 1e-3)])
        pi = np.array([0.3, 0.7])
        for _ in range(30):
            l0 = np.log(max(pi[0], 1e-9)) + stats.norm.logpdf(x, mu[0], sd[0])
            l1 = np.log(max(pi[1], 1e-9)) + stats.norm.logpdf(x, mu[1], sd[1])
            m = np.maximum(l0, l1)
            lse = m + np.log(np.exp(l0 - m) + np.exp(l1 - m))
            ll = np.sum(lse)
            r1 = np.exp(l1 - lse); r0 = 1.0 - r1
            n0, n1 = max(r0.sum(), 1e-6), max(r1.sum(), 1e-6)
            pi = np.array([n0 / n, n1 / n])
            mu = np.array([np.sum(r0 * x) / n0, np.sum(r1 * x) / n1])
            sd = np.array([np.sqrt(max(np.sum(r0 * (x - mu[0])**2) / n0, 1e-6)),
                           np.sqrt(max(np.sum(r1 * (x - mu[1])**2) / n1, 1e-6))])
        if ll > best_ll2: best_ll2 = ll
    return float(bic1 - (5 * np.log(n) - 2 * best_ll2))

def dip_approx(x):
    xs = np.sort(np.asarray(x, float)); n = len(xs)
    cdf = np.arange(1, n + 1) / n
    grid = np.linspace(xs[0], xs[-1], 40)
    mode_x = grid[np.argmax(stats.gaussian_kde(xs)(grid))]
    left = xs <= mode_x
    def gcm(xv, yv):
        if len(xv) < 2: return yv
        pts = [(xv[0], yv[0])]
        for xi, yi in zip(xv[1:], yv[1:]):
            while len(pts) >= 2:
                x1, y1 = pts[-2]; x2, y2 = pts[-1]
                if (x2 - x1) * (yi - y1) - (y2 - y1) * (xi - x1) <= 0: pts.pop()
                else: break
            pts.append((xi, yi))
        return np.interp(xv, [p[0] for p in pts], [p[1] for p in pts])
    d_l = float(np.max(np.abs(cdf[left] - gcm(xs[left], cdf[left])))) if left.sum() >= 2 else 0.0
    d_r = float(np.max(np.abs(cdf[~left] + gcm(xs[~left], -cdf[~left])))) if (~left).sum() >= 2 else 0.0
    return 0.5 * max(d_l, d_r)

def postdiction_stats(d, cA, cN):
    dip = dip_approx(d); dbic = gmm2_delta_bic(d)
    right = d < 0
    dd = float((cA[~right].mean() - cA[right].mean()) / np.sqrt(0.5 * (cA[~right].var(ddof=1) + cA[right].var(ddof=1)))) if (right.sum() >= 2 and (~right).sum() >= 2) else 0.0
    cNL = (cA + cN) / 2.0
    q = np.quantile(cNL, 0.2)
    return np.array([dip, dbic, dd, float(np.mean(d[cNL < q] < 0))])

BOUNDS = {
    "M1": [(-1.5, 0.5), (0.02, 0.6), (0.0, 2.5), (0.05, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60), (0.3, 2.5), (0.1, 1.0)],
    "M2": [(-1.5, 0.5), (0.02, 0.6), (0.0, 2.5), (0.0, 0.0), (0.05, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60), (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.0, 2.0), (0.05, 1.0), (0.05, 1.0)],
    "M2p": [(-1.5, 0.5), (0.02, 0.6), (0.0, 2.5), (-3.0, 3.0), (0.05, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60), (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.0, 2.0), (0.05, 1.0), (0.05, 1.0)],
    "M3": [(-1.5, 0.5), (0.02, 0.6), (0.04, 0.45), (0.15, 0.90), (0.3, 2.5), (0.05, 1.0), (0.2, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60), (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.0, 2.0), (0.05, 1.0), (0.05, 1.0)],
    "M4": [(-1.5, 0.5), (0.02, 0.6), (0.04, 0.45), (0.15, 0.90), (0.3, 2.5), (0.05, 1.0), (0.2, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60), (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.0, 2.0), (0.05, 1.0), (0.05, 1.0), (0.0, 0.95)],
    "M4_pars": [(-1.5, 0.5), (0.04, 0.45), (0.15, 0.90), (0.3, 2.5), (0.05, 1.0), (0.2, 1.5), (0.05, 0.35), (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.05, 1.0), (0.05, 1.0), (0.0, 0.95)],
    "M4_skew": [(-1.5, 0.5), (0.02, 0.6), (0.04, 0.45), (0.15, 0.90), (0.3, 2.5), (0.05, 1.0), (0.2, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60), (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.0, 2.0), (0.05, 1.0), (0.05, 1.0), (0.0, 0.95), (-10.0, 0.0)],
}
K_FREE = {"M1": 9, "M2": 13, "M2p": 14, "M3": 16, "M4": 17, "M4_pars": 13, "M4_skew": 18}
M4_PARS_NAMES = ["mu_logg", "pi_low", "kappa", "b0_high", "sd_b", "sd_b_low", "sigma_task", "k_att", "k_num", "b_A", "sd_bA", "sd_bN", "rho_bAN"]

def expand_theta(th_1d, model):
    if model == "M4_pars":
        return np.array([
            th_1d[0], 0.14, th_1d[1], th_1d[2], th_1d[3], th_1d[4], th_1d[5],
            th_1d[6], 0.08, 0.25, th_1d[7], th_1d[8], th_1d[9], 0.64, th_1d[10], th_1d[11], th_1d[12]
        ])
    return th_1d

# simulate single population draw
def simulate_one(theta, model, n_pop, seed):
    r_ = np.random.default_rng(seed)
    th = expand_theta(theta, model)
    g = np.exp(r_.normal(th[0], th[1], n_pop))
    Eg = np.exp(th[0] + 0.5 * th[1] ** 2)
    if model == "M1":
        bL = r_.normal(th[2], th[3], n_pop)
        a_lang = fp_asym_lut(g, bL)
        a_att = np.abs(a_lang); a_num = np.abs(a_lang)
        s_task, s_state, kL, kA, kN = th[4], th[5], th[6], th[7], th[8]
    elif model in ("M2", "M2p"):
        b0, b1, sd_b = th[2], th[3], th[4]
        bL = r_.normal(b0 + (0.0 if model == "M2" else b1 * (g - Eg)), sd_b, n_pop)
        bA = r_.normal(th[10], th[12], n_pop)
        bN = r_.normal(th[11], th[13], n_pop)
        a_lang = fp_asym_lut(g, bL); a_att = fp_asym_lut(g, bA); a_num = fp_asym_lut(g, bN)
        s_task, s_state, kL, kA, kN = th[5], th[6], th[7], th[8], th[9]
    elif model == "M3":
        low = r_.random(n_pop) < th[2]
        g_eff = g * np.where(low, th[3], 1.0)
        bL = np.where(low, r_.normal(0.0, th[6], n_pop), r_.normal(th[4], th[5], n_pop))
        bA = r_.normal(th[12], th[14], n_pop)
        bN = r_.normal(th[13], th[15], n_pop)
        a_lang = fp_asym_lut(g_eff, bL); a_att = fp_asym_lut(g_eff, bA); a_num = fp_asym_lut(g_eff, bN)
        s_task, s_state, kL, kA, kN = th[7], th[8], th[9], th[10], th[11]
    else:
        low = r_.random(n_pop) < th[2]
        g_eff = g * np.where(low, th[3], 1.0)
        if model == "M4_skew":
            alpha = th[17]
            delta = alpha / np.sqrt(1.0 + alpha * alpha)
            u0 = r_.standard_normal(n_pop); u1 = r_.standard_normal(n_pop)
            bL_high = th[4] + th[5] * (delta * np.abs(u0) + np.sqrt(1.0 - delta * delta) * u1)
        else:
            bL_high = r_.normal(th[4], th[5], n_pop)
        bL = np.where(low, r_.normal(0.0, th[6], n_pop), bL_high)
        u_ = r_.standard_normal(n_pop); v_ = r_.standard_normal(n_pop)
        rho = th[16]
        bA = th[12] + th[14] * u_
        bN = th[13] + th[15] * (rho * u_ + np.sqrt(max(1.0 - rho * rho, 0.0)) * v_)
        a_lang = fp_asym_lut(g_eff, bL); a_att = fp_asym_lut(g_eff, bA); a_num = fp_asym_lut(g_eff, bN)
        s_task, s_state, kL, kA, kN = th[7], th[8], th[9], th[10], th[11]
    tasks = (kL * a_lang)[:, None] + r_.normal(0.0, s_task, (n_pop, 6))
    d = tasks.mean(axis=1)
    cA = kA * a_att + r_.normal(0.0, s_state + s_task / np.sqrt(6), n_pop)
    cN = kN * a_num + r_.normal(0.0, s_state + s_task / np.sqrt(6), n_pop)
    agr = (np.sign(tasks) == np.sign(d)[:, None]).mean(axis=1)
    agrR, agrL = group_agr(d, agr)
    return d, cA, cN, agrR, agrL

def compute_subset_stats(idx, n_boot=150, seed=101):
    d_s, a_s, n_s, ag_s = d_obs[idx], cA_obs[idx], cN_obs[idx], agr_obs[idx]
    aR, aL = group_agr(d_s, ag_s)
    S = summary_stats(d_s, a_s, n_s, aR, aL)
    P = postdiction_stats(d_s, a_s, n_s)
    rr = np.random.default_rng(seed)
    B = np.empty((n_boot, 19))
    for b in range(n_boot):
        ii = rr.integers(0, len(idx), len(idx))
        rR, rL = group_agr(d_s[ii], ag_s[ii])
        B[b] = summary_stats(d_s[ii], a_s[ii], n_s[ii], rR, rL)
    sds = np.maximum(B.std(axis=0, ddof=1), 1e-3)
    return S, P, sds

# fit circuit parameters via de and local abc
def fit_de_local_abc(model, target_S, sds, n_pop, maxiter=25, popsize=6, n_local=800, n_keep=100, seed=42):
    bnds = BOUNDS[model]
    lo = np.array([b[0] for b in bnds]); hi = np.array([b[1] for b in bnds])
    def obj(th):
        d1, a1, n1, r1, l1 = simulate_one(th, model, n_pop, seed + 1000)
        d2, a2, n2, r2, l2 = simulate_one(th, model, n_pop, seed + 2000)
        s1 = summary_stats(d1, a1, n1, r1, l1)
        s2 = summary_stats(d2, a2, n2, r2, l2)
        return 0.5 * (float(np.sqrt(np.mean(((s1 - target_S) / sds) ** 2))) +
                      float(np.sqrt(np.mean(((s2 - target_S) / sds) ** 2))))
    res = differential_evolution(obj, bnds, maxiter=maxiter, popsize=popsize, tol=0.03, seed=seed, polish=False)
    th_best = res.x; best_dist = float(res.fun)
    rr = np.random.default_rng(seed + 9999)
    span = (hi - lo) * 0.12
    cand = np.clip(th_best[None, :] + rr.normal(0.0, span[None, :], (n_local, len(lo))), lo, hi)
    dists = np.empty(n_local)
    for k in range(n_local):
        d, cA, cN, aR, aL = simulate_one(cand[k], model, n_pop, seed + 20000 + k)
        s_sim = summary_stats(d, cA, cN, aR, aL)
        dists[k] = np.sqrt(np.mean(((s_sim - target_S) / sds) ** 2))
    post = cand[np.argsort(dists)[:n_keep]]
    return th_best, best_dist, post

def pp_eval(post, model, target_S, target_P, n_pop, seed=555):
    M = len(post)
    S_pp = np.empty((M, 19)); P_pp = np.empty((M, 4))
    for k in range(M):
        d, cA, cN, aR, aL = simulate_one(post[k], model, n_pop, seed + k)
        S_pp[k] = summary_stats(d, cA, cN, aR, aL)
        P_pp[k] = postdiction_stats(d, cA, cN)
    s_mu, s_sd = S_pp.mean(axis=0), np.maximum(S_pp.std(axis=0, ddof=1), 1e-4)
    p_mu, p_sd = P_pp.mean(axis=0), np.maximum(P_pp.std(axis=0, ddof=1), 1e-4)
    z_s = (s_mu - target_S) / s_sd; z_p = (p_mu - target_P) / p_sd
    return {
        "pp_z": [float(x) for x in z_s],
        "max_abs_z": float(np.max(np.abs(z_s))), "mean_abs_z": float(np.mean(np.abs(z_s))),
        "n_z_below_2": int(np.sum(np.abs(z_s) < 2.0)),
        "skew_abs_z": float(abs(z_s[2])), "partial_r_abs_z": float(abs(z_s[12])),
        "ppost_z": [float(x) for x in z_p],
        "ppost_mean_abs_z": float(np.mean(np.abs(z_p))), "ppost_max_abs_z": float(np.max(np.abs(z_p))),
        "dbic_abs_z": float(abs(z_p[1])),
    }

# run full-sample m4 extension diagnostics
S_full, P_full, sds_full = compute_subset_stats(np.arange(N_POP), n_boot=250, seed=2026)

print("=== Fitting M4_pars (k=13) and M4_skew (k=18) on full sample (n=247) ===")
ext_results = {}
for m_ext, sd_seed in [("M4_pars", 3101), ("M4_skew", 3201)]:
    th_b, dist_b, post = fit_de_local_abc(m_ext, S_full, sds_full, N_POP, maxiter=45, popsize=8, n_local=1500, n_keep=150, seed=sd_seed)
    pp = pp_eval(post, m_ext, S_full, P_full, N_POP, seed=sd_seed + 500)
    ext_results[m_ext] = {
        "k": K_FREE[m_ext], "best_fit_distance": dist_b,
        "best_fit_theta": [float(x) for x in th_b],
        "post_mean": [float(x) for x in post.mean(axis=0)],
        "post_sd": [float(x) for x in post.std(axis=0, ddof=1)],
        "ci_lo": [float(x) for x in np.percentile(post, 2.5, axis=0)],
        "ci_hi": [float(x) for x in np.percentile(post, 97.5, axis=0)],
        **pp,
    }
    print(f"  {m_ext} (k={K_FREE[m_ext]}): dist={dist_b:.2f}, max|z|={pp['max_abs_z']:.2f}, <2={pp['n_z_below_2']}/19, "
          f"skew|z|={pp['skew_abs_z']:.2f}, partial|z|={pp['partial_r_abs_z']:.2f}, post_mean|z|={pp['ppost_mean_abs_z']:.2f}, dbic|z|={pp['dbic_abs_z']:.2f} ({time.time()-t0:.1f}s)")

print("=== Running 3-setting synthetic parameter recovery for M4_pars (k=13) ===")
rec_pars = []
base_p = np.array(ext_results["M4_pars"]["post_mean"])
lo_p = np.array([b[0] for b in BOUNDS["M4_pars"]]); hi_p = np.array([b[1] for b in BOUNDS["M4_pars"]])
gt_settings = [
    ("A", np.clip(base_p * np.array([1.0, 0.80, 0.90, 0.95, 1.0, 1.0, 1.0, 0.95, 0.95, 0.95, 1.0, 1.0, 0.85]), lo_p, hi_p)),
    ("B", np.clip(base_p, lo_p, hi_p)),
    ("C", np.clip(base_p * np.array([1.0, 1.20, 1.15, 1.05, 1.0, 1.0, 1.0, 1.05, 1.05, 1.05, 1.0, 1.0, 1.10]), lo_p, hi_p)),
]
cov_counts = np.zeros(len(M4_PARS_NAMES), dtype=int)
for s_idx, (sname, th_true) in enumerate(gt_settings):
    d_s, cA_s, cN_s, aR_s, aL_s = simulate_one(th_true, "M4_pars", N_POP, 7000 + s_idx)
    S_syn = summary_stats(d_s, cA_s, cN_s, aR_s, aL_s)
    _, dist_syn, post_syn = fit_de_local_abc("M4_pars", S_syn, sds_full, N_POP, maxiter=30, popsize=6, n_local=1000, n_keep=100, seed=7100 + s_idx)
    c_lo = np.percentile(post_syn, 2.5, axis=0); c_hi = np.percentile(post_syn, 97.5, axis=0)
    cov = (th_true >= c_lo) & (th_true <= c_hi)
    cov_counts += cov.astype(int)
    rec_pars.append({
        "setting": sname, "n_covered": int(cov.sum()), "k": 13, "best_fit_distance": float(dist_syn),
        "pi_low_mae": float(abs(post_syn[:, 1].mean() - th_true[1])),
        "kappa_mae": float(abs(post_syn[:, 2].mean() - th_true[2])),
        "rho_bAN_mae": float(abs(post_syn[:, 12].mean() - th_true[12])),
    })
    print(f"  M4_pars Recovery {sname}: {int(cov.sum())}/13 covered, pi_low MAE={rec_pars[-1]['pi_low_mae']:.3f}, kappa MAE={rec_pars[-1]['kappa_mae']:.3f}, rho MAE={rec_pars[-1]['rho_bAN_mae']:.3f} ({time.time()-t0:.1f}s)")

ext_results["M4_pars_recovery"] = {
    "settings": rec_pars,
    "mean_covered": float(np.mean([r["n_covered"] for r in rec_pars])),
    "pct_covered": float(np.mean([r["n_covered"] / 13.0 for r in rec_pars])),
    "weak_params": [M4_PARS_NAMES[i] for i in range(13) if cov_counts[i] <= 1],
    "mean_mae_pi_low": float(np.mean([r["pi_low_mae"] for r in rec_pars])),
    "mean_mae_kappa": float(np.mean([r["kappa_mae"] for r in rec_pars])),
    "mean_mae_rho_bAN": float(np.mean([r["rho_bAN_mae"] for r in rec_pars])),
}

print("=== Running Stratified 5-Fold Out-of-Sample CV across all 7 models ===")
# run stratified 5-fold circuit cv
rr_cv = np.random.default_rng(20261202)
idx0 = np.where(y_obs == 0)[0].copy(); idx1 = np.where(y_obs == 1)[0].copy()
rr_cv.shuffle(idx0); rr_cv.shuffle(idx1)
f0 = np.array_split(idx0, 5); f1 = np.array_split(idx1, 5)
folds = []
for k in range(5):
    te = np.sort(np.concatenate([f0[k], f1[k]]))
    mask = np.ones(N_POP, dtype=bool); mask[te] = False
    folds.append((np.where(mask)[0], te))

MODELS_CV = ["M1", "M2", "M2p", "M3", "M4", "M4_pars", "M4_skew"]
cv_folds_out = {m: [] for m in MODELS_CV}

for f_i, (tr, te) in enumerate(folds):
    S_tr, _, sds_tr = compute_subset_stats(tr, n_boot=120, seed=8000 + f_i)
    S_te, _, sds_te = compute_subset_stats(te, n_boot=120, seed=8100 + f_i)
    for m in MODELS_CV:
        _, tr_dist, post_tr = fit_de_local_abc(m, S_tr, sds_tr, len(tr), maxiter=22, popsize=6, n_local=600, n_keep=80, seed=9000 + f_i * 100 + MODELS_CV.index(m))
        S_pp = np.empty((len(post_tr), 19))
        for j in range(len(post_tr)):
            d_t, a_t, n_t, aR_t, aL_t = simulate_one(post_tr[j], m, len(te), 9500 + f_i * 1000 + j)
            S_pp[j] = summary_stats(d_t, a_t, n_t, aR_t, aL_t)
        s_mu = S_pp.mean(axis=0); s_sd = np.maximum(S_pp.std(axis=0, ddof=1), 1e-4)
        z_te = np.abs((s_mu - S_te) / s_sd)
        rms_te = float(np.sqrt(np.mean(((s_mu - S_te) / sds_te) ** 2)))
        cv_folds_out[m].append({
            "fold": f_i + 1, "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_dist": float(tr_dist), "test_rms_dist": rms_te,
            "test_mean_abs_z": float(np.mean(z_te)), "test_max_abs_z": float(np.max(z_te)),
            "test_n_below2": int(np.sum(z_te < 2.0)),
            "test_abs_z_vec": [float(x) for x in z_te],
        })
    print(f"  Fold {f_i+1}/5 done ({time.time()-t0:.1f}s): " +
          ", ".join(f"{m}:{cv_folds_out[m][-1]['test_rms_dist']:.2f}" for m in MODELS_CV))

wins_rms = {m: 0 for m in MODELS_CV}; wins_z = {m: 0 for m in MODELS_CV}
for f_i in range(5):
    wins_rms[min(MODELS_CV, key=lambda m: cv_folds_out[m][f_i]["test_rms_dist"])] += 1
    wins_z[min(MODELS_CV, key=lambda m: cv_folds_out[m][f_i]["test_mean_abs_z"])] += 1

cv_summary = {}
for m in MODELS_CV:
    rmss = [r["test_rms_dist"] for r in cv_folds_out[m]]
    mzs = [r["test_mean_abs_z"] for r in cv_folds_out[m]]
    maxzs = [r["test_max_abs_z"] for r in cv_folds_out[m]]
    nb2 = [r["test_n_below2"] for r in cv_folds_out[m]]
    per_stat_z = np.mean([r["test_abs_z_vec"] for r in cv_folds_out[m]], axis=0)
    cv_summary[m] = {
        "k": K_FREE[m],
        "rms_mean": float(np.mean(rmss)), "rms_sd": float(np.std(rmss, ddof=1)),
        "mean_abs_z_mean": float(np.mean(mzs)), "mean_abs_z_sd": float(np.std(mzs, ddof=1)),
        "max_abs_z_mean": float(np.mean(maxzs)), "n_below2_mean": float(np.mean(nb2)),
        "wins_rms": wins_rms[m], "wins_mean_z": wins_z[m],
        "per_stat_mean_abs_z": [float(x) for x in per_stat_z],
    }

print("\n=== 5-FOLD STRATIFIED CV SUMMARY ===")
for m in MODELS_CV:
    s = cv_summary[m]
    print(f"  {m:8s} (k={s['k']:2d}): RMS={s['rms_mean']:.2f}±{s['rms_sd']:.2f}, mean|z|={s['mean_abs_z_mean']:.2f}±{s['mean_abs_z_sd']:.2f}, "
          f"<2={s['n_below2_mean']:.1f}/19, wins(RMS)={s['wins_rms']}/5, wins(|z|)={s['wins_mean_z']}/5")

out_all = {
    "m4_extensions": ext_results,
    "cv5_summary": cv_summary,
    "cv5_folds": cv_folds_out,
    "elapsed_sec": float(time.time() - t0),
}
with open(ROOT / "outputs" / "11b_circuit_cv_and_m4_ext.json", "w") as fp:
    json.dump(out_all, fp, indent=2)
print(f"Saved outputs/11b_circuit_cv_and_m4_ext.json in {time.time()-t0:.1f}s!")
