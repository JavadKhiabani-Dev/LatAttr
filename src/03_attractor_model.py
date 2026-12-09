#!/usr/bin/env python3
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
import diptest

STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"
SMC_MODEL = sys.argv[2] if len(sys.argv) > 2 else "M3"
ROOT = Path(__file__).resolve().parent.parent
SMCFILE = ROOT / "outputs" / ("03_smc_%s.json" % SMC_MODEL)
rng = np.random.default_rng(20261128)
f = pd.read_csv(ROOT / "data" / "features.csv")

d_obs = f["DER_lang_direction"].to_numpy(float)
att_obs = f["DER_att_commit"].to_numpy(float)
num_obs = f["DER_num_commit"].to_numpy(float)

JS, JC = 1.0, 0.55
PHI = np.tanh
m0 = np.isfinite(d_obs) & np.isfinite(att_obs) & np.isfinite(num_obs)
N_POP = int(m0.sum())
d_o, a_o, n_o = d_obs[m0], att_obs[m0], num_obs[m0]
lab_all = f["LABEL_MMHC2"].to_numpy()

PARAMS = {
    "M1":  ["mu_logg", "sd_logg", "mu_b", "sd_b", "sigma_task", "sigma_state", "k_lang", "k_att", "k_num"],
    "M2":  ["mu_logg", "sd_logg", "b0", "b1", "sd_b", "sigma_task", "sigma_state", "k_lang", "k_att", "k_num",
            "b_A", "b_N", "sd_bA", "sd_bN"],
    "M2p": ["mu_logg", "sd_logg", "b0", "b1", "sd_b", "sigma_task", "sigma_state", "k_lang", "k_att", "k_num",
            "b_A", "b_N", "sd_bA", "sd_bN"],
    "M3":  ["mu_logg", "sd_logg", "pi_low", "kappa", "b0_high", "sd_b", "sd_b_low", "sigma_task", "sigma_state",
            "k_lang", "k_att", "k_num", "b_A", "b_N", "sd_bA", "sd_bN"],
    "M4":  ["mu_logg", "sd_logg", "pi_low", "kappa", "b0_high", "sd_b", "sd_b_low", "sigma_task", "sigma_state",
            "k_lang", "k_att", "k_num", "b_A", "b_N", "sd_bA", "sd_bN", "rho_bAN"],
}
K_FREE = {"M1": 9, "M2": 13, "M2p": 14, "M3": 16, "M4": 17}
out = {"structure": {"J_s": JS, "J_c": JC, "phi": "tanh", "N_full": 200, "n_complete": N_POP,
                     "param_sets": PARAMS, "free_parameter_counts": K_FREE,
                     "free_parameter_note": "M2: b1 fixed to 0 (13 free of 14 named)"}}

# full rnn fixed point solver
def full_rnn_fp(g, b, N=200, seed=0, disorder=0.05):
    r_ = np.random.default_rng(seed)
    n = N // 2
    W = np.zeros((N, N))
    W[:n, :n] = g * JS / n
    W[n:, n:] = g * JS / n
    W[:n, n:] = -g * JC / n
    W[n:, :n] = -g * JC / n
    W += r_.standard_normal((N, N)) * disorder / np.sqrt(n)
    Iin = np.concatenate([np.full(n, b / 2.0), np.full(n, -b / 2.0)])
    x = np.zeros(N)
    for _ in range(600):
        x = x + 0.3 * (-x + PHI(W @ x + Iin))
    return x[:n].mean() - x[n:].mean()

def mf_fp_scalar(g, b, n_iter=600):
    kL, kR = 0.0, 0.0
    for _ in range(n_iter):
        nL = -kL + PHI(g * (JS * kL - JC * kR) + b / 2.0)
        nR = -kR + PHI(g * (JS * kR - JC * kL) - b / 2.0)
        kL += 0.3 * nL; kR += 0.3 * nR
    return kL - kR

def run_validation():
    val = []
    for g in [0.4, 0.8, 1.2, 1.6, 2.0, 2.4]:
        for b in [-0.5, 0.0, 0.5, 1.0]:
            fr = float(np.mean([full_rnn_fp(g, b, seed=s) for s in range(3)]))
            mf = mf_fp_scalar(g, b)
            val.append({"g": g, "b": b, "full_rnn_asym": fr, "meanfield_asym": float(mf),
                        "abs_dev": float(abs(fr - mf))})
    return val

val = run_validation()
out["validation_rnn_vs_meanfield"] = val
out["validation_max_abs_dev"] = float(max(v["abs_dev"] for v in val))
out["validation_note"] = ("two-population rate network realizing tau*dx=-x+phi(Jx+Bu) "
                          "(N/2+N/2 units, within-population g*J_s/(N/2), cross-inhibition "
                          "-g*J_c/(N/2), inputs +/- b/2, disorder 0.05/sqrt(N/2)) vs the "
                          "two-population mean field")
print("[stage] validation max dev =", round(out["validation_max_abs_dev"], 4), flush=True)

def fp_asym_big(g, b):
    kL = np.zeros_like(g); kR = np.zeros_like(g)
    for _ in range(300):
        nL = -kL + PHI(g * (JS * kL - JC * kR) + b / 2.0)
        nR = -kR + PHI(g * (JS * kR - JC * kL) - b / 2.0)
        kL = kL + 0.4 * nL; kR = kR + 0.4 * nR
    return kL - kR

# simulate population trajectories
def simulate_pop(thetas, model, seed=0):
    T = thetas.shape[0]
    r_ = np.random.default_rng(seed)
    rep = np.repeat
    g = np.exp(r_.normal(rep(thetas[:, 0], N_POP), rep(thetas[:, 1], N_POP)))
    Eg = np.exp(thetas[:, 0] + thetas[:, 1] ** 2 / 2)
    if model == "M1":
        bL = r_.normal(rep(thetas[:, 2], N_POP), rep(thetas[:, 3], N_POP))
        a_lang = fp_asym_big(g, bL)
        a_att = np.abs(a_lang); a_num = np.abs(a_lang)
        s_task, s_state = thetas[:, 4], thetas[:, 5]
        kL_, kA_, kN_ = thetas[:, 6], thetas[:, 7], thetas[:, 8]
    elif model in ("M2", "M2p"):
        b0, b1, sd_b = thetas[:, 2], thetas[:, 3], thetas[:, 4]
        if model == "M2":
            bL = r_.normal(rep(b0, N_POP), rep(sd_b, N_POP))
        else:
            bL = r_.normal(rep(b0, N_POP) + rep(b1, N_POP) * (g - rep(Eg, N_POP)), rep(sd_b, N_POP))
        bA = r_.normal(rep(thetas[:, 10], N_POP), rep(thetas[:, 12], N_POP))
        bN = r_.normal(rep(thetas[:, 11], N_POP), rep(thetas[:, 13], N_POP))
        a_lang = fp_asym_big(g, bL); a_att = fp_asym_big(g, bA); a_num = fp_asym_big(g, bN)
        s_task, s_state = thetas[:, 5], thetas[:, 6]
        kL_, kA_, kN_ = thetas[:, 7], thetas[:, 8], thetas[:, 9]
    elif model == "M3":
        pi_low, kappa = thetas[:, 2], thetas[:, 3]
        low = r_.random(T * N_POP) < rep(pi_low, N_POP)
        g_eff = g * np.where(low, rep(kappa, N_POP), 1.0)
        bL = np.where(low,
                      r_.normal(0.0, 1.0, T * N_POP) * rep(thetas[:, 6], N_POP),
                      r_.normal(rep(thetas[:, 4], N_POP), rep(thetas[:, 5], N_POP)))
        bA = r_.normal(rep(thetas[:, 12], N_POP), rep(thetas[:, 14], N_POP))
        bN = r_.normal(rep(thetas[:, 13], N_POP), rep(thetas[:, 15], N_POP))
        a_lang = fp_asym_big(g_eff, bL); a_att = fp_asym_big(g_eff, bA); a_num = fp_asym_big(g_eff, bN)
        s_task, s_state = thetas[:, 7], thetas[:, 8]
        kL_, kA_, kN_ = thetas[:, 9], thetas[:, 10], thetas[:, 11]
    else:
        pi_low, kappa = thetas[:, 2], thetas[:, 3]
        low = r_.random(T * N_POP) < rep(pi_low, N_POP)
        g_eff = g * np.where(low, rep(kappa, N_POP), 1.0)
        bL = np.where(low,
                      r_.normal(0.0, 1.0, T * N_POP) * rep(thetas[:, 6], N_POP),
                      r_.normal(rep(thetas[:, 4], N_POP), rep(thetas[:, 5], N_POP)))
        u_ = r_.standard_normal(T * N_POP)
        v_ = r_.standard_normal(T * N_POP)
        rho = rep(thetas[:, 16], N_POP)
        bA = rep(thetas[:, 12], N_POP) + rep(thetas[:, 14], N_POP) * u_
        bN = rep(thetas[:, 13], N_POP) + rep(thetas[:, 15], N_POP) * (rho * u_ + np.sqrt(np.clip(1 - rho ** 2, 0, 1)) * v_)
        a_lang = fp_asym_big(g_eff, bL); a_att = fp_asym_big(g_eff, bA); a_num = fp_asym_big(g_eff, bN)
        s_task, s_state = thetas[:, 7], thetas[:, 8]
        kL_, kA_, kN_ = thetas[:, 9], thetas[:, 10], thetas[:, 11]
    st, tk = rep(s_state, N_POP), rep(s_task, N_POP)
    tasks = (rep(kL_, N_POP) * a_lang)[:, None] * np.ones((1, 6)) \
        + r_.normal(0, 1, (T * N_POP, 6)) * tk[:, None]
    tasks = tasks.reshape(T, N_POP, 6)
    d = tasks.mean(axis=2)
    cA = rep(kA_, N_POP) * a_att + r_.normal(0, 1, T * N_POP) * (st + tk / np.sqrt(6))
    cN = rep(kN_, N_POP) * a_num + r_.normal(0, 1, T * N_POP) * (st + tk / np.sqrt(6))
    sgn = np.sign(d)
    agr = (np.sign(tasks) == sgn[:, :, None]).mean(axis=2)
    return d, cA.reshape(T, N_POP), cN.reshape(T, N_POP), agr

def group_agr(d_1d, agr_1d):
    right = d_1d < 0
    nr, nl = right.sum(), (~right).sum()
    agrR = np.where(nr >= 3, np.where(right, agr_1d, 0.0).sum() / np.maximum(nr, 1), 0.5)
    agrL = np.where(nl >= 3, np.where(~right, agr_1d, 0.0).sum() / np.maximum(nl, 1), 0.97)
    return float(agrR), float(agrL)

def _partial_r_quad(x, y, z):
    def resid(v, c):
        A_ = np.column_stack([np.ones_like(c), c, c ** 2])
        beta, *_ = np.linalg.lstsq(A_, v, rcond=None)
        return v - A_ @ beta
    rx, ry = resid(x, z), resid(y, z)
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return 0.0
    return float(stats.pearsonr(rx, ry)[0])

# compute abc summary statistics
def summary_stats(d, cA, cN, agrR=0.5, agrL=0.97):
    def sc(x, y):
        sx, sy = np.std(x), np.std(y)
        return 0.0 if sx < 1e-9 or sy < 1e-9 else float(stats.pearsonr(x, y)[0])
    cNL = (cA + cN) / 2.0
    med = np.median(cNL)
    lo, hi = cNL < med, cNL >= med
    return np.array([
        d.mean(), d.std(ddof=1), stats.skew(d), np.mean(d < 0),
        cA.mean(), cA.std(ddof=1), cN.mean(), cN.std(ddof=1),
        sc(np.abs(d), cA), sc(np.abs(d), cN), sc(cA, cN), sc(d, cNL),
        _partial_r_quad(d, cA, np.abs(d)),
        d[lo].std(ddof=1), d[hi].std(ddof=1), np.mean(d[lo] < 0), np.mean(d[hi] < 0),
        agrR, agrL])

def postdiction_stats(d, cA, cN):
    dip = float(diptest.dipstat(d))
    g1 = GaussianMixture(1, covariance_type="full", random_state=0, n_init=5).fit(d.reshape(-1, 1))
    g2 = GaussianMixture(2, covariance_type="full", random_state=0, n_init=5).fit(d.reshape(-1, 1))
    dbic = float(g1.bic(d.reshape(-1, 1)) - g2.bic(d.reshape(-1, 1)))
    right = d < 0
    dd_ = (cA[~right].mean() - cA[right].mean()) / np.sqrt((cA[~right].var(ddof=1) + cA[right].var(ddof=1)) / 2)
    cNL = (cA + cN) / 2.0
    q = np.quantile(cNL, 0.2)
    return np.array([dip, dbic, dd_, float(np.mean(d[cNL < q] < 0))])

LANG_TASKS = ["LANG_SENTCORE_PROD", "LANG_SENTCORE_LISN", "LANG_SENTCORE_READ",
              "LANG_SENTHUBS_PROD", "LANG_SENTHUBS_LISN", "LANG_SENTHUBS_READ"]
_T = f[LANG_TASKS].to_numpy(float)
_comp = np.nanmean(_T, axis=1)
_agr = (np.sign(_T) == np.sign(_comp)[:, None]).astype(float)
_agr = np.where(np.isnan(_T), np.nan, _agr)
_agr_person = np.nanmean(_agr, axis=1)
_right = (_comp < 0) & m0
_left = (_comp >= 0) & m0
AGR_R = float(np.nanmean(_agr_person[_right]))
AGR_L = float(np.nanmean(_agr_person[_left]))
out["task_agreement"] = {"rightward": AGR_R, "leftward": AGR_L,
                         "n_rightward": int(_right.sum()), "n_leftward": int(_left.sum()),
                         "mean_neg_tasks_rightward": float(np.nansum(_T[_right] < 0, axis=1).mean())}

S_obs = summary_stats(d_o, a_o, n_o, AGR_R, AGR_L)
P_obs = postdiction_stats(d_o, a_o, n_o)
STAT_NAMES = ["mean_d", "sd_d", "skew_d", "pct_right_d", "mean_cA", "sd_cA", "mean_cN", "sd_cN",
              "r_absd_cA", "r_absd_cN", "r_cA_cN", "r_d_cNL", "partial_r_d_cA_given_absd",
              "sd_d_lowc", "sd_d_highc", "pctright_lowc", "pctright_highc",
              "task_agreement_rightward", "task_agreement_leftward"]
POST_NAMES = ["dip_d", "delta_bic_mix", "cohens_d_cA_left_vs_right", "pct_right_lowestQ"]
out["summary_stats_obs"] = S_obs.tolist(); out["summary_stat_names"] = STAT_NAMES
out["postdiction_obs"] = P_obs.tolist(); out["postdiction_stat_names"] = POST_NAMES

boot_stats = np.empty((300, 19))
_pers = _agr_person
for b_ in range(300):
    idx = rng.integers(0, len(d_o), len(d_o))
    dd_, aa_, nn_ = d_o[idx], a_o[idx], n_o[idx]
    cc = np.nanmean(_T[idx], axis=1)
    rr = cc < 0
    ar = float(np.nanmean(_pers[idx][rr])) if rr.sum() >= 3 else 0.5
    al = float(np.nanmean(_pers[idx][~rr])) if (~rr).sum() >= 3 else 0.97
    boot_stats[b_] = summary_stats(dd_, aa_, nn_, ar, al)
stat_sd = boot_stats.std(axis=0); stat_sd[stat_sd < 1e-6] = 1e-6

def sample_prior(model, n, r_):
    if model == "M1":
        th = np.empty((n, 9))
        th[:, 0] = r_.uniform(-1.5, 1.0, n); th[:, 1] = r_.uniform(0.05, 1.0, n)
        th[:, 2] = r_.uniform(-1.0, 2.0, n); th[:, 3] = r_.uniform(0.05, 1.5, n)
        th[:, 4] = r_.uniform(0.02, 0.4, n); th[:, 5] = r_.uniform(0.02, 0.6, n)
        th[:, 6:9] = r_.uniform(0.05, 3.0, (n, 3))
    elif model in ("M2", "M2p"):
        th = np.empty((n, 14))
        th[:, 0] = r_.uniform(-1.5, 1.0, n); th[:, 1] = r_.uniform(0.05, 1.0, n)
        th[:, 2] = r_.uniform(0.0, 2.0, n); th[:, 3] = r_.uniform(-1.5, 3.0, n)
        th[:, 4] = r_.uniform(0.05, 1.5, n)
        th[:, 5] = r_.uniform(0.02, 0.4, n); th[:, 6] = r_.uniform(0.02, 0.6, n)
        th[:, 7:10] = r_.uniform(0.05, 3.0, (n, 3))
        th[:, 10] = r_.uniform(0.2, 1.5, n); th[:, 11] = r_.uniform(0.2, 1.5, n)
        th[:, 12] = r_.uniform(0.05, 1.0, n); th[:, 13] = r_.uniform(0.05, 1.0, n)
        if model == "M2":
            th[:, 3] = 0.0
    elif model == "M4":
        th = np.empty((n, 17))
        th[:, :16] = sample_prior("M3", n, r_)
        th[:, 16] = r_.uniform(-0.3, 0.95, n)
    else:
        th = np.empty((n, 16))
        th[:, 0] = r_.uniform(-1.8, 0.6, n); th[:, 1] = r_.uniform(0.05, 1.0, n)
        th[:, 2] = r_.uniform(0.02, 0.35, n)
        th[:, 3] = r_.uniform(0.1, 0.9, n)
        th[:, 4] = r_.uniform(0.3, 2.0, n)
        th[:, 5] = r_.uniform(0.05, 1.4, n)
        th[:, 6] = r_.uniform(0.05, 1.2, n)
        th[:, 7] = r_.uniform(0.02, 0.4, n); th[:, 8] = r_.uniform(0.02, 0.6, n)
        th[:, 9:12] = r_.uniform(0.05, 3.0, (n, 3))
        th[:, 12] = r_.uniform(0.1, 1.5, n); th[:, 13] = r_.uniform(0.1, 1.5, n)
        th[:, 14] = r_.uniform(0.02, 1.0, n); th[:, 15] = r_.uniform(0.02, 1.0, n)
    return th

def clip_prior(model, th):
    th = th.copy()
    th[:, 0] = np.clip(th[:, 0], -1.5, 1.0); th[:, 1] = np.clip(th[:, 1], 0.05, 1.0)
    if model == "M1":
        th[:, 2] = np.clip(th[:, 2], -1.0, 2.0); th[:, 3] = np.clip(th[:, 3], 0.05, 1.5)
        th[:, 4] = np.clip(th[:, 4], 0.02, 0.4); th[:, 5] = np.clip(th[:, 5], 0.02, 0.6)
        th[:, 6:9] = np.clip(th[:, 6:9], 0.05, 3.0)
    elif model in ("M2", "M2p"):
        th[:, 2] = np.clip(th[:, 2], 0.0, 2.0); th[:, 3] = np.clip(th[:, 3], -1.5, 3.0)
        th[:, 4] = np.clip(th[:, 4], 0.05, 1.5)
        th[:, 5] = np.clip(th[:, 5], 0.02, 0.4); th[:, 6] = np.clip(th[:, 6], 0.02, 0.6)
        th[:, 7:10] = np.clip(th[:, 7:10], 0.05, 3.0)
        th[:, 10] = np.clip(th[:, 10], 0.2, 1.5); th[:, 11] = np.clip(th[:, 11], 0.2, 1.5)
        th[:, 12] = np.clip(th[:, 12], 0.05, 1.0); th[:, 13] = np.clip(th[:, 13], 0.05, 1.0)
        if model == "M2":
            th[:, 3] = 0.0
    elif model == "M4":
        base = clip_prior("M3", th[:, :16])
        return np.column_stack([base, np.clip(th[:, 16], -0.3, 0.95)])
    else:
        th[:, 0] = np.clip(th[:, 0], -1.8, 0.6)
        th[:, 2] = np.clip(th[:, 2], 0.02, 0.35); th[:, 3] = np.clip(th[:, 3], 0.1, 0.9)
        th[:, 4] = np.clip(th[:, 4], 0.3, 2.0)
        th[:, 5] = np.clip(th[:, 5], 0.05, 1.4); th[:, 6] = np.clip(th[:, 6], 0.05, 1.2)
        th[:, 7] = np.clip(th[:, 7], 0.02, 0.4); th[:, 8] = np.clip(th[:, 8], 0.02, 0.6)
        th[:, 9:12] = np.clip(th[:, 9:12], 0.05, 3.0)
        th[:, 12] = np.clip(th[:, 12], 0.1, 1.5); th[:, 13] = np.clip(th[:, 13], 0.1, 1.5)
        th[:, 14] = np.clip(th[:, 14], 0.02, 1.0); th[:, 15] = np.clip(th[:, 15], 0.02, 1.0)
    return th

BOUNDS = {
    "M1": [(-1.5, 1.0), (0.05, 1.0), (-1.0, 2.0), (0.05, 1.5), (0.02, 0.4), (0.02, 0.6), (0.05, 3.0), (0.05, 3.0), (0.05, 3.0)],
    "M2": [(-1.5, 1.0), (0.05, 1.0), (0.0, 2.0), (-1.5, 3.0), (0.05, 1.5), (0.02, 0.4), (0.02, 0.6),
           (0.05, 3.0), (0.05, 3.0), (0.05, 3.0), (0.2, 1.5), (0.2, 1.5), (0.05, 1.0), (0.05, 1.0)],
    "M2p": [(-1.5, 1.0), (0.05, 1.0), (0.0, 2.0), (-1.5, 3.0), (0.05, 1.5), (0.02, 0.4), (0.02, 0.6),
            (0.05, 3.0), (0.05, 3.0), (0.05, 3.0), (0.2, 1.5), (0.2, 1.5), (0.05, 1.0), (0.05, 1.0)],
    "M3": [(-1.8, 0.6), (0.05, 1.0), (0.02, 0.35), (0.1, 0.9), (0.3, 2.0), (0.05, 1.4), (0.05, 1.2),
           (0.02, 0.4), (0.02, 0.6), (0.05, 3.0), (0.05, 3.0), (0.05, 3.0), (0.1, 1.5), (0.1, 1.5),
           (0.02, 1.0), (0.02, 1.0)],
    "M4": [(-1.8, 0.6), (0.05, 1.0), (0.02, 0.35), (0.1, 0.9), (0.3, 2.0), (0.05, 1.4), (0.05, 1.2),
           (0.02, 0.4), (0.02, 0.6), (0.05, 3.0), (0.05, 3.0), (0.05, 3.0), (0.1, 1.5), (0.1, 1.5),
           (0.02, 1.0), (0.02, 1.0), (-0.3, 0.95)],
}

def dist_batch(th, model, seed0, target_S, sds):
    dd_out = np.empty(len(th))
    for s_ in range(0, len(th), 120):
        d_, a_, n_, agr_ = simulate_pop(th[s_:s_ + 120], model, seed=seed0 + s_)
        for i in range(len(d_)):
            aR_, aL_ = group_agr(d_[i], agr_[i])
            dd_out[s_ + i] = np.sqrt(np.mean(((summary_stats(d_[i], a_[i], n_[i], aR_, aL_) - target_S) / sds) ** 2))
    return dd_out

def dist_crn(theta, model, target_S, sds, reps=3):
    th = np.asarray(theta, float)[None, :]
    ds = []
    for s_ in range(reps):
        d_, a_, n_, agr_ = simulate_pop(th, model, seed=880000 + s_)
        aR_, aL_ = group_agr(d_[0], agr_[0])
        ds.append(np.sqrt(np.mean(((summary_stats(d_[0], a_[0], n_[0], aR_, aL_) - target_S) / sds) ** 2)))
    return float(np.mean(ds))

# fit model parameters with de and local abc
def run_fit(model, target_S, sds, n_local=8000, n_keep=400, tag=""):
    from scipy.optimize import differential_evolution
    r_ = np.random.default_rng(42)
    res_de = differential_evolution(dist_crn, BOUNDS[model], args=(model, target_S, sds),
                                    strategy="best1bin", maxiter=30, popsize=8, tol=0.05,
                                    mutation=(0.4, 1.0), recombination=0.85, seed=7,
                                    polish=True, init="latinhypercube", disp=False)
    print(f"[fit{tag} {model}] DE best distance: {res_de.fun:.2f} (nit={res_de.nit})", flush=True)
    best = res_de.x
    d_best = dist_crn(best, model, target_S, sds, reps=5)
    widths = np.array([hi - lo for lo, hi in BOUNDS[model]]) * 0.10
    prop = best[None, :] + r_.normal(0, 1, (n_local, len(best))) * widths[None, :]
    prop = clip_prior(model, prop)
    dist = dist_batch(prop, model, 990000, target_S, sds)
    sel = np.argsort(dist)[:n_keep]
    part, dpart = prop[sel], dist[sel]
    eps_local = float(np.max(dpart))
    res = {"model": model, "target": "S_obs" if tag == "" else tag,
           "best_fit_theta": best.tolist(), "best_fit_distance": d_best,
           "eps_local": eps_local, "n_local": n_local, "n_keep": n_keep,
           "posterior_mean": part.mean(0).tolist(), "posterior_sd": part.std(0).tolist(),
           "params": PARAMS[model], "posterior_sample": part.tolist(),
           "local_dist_q": [float(np.quantile(dpart, q_)) for q_ in (0.05, 0.5, 0.95)]}
    return res, part

def pp_checks(part, model, seed_base, target_S=S_obs, target_P=P_obs):
    sel = part[np.random.default_rng(seed_base).choice(len(part), size=min(300, len(part)), replace=False)]
    pp, ppost = [], []
    for s_ in range(0, len(sel), 120):
        d_, a_, n_, agr_ = simulate_pop(sel[s_:s_ + 120], model, seed=seed_base + s_ + 7000)
        for i in range(len(d_)):
            aR_, aL_ = group_agr(d_[i], agr_[i])
            pp.append(summary_stats(d_[i], a_[i], n_[i], aR_, aL_))
            ppost.append(postdiction_stats(d_[i], a_[i], n_[i]))
    pp, ppost = np.array(pp), np.array(ppost)
    z = ((target_S - pp.mean(0)) / (pp.std(0) + 1e-9))
    if target_P is None:
        pz = np.full(4, np.nan)
        ppost_res = {"ppost_mean": None, "ppost_sd": None, "ppost_z": None,
                    "ppost_mean_abs_z": None, "ppost_max_abs_z": None}
    else:
        pz = ((target_P - np.nanmean(ppost, 0)) / (np.nanstd(ppost, 0) + 1e-9))
        ppost_res = {"ppost_mean": np.nanmean(ppost, 0).tolist(), "ppost_sd": np.nanstd(ppost, 0).tolist(),
                     "ppost_z": pz.tolist(), "ppost_mean_abs_z": float(np.nanmean(np.abs(pz))),
                     "ppost_max_abs_z": float(np.nanmax(np.abs(pz)))}
    return {"pp_mean": pp.mean(0).tolist(), "pp_sd": pp.std(0).tolist(), "pp_z": z.tolist(),
            "max_abs_z": float(np.max(np.abs(z))), "mean_abs_z": float(np.mean(np.abs(z))),
            "n_z_below_2": int(np.sum(np.abs(z) < 2)), **ppost_res}

if STAGE == "fit":
    res, part = run_fit(SMC_MODEL, S_obs, stat_sd)
    res.update(pp_checks(part, SMC_MODEL, 4100))
    with open(SMCFILE, "w") as fh:
        json.dump(res, fh)
    print(f"[fit {SMC_MODEL}] best_dist={res['best_fit_distance']:.2f} eps_local={res['eps_local']:.2f} "
          f"max|z|={res['max_abs_z']:.2f} n<2={res['n_z_below_2']}/19 "
          f"ppost mean|z|={res['ppost_mean_abs_z']:.2f} ppost max|z|={res['ppost_max_abs_z']:.2f}", flush=True)
    sys.exit(0)

abc = {}
for mdl in ["M1", "M2", "M2p", "M3", "M4"]:
    with open(ROOT / "outputs" / f"03_smc_{mdl}.json") as fh:
        res = json.load(fh)
    abc[mdl] = res
out["abc"] = abc

out["model_comparison"] = {
    "best_fit_distance": {m: abc[m]["best_fit_distance"] for m in abc},
    "local_posterior_eps": {m: abc[m]["eps_local"] for m in abc},
    "adequacy_max_abs_z": {m: abc[m]["max_abs_z"] for m in abc},
    "adequacy_n_stats_z_below_2": {m: abc[m]["n_z_below_2"] for m in abc},
    "postdiction_mean_abs_z": {m: abc[m]["ppost_mean_abs_z"] for m in abc},
    "postdiction_max_abs_z": {m: abc[m]["ppost_max_abs_z"] for m in abc},
    "k_free_parameters": K_FREE,
    "criterion": ("adequate = all 19 fitted |z|<2 AND all 4 postdiction |z|<2 "
                  "(in-sample); complexity-aware comparison reports free-parameter "
                  "counts k and a held-out out-of-sample check (fit on 80%, "
                  "evaluated on 20% of participants)"),
    "method": "global DE optimization (CRN-smoothed distance) + local rejection ABC around the optimum; comparison by posterior predictive adequacy, parameter count, and out-of-sample holdout",
}

# compute subset statistics for oos evaluation
def subset_stats(idx, n_boot=200, seed=0):
    dd_, aa_, nn_ = d_o[idx], a_o[idx], n_o[idx]
    cc = np.nanmean(_T[m0][idx], axis=1)
    rr = cc < 0
    ar = float(np.nanmean(_pers[m0][idx][rr])) if rr.sum() >= 3 else 0.5
    al = float(np.nanmean(_pers[m0][idx][~rr])) if (~rr).sum() >= 3 else 0.97
    S = summary_stats(dd_, aa_, nn_, ar, al)
    r_ = np.random.default_rng(seed)
    bs = np.empty((n_boot, 19))
    for b_ in range(n_boot):
        ii = r_.integers(0, len(idx), len(idx))
        d2, a2, n2 = dd_[ii], aa_[ii], nn_[ii]
        c2 = np.nanmean(_T[m0][idx][ii], axis=1)
        r2 = c2 < 0
        a_r = float(np.nanmean(_pers[m0][idx][ii][r2])) if r2.sum() >= 3 else 0.5
        a_l = float(np.nanmean(_pers[m0][idx][ii][~r2])) if (~r2).sum() >= 3 else 0.97
        bs[b_] = summary_stats(d2, a2, n2, a_r, a_l)
    sd = bs.std(axis=0); sd[sd < 1e-6] = 1e-6
    return S, sd

sp = np.random.default_rng(4242).permutation(N_POP)
tr_idx, te_idx = sp[:198], sp[198:]
S_tr, sd_tr = subset_stats(tr_idx, seed=11)
S_te, sd_te = subset_stats(te_idx, seed=12)

if STAGE == "oos":
    res_o, part_o = run_fit(SMC_MODEL, S_tr, sd_tr, tag="_oos")
    chk = pp_checks(part_o, SMC_MODEL, 555000, target_S=S_te, target_P=None)
    z_te = np.array(chk["pp_z"])
    oos_one = {"model": SMC_MODEL,
               "test_mean_abs_z": float(np.mean(np.abs(z_te))),
               "test_max_abs_z": float(np.max(np.abs(z_te))),
               "test_n_below2": int(np.sum(np.abs(z_te) < 2)),
               "test_standardized_distance": float(np.sqrt(np.mean(((S_te - np.array(chk["pp_mean"])) / sd_te) ** 2))),
               "train_best_fit_distance": res_o["best_fit_distance"]}
    with open(ROOT / "outputs" / f"03_oos_{SMC_MODEL}.json", "w") as fh:
        json.dump(oos_one, fh, indent=1)
    print(f"[oos {SMC_MODEL}] test mean|z|={oos_one['test_mean_abs_z']:.2f} "
          f"max|z|={oos_one['test_max_abs_z']:.2f} n<2={oos_one['test_n_below2']}/19 "
          f"dist={oos_one['test_standardized_distance']:.2f}", flush=True)
    sys.exit(0)

TRUE_TH = {
    "A": [0.0, 0.4, 0.10, 0.45, 0.8, 0.4, 0.5, 0.10, 0.15, 1.0, 0.8, 0.6, 0.8, 0.6, 0.3, 0.25, 0.5],
    "B": [-0.5, 0.6, 0.18, 0.30, 0.6, 0.5, 0.7, 0.20, 0.25, 1.4, 1.0, 0.8, 0.7, 0.5, 0.4, 0.3, 0.8],
    "C": [0.4, 0.25, 0.06, 0.60, 1.2, 0.3, 0.3, 0.08, 0.10, 0.8, 0.6, 0.5, 1.0, 0.8, 0.2, 0.15, 0.2],
}
KEY_PARAMS = {"pi_low": 2, "kappa": 3, "rho_bAN": 16}

if STAGE == "rec":
    kk = SMC_MODEL
    assert kk in TRUE_TH, f"rec stage expects setting A|B|C, got {kk}"
    k_ = list(TRUE_TH).index(kk)
    tt = np.array(TRUE_TH[kk], float)
    d_, a_, n_, agr_ = simulate_pop(tt[None, :], "M4", seed=500 + k_)
    aR_, aL_ = group_agr(d_[0], agr_[0])
    S_syn = summary_stats(d_[0], a_[0], n_[0], aR_, aL_)
    r_ = np.random.default_rng(910 + k_)
    bs = np.empty((150, 19))
    for b_ in range(150):
        ii = r_.integers(0, N_POP, N_POP)
        d2, a2, n2 = d_[0][ii], a_[0][ii], n_[0][ii]
        r2 = d2 < 0
        a_r = float(agr_[0][ii][r2].mean()) if r2.sum() >= 3 else 0.5
        a_l = float(agr_[0][ii][~r2].mean()) if (~r2).sum() >= 3 else 0.97
        bs[b_] = summary_stats(d2, a2, n2, a_r, a_l)
    sd_syn = bs.std(axis=0); sd_syn[sd_syn < 1e-6] = 1e-6
    res_r, part_r = run_fit("M4", S_syn, sd_syn, tag="_syn")
    pm, ps = part_r.mean(0), part_r.std(0)
    cov = [bool(pm[j] - 1.96 * ps[j] <= tt[j] <= pm[j] + 1.96 * ps[j]) for j in range(17)]
    rel_ci_width = [float(2 * 1.96 * ps[j] / (BOUNDS["M4"][j][1] - BOUNDS["M4"][j][0])) for j in range(17)]
    rec_one = {"setting": kk, "true": tt.tolist(), "post_mean": pm.tolist(), "post_sd": ps.tolist(),
               "covered": cov, "n_covered": int(np.sum(cov)),
               "key_param_mae": {nm: float(abs(pm[j] - tt[j])) for nm, j in KEY_PARAMS.items()},
               "key_param_rel_mae": {nm: float(abs(pm[j] - tt[j]) / (BOUNDS["M4"][j][1] - BOUNDS["M4"][j][0]))
                                     for nm, j in KEY_PARAMS.items()},
               "rel_ci_width": rel_ci_width,
               "best_fit_distance": res_r["best_fit_distance"]}
    with open(ROOT / "outputs" / f"03_rec_{kk}.json", "w") as fh:
        json.dump(rec_one, fh, indent=1)
    print(f"[recovery {kk}] covered={np.sum(cov)}/17 "
          f"pi_low mae={abs(pm[2]-tt[2]):.3f} kappa mae={abs(pm[3]-tt[3]):.3f} rho_bAN mae={abs(pm[16]-tt[16]):.3f}", flush=True)
    sys.exit(0)

oos = {"n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
       "split": "fixed-seed random 80/20 split of the 247 complete cases (label-blind)",
       "procedure": ("identical fitting procedure (DE + local ABC) against the training "
                     "summary statistics; posterior predictive means compared with held-out "
                     "statistics; z uses sqrt(pp_sd^2 + sampling sd of the test split)")}
for mdl in ["M1", "M2", "M2p", "M3", "M4"]:
    with open(ROOT / "outputs" / f"03_oos_{mdl}.json") as fh:
        oos[mdl] = json.load(fh)
out["model_comparison"]["oos_holdout"] = oos
out["oos_holdout"] = oos

rec = []
for kk in ["A", "B", "C"]:
    with open(ROOT / "outputs" / f"03_rec_{kk}.json") as fh:
        rec.append(json.load(fh))
out["synthetic_recovery"] = rec
weak = [PARAMS["M4"][j] for j in range(17)
        if sum(rec[s]["covered"][j] for s in range(len(rec))) < 2]
out["recovery_weak_params"] = weak
key_cov = {nm: int(sum(rec[s]["covered"][j] for s in range(len(rec)))) for nm, j in KEY_PARAMS.items()}
out["recovery_summary"] = {"n_settings": len(rec),
                           "mean_covered": float(np.mean([r_["n_covered"] for r_ in rec])),
                           "key_param_coverage_of_3": key_cov,
                           "weakly_identified_params": weak,
                           "weak_criterion": "95% CI misses the truth in >= 2 of 3 settings (over-confident posterior)",
                           "note": ("recovery fits target the synthetic statistics S_syn with the "
                                    "same DE + local ABC procedure as the real-data fits (not the "
                                    "observed statistics S_obs)")}

true_th = TRUE_TH
th_A = np.array(true_th["A"])
th_P = th_A.copy(); th_P[2] = 0.34
d_, a_, n_, agr_ = simulate_pop(th_A[None, :], "M4", seed=777)
aR_, aL_ = group_agr(d_[0], agr_[0])
S_synA = summary_stats(d_[0], a_[0], n_[0], aR_, aL_)
d_, a_, n_, agr_ = simulate_pop(th_P[None, :], "M4", seed=778)
aR_, aL_ = group_agr(d_[0], agr_[0])
S_pert = summary_stats(d_[0], a_[0], n_[0], aR_, aL_)
pool_st = sample_prior("M4", 4000, np.random.default_rng(88))
dst_syn = dist_batch(pool_st, "M4", 60000, S_synA, stat_sd)
dst_obs = dist_batch(pool_st, "M4", 61000, S_obs, stat_sd)
dst_pert = dist_batch(pool_st, "M4", 62000, S_pert, stat_sd)
true_fit_syn = dist_crn(th_A, "M4", S_synA, stat_sd)
true_fit_obs = dist_crn(th_A, "M4", S_obs, stat_sd)
pi_at_syn = float(pool_st[np.argsort(dst_syn)[:80]][:, 2].mean())
pi_at_pert = float(pool_st[np.argsort(dst_pert)[:80]][:, 2].mean())
out["recovery_selftest"] = {
    "true_theta_fits_S_syn_better_than_S_obs": bool(true_fit_syn < true_fit_obs),
    "true_theta_distance_to_S_syn": float(true_fit_syn),
    "true_theta_distance_to_S_obs": float(true_fit_obs),
    "posterior_pi_low_shifts_with_perturbed_target": bool(pi_at_pert - pi_at_syn > 0.05),
    "pi_low_at_syn": pi_at_syn, "pi_low_at_pert": pi_at_pert,
    "perturbation": "ground-truth pi_low 0.10 -> 0.34 (seed 778); mini-ABC posterior mean pi_low must increase by > 0.05",
    "note": ("prior-pool mini-ABC: the recovered regime prevalence must increase when the synthetic target is "
             "generated with a higher pi_low; the true theta must fit its own synthetic statistics better than "
             "the real statistics")}

pool = np.array(abc["M4"]["posterior_sample"])
r_ = np.random.default_rng(123)
rep = np.repeat
sim_d, sim_a, sim_n, sim_g, sim_b, sim_low = [], [], [], [], [], []
for s_ in range(0, len(pool), 60):
    th = pool[s_:s_ + 60]
    T = len(th)
    gg = np.exp(r_.normal(rep(th[:, 0], N_POP), rep(th[:, 1], N_POP)))
    low = r_.random(T * N_POP) < rep(th[:, 2], N_POP)
    g_eff = gg * np.where(low, rep(th[:, 3], N_POP), 1.0)
    bL = np.where(low, r_.normal(0, 1, T * N_POP) * rep(th[:, 6], N_POP),
                  r_.normal(rep(th[:, 4], N_POP), rep(th[:, 5], N_POP)))
    u_ = r_.standard_normal(T * N_POP)
    v_ = r_.standard_normal(T * N_POP)
    rho = rep(th[:, 16], N_POP)
    bA = rep(th[:, 12], N_POP) + rep(th[:, 14], N_POP) * u_
    bN = rep(th[:, 13], N_POP) + rep(th[:, 15], N_POP) * (rho * u_ + np.sqrt(np.clip(1 - rho ** 2, 0, 1)) * v_)
    a_lang = fp_asym_big(g_eff, bL); a_att = fp_asym_big(g_eff, bA); a_num = fp_asym_big(g_eff, bN)
    st = rep(th[:, 8], N_POP); tk = rep(th[:, 7], N_POP)
    tasks = (rep(th[:, 9], N_POP) * a_lang)[:, None] * np.ones((1, 6)) \
        + r_.normal(0, 1, (T * N_POP, 6)) * tk[:, None]
    dd_ = tasks.mean(axis=1)
    aa_ = rep(th[:, 10], N_POP) * a_att + r_.normal(0, 1, T * N_POP) * (st + tk / np.sqrt(6))
    nn_ = rep(th[:, 11], N_POP) * a_num + r_.normal(0, 1, T * N_POP) * (st + tk / np.sqrt(6))
    sim_d.append(dd_); sim_a.append(aa_); sim_n.append(nn_)
    sim_g.append(g_eff); sim_b.append(bL); sim_low.append(low.astype(float))
sim_d = np.concatenate(sim_d); sim_a = np.concatenate(sim_a); sim_n = np.concatenate(sim_n)
sim_g = np.concatenate(sim_g); sim_b = np.concatenate(sim_b); sim_low = np.concatenate(sim_low)

lab = f["LABEL_MMHC2"].to_numpy()
bw = np.array([0.12, 0.18, 0.20])
g_hat = np.full(len(f), np.nan); b_hat = np.full(len(f), np.nan)
p_left = np.full(len(f), np.nan); p_low = np.full(len(f), np.nan)
cert = np.full(len(f), np.nan)
for i in np.where(m0)[0]:
    w = np.exp(-0.5 * ((sim_d - d_obs[i]) / bw[0]) ** 2) * np.exp(-0.5 * ((sim_a - att_obs[i]) / bw[1]) ** 2) \
        * np.exp(-0.5 * ((sim_n - num_obs[i]) / bw[2]) ** 2)
    if w.sum() < 1e-12:
        continue
    w /= w.sum()
    g_hat[i] = float(np.sum(w * sim_g)); b_hat[i] = float(np.sum(w * sim_b))
    p_low[i] = float(np.sum(w * sim_low))
    p_left[i] = float(np.sum(w * (sim_d > 0).astype(float)))
    cert[i] = float(max(p_left[i], 1.0 - p_left[i]))

# one-sided permutation test between groups
def perm_group_diff(stat, atyp_mask, n_perm=5000, alternative="atyp_lower", seed=20260101):
    stat = np.asarray(stat, float)
    ok = np.isfinite(stat)
    s_ = stat[ok]; am = atyp_mask[ok]
    obs = float(np.mean(s_[am]) - np.mean(s_[~am]))
    r_ = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        pp_ = r_.permutation(s_)
        dif = np.mean(pp_[am]) - np.mean(pp_[~am])
        if alternative == "atyp_lower":
            cnt += (dif <= obs)
        else:
            cnt += (dif >= obs)
    return obs, (cnt + 1) / (n_perm + 1)

atyp = lab == "ATYP"
obs_g, p_g = perm_group_diff(g_hat, atyp, alternative="atyp_lower")
obs_pl, p_pl = perm_group_diff(p_low, atyp, alternative="atyp_higher")
obs_c, p_c = perm_group_diff(cert, atyp, alternative="atyp_lower")
obs_ple, p_ple = perm_group_diff(p_left, atyp, alternative="atyp_lower")

out["individual_indices"] = {
    "n": int(m0.sum()),
    "g_hat": {"mean": float(np.nanmean(g_hat)), "sd": float(np.nanstd(g_hat))},
    "pi_low_posterior_mean": float(abc["M4"]["posterior_mean"][2]),
    "pi_low_95CI": [float(np.percentile(pool[:, 2], 2.5)), float(np.percentile(pool[:, 2], 97.5))],
    "kappa_posterior_mean": float(abc["M4"]["posterior_mean"][3]),
    "kappa_95CI": [float(np.percentile(pool[:, 3], 2.5)), float(np.percentile(pool[:, 3], 97.5))],
    "rho_bAN_posterior_mean": float(abc["M4"]["posterior_mean"][16]),
    "rho_bAN_95CI": [float(np.percentile(pool[:, 16], 2.5)), float(np.percentile(pool[:, 16], 97.5))],
    "g_ATYP": float(np.nanmean(g_hat[atyp])), "g_TYP": float(np.nanmean(g_hat[~atyp])),
    "g_ATYP_minus_TYP": obs_g, "perm_p_g_ATYP_lower": p_g,
    "p_low_ATYP": float(np.nanmean(p_low[atyp])), "p_low_TYP": float(np.nanmean(p_low[~atyp])),
    "p_low_ATYP_minus_TYP": obs_pl, "perm_p_plow_ATYP_higher": p_pl,
    "p_leftward_ATYP": float(np.nanmean(p_left[atyp])), "p_leftward_TYP": float(np.nanmean(p_left[~atyp])),
    "p_leftward_ATYP_minus_TYP": obs_ple, "perm_p_pleftward_ATYP_lower": p_ple,
    "certainty_ATYP": float(np.nanmean(cert[atyp])), "certainty_TYP": float(np.nanmean(cert[~atyp])),
    "certainty_ATYP_minus_TYP": obs_c, "perm_p_certainty_ATYP_lower": p_c,
    "definitions": {
        "p_leftward": "posterior probability that language direction is leftward (composite > 0)",
        "directional_certainty": "max(P(leftward), 1 - P(leftward)); high for strongly leftward AND strongly rightward individuals",
        "perm_test": "one-sided permutation on the group mean difference ATYP - TYP (5000 permutations, (count+1)/(n+1))"},
}
np.savez(ROOT / "outputs" / "03_individual_indices.npz", g_hat=g_hat, b_hat=b_hat,
         certainty=cert, p_leftward=p_left, p_low=p_low, d=d_obs, c_att=att_obs,
         c_num=num_obs, lab=lab)

with open(ROOT / "outputs" / "03_attractor.json", "w") as fh:
    json.dump(out, fh, indent=1)

print("== validation: max|fullRNN - meanfield| =", round(out["validation_max_abs_dev"], 4))
for mdl in ["M1", "M2", "M2p", "M3", "M4"]:
    r_ = abc[mdl]
    print(f"== {mdl} (k={K_FREE[mdl]}): mean|z|={r_['mean_abs_z']:.2f} max|z|={r_['max_abs_z']:.2f} "
          f"n_z<2={r_['n_z_below_2']}/19 ppost|z|={r_['ppost_mean_abs_z']:.2f} "
          f"OOS test mean|z|={oos[mdl]['test_mean_abs_z']:.2f} max|z|={oos[mdl]['test_max_abs_z']:.2f}")
    bad = [(STAT_NAMES[i], round(r_["pp_z"][i], 2)) for i in range(19) if abs(r_["pp_z"][i]) >= 2]
    print("   fitted |z|>=2:", bad)
    print("   postdict z:", dict(zip(POST_NAMES, np.round(r_["ppost_z"], 2).tolist())))
print("== recovery (M4, target S_syn): covered ==",
      [(r_["setting"], r_["n_covered"]) for r_ in rec], "/17; weak:", weak)
print("== recovery selftest:", {k: v for k, v in out["recovery_selftest"].items() if isinstance(v, bool)})
ii = out["individual_indices"]
print("== individuals: pi_low 95CI:", np.round(ii["pi_low_95CI"], 3).tolist(),
      "kappa 95CI:", np.round(ii["kappa_95CI"], 3).tolist())
print("   g ATYP/TYP: %.3f/%.3f diff=%+.3f p=%.4f" % (ii["g_ATYP"], ii["g_TYP"], obs_g, p_g))
print("   p_low ATYP/TYP: %.3f/%.3f diff=%+.3f p=%.4f" % (ii["p_low_ATYP"], ii["p_low_TYP"], obs_pl, p_pl))
print("   p_leftward ATYP/TYP: %.3f/%.3f diff=%+.3f p=%.4f" % (ii["p_leftward_ATYP"], ii["p_leftward_TYP"], obs_ple, p_ple))
print("   certainty ATYP/TYP: %.3f/%.3f diff=%+.3f p=%.4f" % (ii["certainty_ATYP"], ii["certainty_TYP"], obs_c, p_c))
