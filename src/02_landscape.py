#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import diptest

rng = np.random.default_rng(20261127)
ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")

LANG = ["LANG_SENTCORE_PROD", "LANG_SENTCORE_LISN", "LANG_SENTCORE_READ",
        "LANG_SENTHUBS_PROD", "LANG_SENTHUBS_LISN", "LANG_SENTHUBS_READ"]
ATT = ["ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI"]
NUM = ["NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP"]
ASYM = LANG + ATT + NUM

d = f["DER_lang_direction"].to_numpy(float)
att_c = f["DER_att_commit"].to_numpy(float)
num_c = f["DER_num_commit"].to_numpy(float)
lang_c = f["DER_lang_commit"].to_numpy(float)
c_nonlang = np.nanmean(np.vstack([att_c, num_c]), axis=0)
lab = f["LABEL_MMHC2"].to_numpy()

out = {"n": int(len(f)), "n_complete_17": int(f[ASYM].notna().all(axis=1).sum())}

X = f[ASYM].dropna()
Z = (X - X.mean()) / X.std(ddof=1)
pca = PCA().fit(Z)
out["pca"] = {
    "n": int(Z.shape[0]),
    "var_explained": [float(v) for v in pca.explained_variance_ratio_[:6]],
    "pc1_loadings": {c: float(l) for c, l in zip(ASYM, pca.components_[0])},
    "pc2_loadings": {c: float(l) for c, l in zip(ASYM, pca.components_[1])},
    "pc1_all_positive_loading": bool(np.all(pca.components_[0] > 0)),
    "pc1_min_loading": float(min(pca.components_[0])),
}

# bootstrap correlation confidence interval
def boot_ci(x, y, n_boot=2000):
    r = stats.pearsonr(x, y)[0]
    n = len(x)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        bs[b] = stats.pearsonr(x[idx], y[idx])[0]
    return float(r), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

f1 = {}
for a, x, b, y in [("lang", lang_c, "att", att_c), ("lang", lang_c, "num", num_c), ("att", att_c, "num", num_c)]:
    m = np.isfinite(x) & np.isfinite(y)
    r, ci = boot_ci(x[m], y[m])
    m2 = m & (lab == "TYP")
    r2, ci2 = boot_ci(x[m2], y[m2])
    rho, rho_p = stats.spearmanr(x[m], y[m])
    f1[f"r_{a}_{b}"] = {"r": r, "ci": ci, "n": int(m.sum()), "spearman": float(rho), "spearman_p": float(rho_p),
                        "r_within_TYP": r2, "ci_within_TYP": ci2, "n_within_TYP": int(m2.sum())}
out["f1_coupling"] = f1

Cd = np.corrcoef(np.vstack([lang_c, att_c, num_c])[:, np.isfinite(lang_c) & np.isfinite(att_c) & np.isfinite(num_c)])
ev = np.linalg.eigvalsh(Cd)
out["f1_commitment_factor"] = {"corr_matrix": Cd.tolist(), "lambda1_share": float(ev[-1] / 3)}

m = np.isfinite(lang_c) & np.isfinite(att_c)
g_t = att_c[m & (lab == "TYP")]
g_a = att_c[m & (lab == "ATYP")]
out["f1_group_contrast_att"] = {"mean_TYP": float(g_t.mean()), "mean_ATYP": float(g_a.mean()),
                                "cohens_d": float((g_t.mean() - g_a.mean()) / np.sqrt((g_t.var(ddof=1) + g_a.var(ddof=1)) / 2)),
                                "welch_p": float(stats.ttest_ind(g_t, g_a, equal_var=False)[1]),
                                "n_TYP": int(len(g_t)), "n_ATYP": int(len(g_a))}
lc_t, lc_a = lang_c[m & (lab == "TYP")], lang_c[m & (lab == "ATYP")]
out["f1_group_contrast_langcommit"] = {"mean_TYP": float(lc_t.mean()), "mean_ATYP": float(lc_a.mean()),
                                       "cohens_d": float((lc_t.mean() - lc_a.mean()) / np.sqrt((lc_t.var(ddof=1) + lc_a.var(ddof=1)) / 2)),
                                       "welch_p": float(stats.ttest_ind(lc_t, lc_a, equal_var=False)[1])}

def partial_corr(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[m], y[m], z[m]
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p), int(m.sum())

pr, pp_, pn = partial_corr(d, att_c, lang_c)
out["f1_direction_independence"] = {
    "partial_r_langdirection_attcommit_given_langcommit": {"r": pr, "p": pp_, "n": pn}}
mT = (lab == "TYP") & np.isfinite(d) & np.isfinite(att_c)
r_within, p_within = stats.pearsonr(d[mT], att_c[mT])
out["f1_direction_independence"]["r_direction_att_within_TYP"] = {"r": float(r_within), "p": float(p_within), "n": int(mT.sum())}
m = np.isfinite(f.EHI) & np.isfinite(att_c)
out["f1_direction_independence"]["r_EHI_attcommit"] = {
    "r": float(stats.pearsonr(f.EHI[m], att_c[m])[0]), "p": float(stats.pearsonr(f.EHI[m], att_c[m])[1]), "n": int(m.sum())}

# test unimodality via silverman bandwidth
def silverman_unimodal(x, n_boot=1000, grid=512):
    x = np.sort(x)
    n = len(x)
    sc = np.std(x, ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    a = min(sc, iqr / 1.349) if iqr > 0 else sc
    lo, hi = x[0] - 3 * sc, x[-1] + 3 * sc
    g = np.linspace(lo, hi, grid)

    def kde_modes(h, data):
        dens = np.exp(-0.5 * ((g[:, None] - data[None, :]) / h) ** 2).sum(axis=1) / (len(data) * h * np.sqrt(2 * np.pi))
        dd = np.diff(dens)
        return int(np.sum(np.diff(np.sign(dd)) == 2) + 1), dens

    hs = np.linspace(0.02 * a, 2.0 * sc, 300)
    hcrit = None
    for h in hs:
        k, _ = kde_modes(h, x)
        if k <= 1:
            hcrit = h
            break
    if hcrit is None:
        return None, None
    _, fhat = kde_modes(hcrit, x)
    fhat = fhat / fhat.sum()
    cnt = 0
    for _ in range(n_boot):
        sim = g[rng.choice(grid, size=n, p=fhat)]
        ksim, _ = kde_modes(hcrit, sim)
        if ksim > 1:
            cnt += 1
    return float(hcrit), float(cnt / n_boot)

m = np.isfinite(d)
dv = d[m]
dip, dip_p_asym = diptest.dipstat(dv), diptest.diptest(dv)[1]

def nll_skew(p):
    xi, om, al = p
    if om <= 1e-6:
        return 1e9
    return -np.sum(np.log(stats.skewnorm.pdf(dv, al, loc=xi, scale=om) + 1e-300))

res = optimize.minimize(nll_skew, [np.mean(dv), np.std(dv), 0.0], method="Nelder-Mead",
                        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
xi_, om_, al_ = res.x
n_sim = 2000
dip_null = np.empty(n_sim)
for i in range(n_sim):
    dip_null[i] = diptest.dipstat(stats.skewnorm.rvs(al_, loc=xi_, scale=om_, size=len(dv), random_state=rng))
p_dip_sim = float(np.mean(dip_null >= dip))
hcrit, p_sil_boot = silverman_unimodal(dv)

out["f2_unimodality"] = {
    "dip": float(dip), "dip_p_asymptotic": float(dip_p_asym),
    "skewnorm_fit": {"xi": float(xi_), "omega": float(om_), "alpha": float(al_)},
    "dip_p_sim_skewnorm": p_dip_sim, "silverman_hcrit": hcrit, "silverman_p_boot_multimodality": p_sil_boot,
    "direction_skewness": float(stats.skew(dv)), "direction_mean": float(np.mean(dv)),
    "direction_sd": float(np.std(dv, ddof=1)), "pct_rightward": float(np.mean(dv < 0)), "n": int(len(dv)),
}
per_task = {}
for c in LANG:
    v = f[c].dropna().to_numpy(float)
    per_task[c] = {"dip": float(diptest.dipstat(v)), "p": float(diptest.diptest(v)[1])}
out["f2_unimodality"]["per_task"] = per_task

# fit gaussian mixture model
def fit_gmm(x, k):
    return GaussianMixture(n_components=k, covariance_type="full", random_state=0,
                           n_init=20, max_iter=500).fit(x.reshape(-1, 1))

gm1, gm2 = fit_gmm(dv, 1), fit_gmm(dv, 2)
lrt = 2 * (gm2.score(dv.reshape(-1, 1)) - gm1.score(dv.reshape(-1, 1))) * len(dv)
n_boot = 1000
lrt_null = np.empty(n_boot)
for b in range(n_boot):
    xs = gm1.sample(len(dv))[0].ravel()
    g1, g2 = fit_gmm(xs, 1), fit_gmm(xs, 2)
    lrt_null[b] = 2 * (g2.score(xs.reshape(-1, 1)) - g1.score(xs.reshape(-1, 1))) * len(xs)
p_lrt = float(np.mean(lrt_null >= lrt))
ll_skew = -res.fun
bic_skew = -2 * ll_skew + 3 * np.log(len(dv))
out["f2_mixture"] = {
    "bic_1": float(gm1.bic(dv.reshape(-1, 1))), "bic_2": float(gm2.bic(dv.reshape(-1, 1))),
    "bic_skewnorm_1comp": float(bic_skew),
    "lrt": float(lrt), "lrt_boot_p": p_lrt,
    "means_2": sorted(float(v) for v in gm2.means_.ravel()),
    "weights_2": [float(w) for w in gm2.weights_.ravel()],
    "sds_2": [float(np.sqrt(v)) for v in gm2.covariances_.ravel()],
    "delta_bic_1vs2": float(gm1.bic(dv.reshape(-1, 1)) - gm2.bic(dv.reshape(-1, 1))),
    "overlap_note": "dip/silverman show no antimode; components overlap (see 03 for generative adjudication)",
}

m = np.isfinite(d) & np.isfinite(c_nonlang)
dd_, cc_ = d[m], c_nonlang[m]
q = np.asarray(pd.qcut(cc_, 5, labels=False, duplicates="drop"))
prof = []
for k in sorted(np.unique(q)):
    sel = dd_[q == k]
    prof.append({"quintile": int(k), "n": int(len(sel)), "sd_direction": float(sel.std(ddof=1)),
                 "mean_abs_direction": float(np.abs(sel).mean()), "pct_rightward": float(np.mean(sel < 0)),
                 "commit_lo": float(cc_[q == k].min()), "commit_hi": float(cc_[q == k].max())})
rho, rho_p = stats.spearmanr(cc_, np.abs(dd_))
v_lo, v_hi = dd_[q == q.min()].var(ddof=1), dd_[q == q.max()].var(ddof=1)
F_stat = v_lo / v_hi
perm = 2000
permF = np.empty(perm)
for i in range(perm):
    pl = rng.permutation(q)
    permF[i] = dd_[pl == q.min()].var(ddof=1) / dd_[pl == q.max()].var(ddof=1)
p_perm_F = float(np.mean(permF >= F_stat))

lr = LogisticRegression(C=1e6, max_iter=1000).fit(cc_.reshape(-1, 1), (dd_ < 0).astype(int))
beta = float(lr.coef_[0][0]); alpha = float(lr.intercept_[0])
xs_ = np.linspace(cc_.min(), cc_.max(), 200)
pred = lr.predict_proba(xs_.reshape(-1, 1))[:, 1]
ll_model = lr.predict_log_proba(cc_.reshape(-1, 1))[np.arange(len(cc_)), (dd_ < 0).astype(int)].sum()
ll_null = np.log(np.mean(dd_ < 0)) * np.sum(dd_ < 0) + np.log(np.mean(dd_ >= 0)) * np.sum(dd_ >= 0)
LR_stat = 2 * (ll_model - ll_null)
p_logit = float(1 - stats.chi2.cdf(LR_stat, df=1))

out["f2_heteroscedasticity"] = {
    "profile": prof, "spearman_absd_cnonlang": {"rho": float(rho), "p": float(rho_p)},
    "F_sd_lowQ_over_highQ": float(F_stat), "p_perm": p_perm_F,
    "logit_rightward": {"beta_per_unit_commit": beta, "intercept": alpha, "LR": float(LR_stat), "p": p_logit,
                        "pred_lowQ": float(np.mean(dd_[q == q.min()] < 0)), "pred_highQ": float(np.mean(dd_[q == q.max()] < 0)),
                        "or_per_0.5_commit": float(np.exp(0.5 * beta))},
}

lang_z = (f[LANG] - f[LANG].mean()) / f[LANG].std(ddof=1)
within_sd = lang_z.std(axis=1, ddof=1).to_numpy(float)
within_sd_raw = f[LANG].std(axis=1, ddof=1).to_numpy(float)
out["f2_noise_scale"] = {"mean_within_person_sd_z": float(np.nanmean(within_sd)),
                         "mean_within_person_sd_raw": float(np.nanmean(within_sd_raw)),
                         "pop_sd_direction_raw": float(np.nanstd(d, ddof=1))}

pts = np.vstack([d[m], c_nonlang[m]]).T
n_pts = len(pts)
bw = np.array([np.std(pts[:, 0], ddof=1), np.std(pts[:, 1], ddof=1)]) * n_pts ** (-1 / 6)
pad = 0.15
gx = np.linspace(pts[:, 0].min() - pad, pts[:, 0].max() + pad, 170)
gy = np.linspace(pts[:, 1].min() - pad, pts[:, 1].max() + pad, 170)
GX, GY = np.meshgrid(gx, gy)
Q = np.stack([GX.ravel(), GY.ravel()], axis=1)

def landscape(P, bw_):
    dens = np.exp(-0.5 * (((Q[:, None, :] - P[None, :, :]) / bw_) ** 2).sum(-1)).sum(1)
    dens = (dens / (len(P) * 2 * np.pi * bw_[0] * bw_[1])).reshape(GX.shape)
    return -np.log(dens + 1e-12), dens

U, dens = landscape(pts, bw)
kde_grid_integral = float(dens.sum() * (gx[1] - gx[0]) * (gy[1] - gy[0]))

inside = (GX >= pts[:, 0].min()) & (GX <= pts[:, 0].max()) & (GY >= pts[:, 1].min()) & (GY <= pts[:, 1].max())
support = inside & (dens >= 0.05 * dens.max())

def find_minima(U_, support_):
    outm = []
    for i in range(1, U_.shape[0] - 1):
        for j in range(1, U_.shape[1] - 1):
            if support_[i, j] and U_[i, j] <= U_[i - 1:i + 2, j - 1:j + 2].min() + 1e-12:
                outm.append((float(gx[j]), float(gy[i]), float(U_[i, j]), float(dens[i, j])))
    return sorted(outm, key=lambda t: t[2])

mins = find_minima(U, support)
out["f2_landscape"] = {
    "bw": bw.tolist(), "kde_grid_integral": kde_grid_integral, "n_minima": len(mins),
    "minima": [{"x": a, "y": b, "U": c, "density": dd2} for a, b, c, dd2 in mins],
    "U_range": [float(U.min()), float(U.max())],
    "support_rule": "inside data bounding box; KDE density >= 5% of maximum",
    "grid": {"x": gx.tolist(), "y": gy.tolist(), "U": U.tolist(), "dens": dens.tolist()},
}

# assign grid cells to potential basins
def watershed_basins(U_, support_):
    ny, nx = U_.shape
    owner = np.full((ny, nx), -1, dtype=int)
    def step(i, j):
        best = (i, j)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if 0 <= a < ny and 0 <= b < nx and support_[a, b] and U_[a, b] < U_[best]:
                    best = (a, b)
        return best
    for i in range(ny):
        for j in range(nx):
            if not support_[i, j]:
                continue
            path = [(i, j)]
            cur = (i, j)
            while True:
                nxt = step(*cur)
                if nxt == cur:
                    break
                if owner[nxt] >= 0:
                    cur = nxt
                    break
                path.append(nxt)
                cur = nxt
            lab_ = owner[cur]
            if lab_ < 0:
                lab_ = cur[0] * nx + cur[1]
            for p_ in path:
                owner[p_] = lab_
    return owner

owner = watershed_basins(U, support)
def basin_of_point(x, y):
    jx = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)
    jy = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2)
    return owner[jy, jx]

basin_ids, basin_counts = np.unique([basin_of_point(x, y) for x, y in pts], return_counts=True)
order_b = np.argsort(-basin_counts)
substantial = [(int(basin_ids[k]), int(basin_counts[k])) for k in order_b if basin_counts[k] >= 0.10 * n_pts]
out["f2_landscape"]["basin_populations"] = {
    "n_basins_any": int(len(basin_ids)),
    "populations_sorted": [int(c) for c in basin_counts[order_b]],
    "n_substantial_basins_ge10pct": int(len(substantial)),
    "substantial": substantial,
}

n_boot = 500
nsub_boot = np.empty(n_boot, dtype=int)
for b in range(n_boot):
    idx = rng.integers(0, n_pts, n_pts)
    Ub, db = landscape(pts[idx], bw)
    sup_b = (GX >= pts[idx][:, 0].min()) & (GX <= pts[idx][:, 0].max()) & (GY >= pts[idx][:, 1].min()) & (GY <= pts[idx][:, 1].max()) & (db >= 0.05 * db.max())
    own_b = watershed_basins(Ub, sup_b)
    bids, bcounts = np.unique([own_b[np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2),
                                         np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)] for x, y in pts[idx]],
                              return_counts=True)
    nsub_boot[b] = int(np.sum(bcounts >= 0.10 * n_pts))
out["f2_landscape"]["bootstrap_substantial_basins"] = {
    "mean": float(nsub_boot.mean()), "pct_ge2": float(np.mean(nsub_boot >= 2)), "pct_1": float(np.mean(nsub_boot == 1)),
    "ci": [float(np.percentile(nsub_boot, 2.5)), float(np.percentile(nsub_boot, 97.5))],
}
nmins_boot = np.empty(n_boot, dtype=int)
for b in range(n_boot):
    idx = rng.integers(0, n_pts, n_pts)
    Ub, db = landscape(pts[idx], bw)
    nmins_boot[b] = len(find_minima(Ub, (GX >= pts[idx][:, 0].min()) & (GX <= pts[idx][:, 0].max())
                                    & (GY >= pts[idx][:, 1].min()) & (GY <= pts[idx][:, 1].max()) & (db >= 0.05 * db.max())))
out["f2_landscape"]["bootstrap_n_minima"] = {
    "mean": float(nmins_boot.mean()), "pct_ge2": float(np.mean(nmins_boot >= 2)), "pct_1": float(np.mean(nmins_boot == 1)),
    "ci_n_minima": [float(np.percentile(nmins_boot, 2.5)), float(np.percentile(nmins_boot, 97.5))],
    "note": "naive local-minima count is noise-sensitive; primary inference uses substantial-basin bootstrap",
}

def Upot(x, y):
    jx = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)
    jy = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2)
    return U[jy, jx]

U_ind = Upot(pts[:, 0], pts[:, 1])
U_atyp, U_typ = U_ind[lab[m] == "ATYP"], U_ind[lab[m] == "TYP"]
n_atyp = int((lab[m] == "ATYP").sum())
permU = np.array([np.mean(U_ind[rng.permutation(n_pts)][:n_atyp]) for _ in range(5000)])
perm_p_U = float(np.mean(permU >= U_atyp.mean()))
out["f2_landscape"]["U_individuals"] = {
    "mean_U_ATYP": float(U_atyp.mean()), "mean_U_TYP": float(U_typ.mean()), "perm_p_ATYP_higherU": perm_p_U,
    "cohen_d": float((U_atyp.mean() - U_typ.mean()) / np.sqrt((U_atyp.var(ddof=1) + U_typ.var(ddof=1)) / 2)),
}

gUy, gUx = np.gradient(U, gy, gx)
def grad_at(x, y):
    jx = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)
    jy = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2)
    return gUx[jy, jx], gUy[jy, jx]

conf = np.array([np.hypot(*grad_at(x, y)) for x, y in pts])
out["f2_stability"] = {
    "confinement_TYP": float(conf[lab[m] == "TYP"].mean()), "confinement_ATYP": float(conf[lab[m] == "ATYP"].mean()),
    "confinement_perm_p": float(np.mean([np.mean(conf[rng.permutation(n_pts)][:n_atyp]) <= conf[lab[m] == "ATYP"].mean() for _ in range(5000)])),
    "confinement_individual": conf.tolist(),
}

q2 = np.asarray(pd.qcut(c_nonlang[m], 5, labels=False, duplicates="drop"))
low, high = d[m][q2 == q2.min()], d[m][q2 == q2.max()]
out["f2_lowcommit_region"] = {
    "n_low": int(len(low)), "pct_rightward_low": float(np.mean(low < 0)),
    "n_high": int(len(high)), "pct_rightward_high": float(np.mean(high < 0)),
    "fisher_p": float(stats.fisher_exact([[np.sum(low < 0), np.sum(low >= 0)], [np.sum(high < 0), np.sum(high >= 0)]])[1]),
    "sd_low": float(low.std(ddof=1)), "sd_high": float(high.std(ddof=1)),
    "mean_c_low": float(c_nonlang[m][q2 == q2.min()].mean()), "mean_c_high": float(c_nonlang[m][q2 == q2.max()].mean()),
}

family = {
    "f1_lang_att": stats.pearsonr(lang_c[np.isfinite(lang_c) & np.isfinite(att_c)], att_c[np.isfinite(lang_c) & np.isfinite(att_c)])[1],
    "f1_lang_num": stats.pearsonr(lang_c[np.isfinite(lang_c) & np.isfinite(num_c)], num_c[np.isfinite(lang_c) & np.isfinite(num_c)])[1],
    "f1_att_num": stats.pearsonr(att_c[np.isfinite(att_c) & np.isfinite(num_c)], num_c[np.isfinite(att_c) & np.isfinite(num_c)])[1],
    "f1_partial_dir_att": pp_,
    "f1_dir_att_within_TYP": float(p_within),
    "f2_dip_sim": p_dip_sim,
    "f2_silverman": p_sil_boot if p_sil_boot is not None else 1.0,
    "f2_lrt_mix": p_lrt,
    "f2_permF_hetero": p_perm_F,
    "f2_logit_rightward": p_logit,
    "f2_fisher_lowcommit": out["f2_lowcommit_region"]["fisher_p"],
    "f2_permU_atyp": perm_p_U,
    "f2_perm_conf": out["f2_stability"]["confinement_perm_p"],
}
names = list(family.keys())
pvals = np.array([family[k_] for k_ in names])
q_ = stats.false_discovery_control(pvals, method="bh")
out["fdr_family"] = {k_: {"p": float(p), "q": float(qq)} for k_, p, qq in zip(names, pvals, q_)}

with open(ROOT / "outputs" / "02_landscape.json", "w") as fh:
    # save landscape metrics
    json.dump(out, fh, indent=1)
np.savez(ROOT / "outputs" / "02_landscape_arrays.npz", GX=GX, GY=GY, U=U, dens=dens,
         pts=pts, lab=lab[m], U_ind=U_ind, conf=conf, d=d, c_nonlang=c_nonlang,
         lang_c=lang_c, att_c=att_c, num_c=num_c, support=support)

print("== F1 ==")
for k, v in f1.items():
    print(f"{k}: r={v['r']:+.3f} CI[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] withinTYP={v['r_within_TYP']:+.3f} [{v['ci_within_TYP'][0]:+.3f},{v['ci_within_TYP'][1]:+.3f}]")
print("att group contrast:", {k: round(v, 3) for k, v in out["f1_group_contrast_att"].items() if k != "welch_p"})
print("langcommit group contrast:", {k: round(v, 3) for k, v in out["f1_group_contrast_langcommit"].items() if k != "welch_p"})
print(f"partial r(dir,att||d|)={pr:+.3f} p={pp_:.2e}; within-TYP r(dir,att)={r_within:+.3f} p={p_within:.3f}")
print("== F2 ==")
print(f"dip={dip:.4f} p_asym={dip_p_asym:.3f} p_sim={p_dip_sim:.3f} silverman_h={hcrit:.4f} p={p_sil_boot:.3f} skew={stats.skew(dv):+.3f}")
print(f"BIC: 1comp={out['f2_mixture']['bic_1']:.1f} 2comp={out['f2_mixture']['bic_2']:.1f} skewnorm={bic_skew:.1f} LRT p={p_lrt:.4f}")
print("mix2 means/weights/sds:", out["f2_mixture"]["means_2"], [round(w, 3) for w in out["f2_mixture"]["weights_2"]], [round(s, 3) for s in out["f2_mixture"]["sds_2"]])
print("SD by commitQ:", [(p_["quintile"], round(p_["sd_direction"], 3), round(p_["pct_rightward"], 2), p_["n"]) for p_ in prof])
print(f"F={F_stat:.2f} p_perm={p_perm_F:.4f}; logit beta={beta:.2f} p={p_logit:.2e} OR/0.5={np.exp(0.5*beta):.2f}")
print("minima:", [(round(a, 2), round(b, 2)) for a, b, _, _ in mins], "naive boot>=2:", out["f2_landscape"]["bootstrap_n_minima"]["pct_ge2"])
print("basin populations:", out["f2_landscape"]["basin_populations"]["populations_sorted"][:6],
      "substantial:", out["f2_landscape"]["basin_populations"]["n_substantial_basins_ge10pct"],
      "boot pct>=2 substantial:", out["f2_landscape"]["bootstrap_substantial_basins"]["pct_ge2"])
print(f"U ATYP={U_atyp.mean():.2f} TYP={U_typ.mean():.2f} p={perm_p_U:.4f} d={out['f2_landscape']['U_individuals']['cohen_d']:.2f}")
print(f"confinement TYP={out['f2_stability']['confinement_TYP']:.3f} ATYP={out['f2_stability']['confinement_ATYP']:.3f} p={out['f2_stability']['confinement_perm_p']:.4f}")
print("rightward% low vs high commit:", out["f2_lowcommit_region"]["pct_rightward_low"], out["f2_lowcommit_region"]["pct_rightward_high"], "Fisher p:", round(out["f2_lowcommit_region"]["fisher_p"], 5))
print("== FDR ==")
for k_, v in out["fdr_family"].items():
    print(f"{k_:26s} p={v['p']:.4g} q={v['q']:.4g}")
