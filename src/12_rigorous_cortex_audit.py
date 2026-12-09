#!/usr/bin/env python3
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
att = json.load(open(ROOT / "outputs" / "03_attractor.json"))
ind_df = pd.read_csv(ROOT / "outputs" / "04_individual.csv")
u11a = json.load(open(ROOT / "outputs" / "11a_ipw_and_leakfree.json"))
u11b = json.load(open(ROOT / "outputs" / "11b_circuit_cv_and_m4_ext.json"))
oof0 = np.load(ROOT / "outputs" / "05_oof.npz")
oof11 = np.load(ROOT / "outputs" / "11a_leakfree_oof.npz")

y = (f["LABEL_MMHC2"] == "ATYP").astype(int).to_numpy()
is_lh = (f["MP"] == "LH").to_numpy()
d_obs = f["DER_lang_direction"].to_numpy(float)
att_obs = f["DER_att_commit"].to_numpy(float)
num_obs = f["DER_num_commit"].to_numpy(float)
cNL_obs = (att_obs + num_obs) / 2.0
m_cNL = np.isfinite(d_obs) & np.isfinite(cNL_obs)

def roc_auc_np(y_true, y_score):
    y_true = np.asarray(y_true, float); y_score = np.asarray(y_score, float)
    order = np.argsort(-y_score, kind="mergesort")
    y_t = y_true[order]; s_t = y_score[order]
    distinct = np.where(np.diff(s_t))[0]
    thr_idx = np.r_[distinct, y_t.size - 1]
    tps = np.r_[0.0, np.cumsum(y_t)[thr_idx]]
    fps = np.r_[0.0, np.cumsum(1.0 - y_t)[thr_idx]]
    return float(np.trapezoid(tps / max(tps[-1], 1e-12), fps / max(fps[-1], 1e-12)))

# compute precision-recall auc
def pr_auc_np(y_true, y_score):
    y_true = np.asarray(y_true, float); y_score = np.asarray(y_score, float)
    order = np.argsort(-y_score, kind="mergesort")
    y_t = y_true[order]
    tps = np.cumsum(y_t)
    rec = tps / max(y_t.sum(), 1e-12)
    prec = tps / np.arange(1, len(y_t) + 1)
    return float(np.sum(prec[y_t == 1]) / max(y_t.sum(), 1e-12))

pnames = att["structure"]["param_sets"]["M4"]
post_m4 = np.array(att["abc"]["M4"]["posterior_sample"])
corr_mat = np.corrcoef(post_m4.T)
strong_pairs = []
for i in range(len(pnames)):
    for j in range(i + 1, len(pnames)):
        r_ij = float(corr_mat[i, j])
        if abs(r_ij) >= 0.30:
            strong_pairs.append({"p1": pnames[i], "p2": pnames[j], "r": r_ij})
strong_pairs.sort(key=lambda x: abs(x["r"]), reverse=True)

M4_BOUNDS = [
    (-1.5, 0.5), (0.02, 0.6), (0.04, 0.45), (0.15, 0.90), (0.3, 2.5),
    (0.05, 1.0), (0.2, 1.5), (0.05, 0.35), (0.01, 0.30), (0.10, 0.60),
    (0.3, 2.5), (0.1, 1.0), (0.0, 2.0), (0.0, 2.0), (0.05, 1.0),
    (0.05, 1.0), (0.0, 0.95)
]
concentration = []
for i, pn in enumerate(pnames):
    lo, hi = M4_BOUNDS[i]
    prior_sd = (hi - lo) / np.sqrt(12.0)
    post_sd = float(post_m4[:, i].std(ddof=1))
    concentration.append({
        "param": pn, "post_sd": post_sd, "prior_sd": float(prior_sd),
        "sd_ratio": float(post_sd / prior_sd),
        "weak_in_recovery": pn in att["recovery_weak_params"],
    })

print("=== PHASE 2: M4 POSTERIOR COLLINEARITY (|r| >= 0.30) ===")
for sp in strong_pairs[:10]:
    print(f"  {sp['p1']} <-> {sp['p2']}: r = {sp['r']:+.3f}")

cv_folds = u11b["cv5_folds"]
# paired bootstrap comparison across cv folds
def paired_cv_compare(m_a, m_b, seed=301):
    z_a_folds = np.array([r["test_mean_abs_z"] for r in cv_folds[m_a]])
    z_b_folds = np.array([r["test_mean_abs_z"] for r in cv_folds[m_b]])
    diff_folds = z_b_folds - z_a_folds
    stat_a = np.mean([r["test_abs_z_vec"] for r in cv_folds[m_a]], axis=0)
    stat_b = np.mean([r["test_abs_z_vec"] for r in cv_folds[m_b]], axis=0)
    stat_diff = stat_b - stat_a
    rr = np.random.default_rng(seed)
    boot_diffs = np.array([np.mean(rr.choice(stat_diff, size=19, replace=True)) for _ in range(5000)])
    ci = [float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))]
    p_two = float(2 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))
    w_stat, w_p = stats.wilcoxon(stat_b, stat_a)
    return {
        "model_a": m_a, "model_b": m_b,
        "mean_z_a": float(z_a_folds.mean()), "mean_z_b": float(z_b_folds.mean()),
        "diff_b_minus_a": float(diff_folds.mean()),
        "fold_diffs": [float(x) for x in diff_folds],
        "b_better_folds": int(np.sum(diff_folds < 0)),
        "stat_boot_ci95": ci, "stat_boot_p": min(p_two, 1.0),
        "wilcoxon_p": float(w_p),
        "n_stats_b_better": int(np.sum(stat_diff < 0)),
    }

m3_vs_m4 = paired_cv_compare("M3", "M4", 301)
m3_vs_m4p = paired_cv_compare("M3", "M4_pars", 302)
m4_vs_m4p = paired_cv_compare("M4", "M4_pars", 303)
m2p_vs_m3 = paired_cv_compare("M2p", "M3", 304)
m2_vs_m3 = paired_cv_compare("M2", "M3", 305)
m1_vs_m3 = paired_cv_compare("M1", "M3", 306)

print("\n=== PHASE 3: PAIRED 5-FOLD CV MODEL COMPARISONS ===")
for comp in [m3_vs_m4, m3_vs_m4p, m4_vs_m4p, m2p_vs_m3, m2_vs_m3, m1_vs_m3]:
    print(f"  {comp['model_a']} vs {comp['model_b']}: diff={comp['diff_b_minus_a']:+.3f} "
          f"(95% CI [{comp['stat_boot_ci95'][0]:+.3f}, {comp['stat_boot_ci95'][1]:+.3f}], "
          f"boot p={comp['stat_boot_p']:.3f}, Wilcoxon p={comp['wilcoxon_p']:.3f}, "
          f"better in {comp['b_better_folds']}/5 folds, {comp['n_stats_b_better']}/19 stats)")

# evaluate landscape sensitivity across bandwidths
def kde_basin_eval(d_vals, c_vals, w_vals, bw_mult=1.0, grid_n=45):
    w_norm = w_vals / w_vals.sum()
    n_eff = (w_vals.sum() ** 2) / np.sum(w_vals ** 2)
    mu_d = np.sum(w_norm * d_vals); sd_d = np.sqrt(np.sum(w_norm * (d_vals - mu_d) ** 2))
    mu_c = np.sum(w_norm * c_vals); sd_c = np.sqrt(np.sum(w_norm * (c_vals - mu_c) ** 2))
    bw_d = bw_mult * sd_d * (n_eff ** (-1.0 / 6.0))
    bw_c = bw_mult * sd_c * (n_eff ** (-1.0 / 6.0))
    gx = np.linspace(d_vals.min() - 0.3, d_vals.max() + 0.3, grid_n)
    gy = np.linspace(c_vals.min() - 0.3, c_vals.max() + 0.3, grid_n)
    XX, YY = np.meshgrid(gx, gy)
    dx = (XX[:, :, None] - d_vals[None, None, :]) / bw_d
    dy = (YY[:, :, None] - c_vals[None, None, :]) / bw_c
    dens = np.sum(w_norm[None, None, :] * np.exp(-0.5 * (dx**2 + dy**2)), axis=2) / (2 * np.pi * bw_d * bw_c)
    supp = dens >= 0.05 * dens.max()
    U = -np.log(np.maximum(dens, 1e-12))
    minima = []
    for r in range(1, grid_n - 1):
        for c in range(1, grid_n - 1):
            if not supp[r, c]: continue
            patch = U[r-1:r+2, c-1:c+2]
            if U[r, c] <= patch.min() + 1e-12 and U[r, c] < np.sort(patch.ravel())[1]:
                minima.append((r, c))
    if not minima:
        minima = [np.unravel_index(np.argmin(np.where(supp, U, np.inf)), U.shape)]
    ix = np.clip(np.searchsorted(gx, d_vals), 1, grid_n - 2)
    iy = np.clip(np.searchsorted(gy, c_vals), 1, grid_n - 2)
    basin_w = np.zeros(len(minima))
    for k in range(len(d_vals)):
        r, c = iy[k], ix[k]
        for _ in range(70):
            patch = U[max(0, r-1):min(grid_n, r+2), max(0, c-1):min(grid_n, c+2)]
            dr, dc = np.unravel_index(np.argmin(patch), patch.shape)
            nr, nc = max(0, r-1) + dr, max(0, c-1) + dc
            if (nr, nc) == (r, c): break
            r, c = nr, nc
        basin_w[int(np.argmin([(r - mr)**2 + (c - mc)**2 for mr, mc in minima]))] += w_norm[k]
    n_subst = int(np.sum(basin_w >= 0.10))
    U_ind = np.empty(len(d_vals))
    for k in range(len(d_vals)):
        p_k = np.sum(w_norm * np.exp(-0.5 * (((d_vals[k] - d_vals)/bw_d)**2 + ((c_vals[k] - c_vals)/bw_c)**2))) / (2 * np.pi * bw_d * bw_c)
        U_ind[k] = -np.log(max(p_k, 1e-12))
    return n_subst, U_ind, float(n_eff)

d_c, c_c, y_c, lh_c = d_obs[m_cNL], cNL_obs[m_cNL], y[m_cNL], is_lh[m_cNL]
w_unw = np.ones(len(d_c))
p_lh_s = float(is_lh.mean())
w_ipw10 = np.where(lh_c, 0.10 / p_lh_s, 0.90 / (1.0 - p_lh_s))

q20 = float(np.quantile(c_c, 0.20))
shelf_obs = {
    "n_complete": int(len(d_c)),
    "n_lowest_quintile": int(np.sum(c_c <= q20)),
    "n_rightward_complete": int(np.sum(d_c < 0)),
    "n_rightward_in_lowest_quintile": int(np.sum((d_c < 0) & (c_c <= q20))),
    "n_atyp_complete": int(np.sum(y_c == 1)),
    "n_atyp_in_lowest_quintile": int(np.sum((y_c == 1) & (c_c <= q20))),
}

bw_grid = []
for wname, wv in [("Unweighted", w_unw), ("IPW_10pct_LH", w_ipw10)]:
    p_res = wv / wv.sum()
    for mult in [0.75, 1.00, 1.25, 1.50]:
        nb, U_i, neff = kde_basin_eval(d_c, c_c, wv, bw_mult=mult, grid_n=45)
        wa, wt = wv[y_c == 1], wv[y_c == 0]
        ma = float(np.sum(wa * U_i[y_c == 1]) / wa.sum())
        mt = float(np.sum(wt * U_i[y_c == 0]) / wt.sum())
        va = float(np.sum(wa * (U_i[y_c == 1] - ma)**2) / wa.sum())
        vt = float(np.sum(wt * (U_i[y_c == 0] - mt)**2) / wt.sum())
        du = ma - mt; dw = float(du / np.sqrt(0.5 * (va + vt)))
        rr = np.random.default_rng(500 + int(mult * 100) + (0 if wname == "Unweighted" else 1000))
        ge2 = 0
        for _ in range(300):
            ii = rr.choice(len(d_c), size=len(d_c), replace=True, p=p_res)
            nb_b, _, _ = kde_basin_eval(d_c[ii], c_c[ii], np.ones(len(ii)), bw_mult=mult, grid_n=32)
            if nb_b >= 2: ge2 += 1
        bw_grid.append({
            "weighting": wname, "bw_mult": mult, "n_eff": neff,
            "n_basins": nb, "boot_ge2_pct": float(ge2 / 300.0),
            "delta_U": float(du), "cohens_d_U": dw,
        })

print("\n=== PHASE 5: BANDWIDTH x WEIGHTING LANDSCAPE SENSITIVITY ===")
for r in bw_grid:
    print(f"  {r['weighting']:12s} bw={r['bw_mult']:.2f}x (n_eff={r['n_eff']:.1f}): basins={r['n_basins']}, ge2_boot={100*r['boot_ge2_pct']:.1f}%, dU={r['delta_U']:.2f}, d={r['cohens_d_U']:.2f}")

# audit atypical subgroup heterogeneity
atyp_df = f[f["LABEL_MMHC2"] == "ATYP"].copy()
gmm_counts = atyp_df["LABEL_GMM"].value_counts(dropna=False).to_dict()
atyp_right = atyp_df[atyp_df["DER_lang_direction"] < 0]
atyp_bilat = atyp_df[atyp_df["DER_lang_direction"] >= 0]

def grp_summary(sub_df):
    return {
        "n": int(len(sub_df)),
        "lang_dir_mean": float(sub_df["DER_lang_direction"].mean()),
        "lang_dir_sd": float(sub_df["DER_lang_direction"].std(ddof=1)) if len(sub_df) > 1 else None,
        "att_commit_mean": float(sub_df["DER_att_commit"].mean()),
        "att_commit_sd": float(sub_df["DER_att_commit"].std(ddof=1)) if len(sub_df) > 1 else None,
        "num_commit_mean": float(sub_df["DER_num_commit"].mean()),
        "num_commit_sd": float(sub_df["DER_num_commit"].std(ddof=1)) if len(sub_df) > 1 else None,
        "sign_agr_mean": float(sub_df["DER_lang_sign_consistency"].mean()),
        "ehi_mean": float(sub_df["EHI"].mean()),
        "pct_lh": float((sub_df["MP"] == "LH").mean()),
    }

sub_hetero = {
    "gmm_within_atyp": {str(k): int(v) for k, v in gmm_counts.items()},
    "atyp_rightward_d_lt_0": grp_summary(atyp_right),
    "atyp_nonrightward_d_ge_0": grp_summary(atyp_bilat),
}
if len(atyp_bilat) >= 2:
    u_att, p_att = stats.mannwhitneyu(atyp_right["DER_att_commit"].dropna(), atyp_bilat["DER_att_commit"].dropna())
    u_agr, p_agr = stats.mannwhitneyu(atyp_right["DER_lang_sign_consistency"].dropna(), atyp_bilat["DER_lang_sign_consistency"].dropna())
    sub_hetero["mwu_right_vs_nonright_att_p"] = float(p_att)
    sub_hetero["mwu_right_vs_nonright_agr_p"] = float(p_agr)

oof_A = np.nanmean(oof0["A_hand"], axis=0) if oof0["A_hand"].ndim == 2 else oof0["A_hand"]
oof_B = np.nanmean(oof0["B_demo_struct"], axis=0) if oof0["B_demo_struct"].ndim == 2 else oof0["B_demo_struct"]
oof_C = np.nanmean(oof0["C_nl_tasks"], axis=0) if oof0["C_nl_tasks"].ndim == 2 else oof0["C_nl_tasks"]
oof_Elf = np.nanmean(oof11["E_leakfree"], axis=0)
oof_Eonly = np.nanmean(oof11["E_only"], axis=0)

atyp_idxs = np.where(y == 1)[0]
loao_att_d, loao_auc_C, loao_auc_Elf = [], [], []
for drop_i in atyp_idxs:
    keep = np.ones(len(y), dtype=bool); keep[drop_i] = False
    a_t = att_obs[keep & (y == 0)]; a_t = a_t[np.isfinite(a_t)]
    a_a = att_obs[keep & (y == 1)]; a_a = a_a[np.isfinite(a_a)]
    d_val = (a_t.mean() - a_a.mean()) / np.sqrt(0.5 * (a_t.var(ddof=1) + a_a.var(ddof=1)))
    loao_att_d.append(float(d_val))
    loao_auc_C.append(roc_auc_np(y[keep], oof_C[keep]))
    loao_auc_Elf.append(roc_auc_np(y[keep], oof_Elf[keep]))

loao_res = {
    "n_atyp": int(len(atyp_idxs)),
    "att_cohens_d_min_max": [float(min(loao_att_d)), float(max(loao_att_d))],
    "auc_C_min_max": [float(min(loao_auc_C)), float(max(loao_auc_C))],
    "auc_C_sd": float(np.std(loao_auc_C, ddof=1)),
    "auc_Elf_min_max": [float(min(loao_auc_Elf)), float(max(loao_auc_Elf))],
    "auc_Elf_sd": float(np.std(loao_auc_Elf, ddof=1)),
}

print("\n=== PHASE 6 & 8: ATYPICAL HETEROGENEITY & LOAO INFLUENCE ===")
print("  GMM within ATYP (n=30):", sub_hetero["gmm_within_atyp"])
print(f"  ATYP rightward (d<0, n={sub_hetero['atyp_rightward_d_lt_0']['n']}): dir={sub_hetero['atyp_rightward_d_lt_0']['lang_dir_mean']:.3f}, att={sub_hetero['atyp_rightward_d_lt_0']['att_commit_mean']:.3f}, agr={sub_hetero['atyp_rightward_d_lt_0']['sign_agr_mean']:.3f}")
print(f"  ATYP non-right (d>=0, n={sub_hetero['atyp_nonrightward_d_ge_0']['n']}): dir={sub_hetero['atyp_nonrightward_d_ge_0']['lang_dir_mean']:.3f}, att={sub_hetero['atyp_nonrightward_d_ge_0']['att_commit_mean']:.3f}, agr={sub_hetero['atyp_nonrightward_d_ge_0']['sign_agr_mean']:.3f}")
print(f"  LOAO att Cohen's d range: [{loao_res['att_cohens_d_min_max'][0]:.3f}, {loao_res['att_cohens_d_min_max'][1]:.3f}]")
print(f"  LOAO Set C AUC range:     [{loao_res['auc_C_min_max'][0]:.3f}, {loao_res['auc_C_min_max'][1]:.3f}] (SD={loao_res['auc_C_sd']:.4f})")
print(f"  LOAO Set E_lf AUC range:  [{loao_res['auc_Elf_min_max'][0]:.3f}, {loao_res['auc_Elf_min_max'][1]:.3f}] (SD={loao_res['auc_Elf_sd']:.4f})")

# compute expanded classification metrics
ml_expanded = {}
for name, probs in [("A_hand", oof_A), ("B_demo_struct", oof_B), ("C_nl_tasks", oof_C),
                    ("E_leakfree", oof_Elf), ("E_only", oof_Eonly)]:
    prauc = pr_auc_np(y, probs)
    rr = np.random.default_rng(700 + len(name))
    idx0 = np.where(y == 0)[0]; idx1 = np.where(y == 1)[0]
    bs_pr = []
    for _ in range(1000):
        s = np.concatenate([rr.choice(idx0, len(idx0), replace=True), rr.choice(idx1, len(idx1), replace=True)])
        bs_pr.append(pr_auc_np(y[s], probs[s]))
    pred10 = (probs >= 0.10).astype(int)
    tp = int(((pred10 == 1) & (y == 1)).sum()); fp = int(((pred10 == 1) & (y == 0)).sum())
    tn = int(((pred10 == 0) & (y == 0)).sum()); fn = int(((pred10 == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1); bal_acc = 0.5 * (sens + spec)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    ml_expanded[name] = {
        "roc_auc": roc_auc_np(y, probs),
        "pr_auc": prauc, "pr_auc_ci95": [float(np.percentile(bs_pr, 2.5)), float(np.percentile(bs_pr, 97.5))],
        "at_t10": {"sens": float(sens), "spec": float(spec), "prec": float(prec), "bal_acc": float(bal_acc), "f1": float(f1)},
    }

print("\n=== PHASE 7: EXPANDED ML METRICS (PR-AUC, BALANCED ACC @ t=0.10) ===")
for k, v in ml_expanded.items():
    t10 = v["at_t10"]
    print(f"  {k:14s}: ROC={v['roc_auc']:.3f}, PR-AUC={v['pr_auc']:.3f} [{v['pr_auc_ci95'][0]:.3f}, {v['pr_auc_ci95'][1]:.3f}], "
          f"@t=0.10 Sens={t10['sens']:.3f}, Spec={t10['spec']:.3f}, Prec={t10['prec']:.3f}, BalAcc={t10['bal_acc']:.3f}, F1={t10['f1']:.3f}")

out = {
    "phase2_collinearity": strong_pairs,
    "phase2_concentration": concentration,
    "phase3_paired_cv": {
        "M3_vs_M4": m3_vs_m4, "M3_vs_M4_pars": m3_vs_m4p, "M4_vs_M4_pars": m4_vs_m4p,
        "M2p_vs_M3": m2p_vs_m3, "M2_vs_M3": m2_vs_m3, "M1_vs_M3": m1_vs_m3,
    },
    "phase5_shelf_counts": shelf_obs,
    "phase5_bandwidth_sensitivity": bw_grid,
    "phase6_8_atypical_heterogeneity": sub_hetero,
    "phase6_loao_influence": loao_res,
    "phase7_expanded_ml": ml_expanded,
    "elapsed_sec": float(time.time() - t0),
}
with open(ROOT / "outputs" / "12_rigorous_cortex_audit.json", "w") as fp:
    json.dump(out, fp, indent=2)
print(f"\nSaved outputs/12_rigorous_cortex_audit.json in {time.time()-t0:.1f}s!")
