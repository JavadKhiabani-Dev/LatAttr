#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(20261129)
ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
ind = np.load(ROOT / "outputs" / "03_individual_indices.npz", allow_pickle=True)

LANG = ["LANG_SENTCORE_PROD", "LANG_SENTCORE_LISN", "LANG_SENTCORE_READ",
        "LANG_SENTHUBS_PROD", "LANG_SENTHUBS_LISN", "LANG_SENTHUBS_READ"]
g_hat = ind["g_hat"].astype(float)
b_hat = ind["b_hat"].astype(float)
cert = ind["certainty"].astype(float)
p_left = ind["p_leftward"].astype(float)
p_low = ind["p_low"].astype(float)
lab = f["LABEL_MMHC2"].to_numpy()
d = f["DER_lang_direction"].to_numpy(float)

out = {}

lz = (f[LANG] - f[LANG].mean()) / f[LANG].std(ddof=1)
hA = lz[["LANG_SENTCORE_PROD", "LANG_SENTHUBS_LISN", "LANG_SENTCORE_READ"]].mean(axis=1)
hB = lz[["LANG_SENTCORE_LISN", "LANG_SENTHUBS_PROD", "LANG_SENTHUBS_READ"]].mean(axis=1)
m = hA.notna() & hB.notna()
r_split = float(stats.pearsonr(hA[m], hB[m])[0])
sb = 2 * r_split / (1 + r_split)
out["split_half_language_direction"] = {"r": r_split, "spearman_brown": float(sb), "n": int(m.sum())}

cons = f["DER_lang_sign_consistency"].to_numpy(float)
frac_left = f["DER_lang_frac_leftward"].to_numpy(float)
mc = np.isfinite(g_hat) & np.isfinite(cons)
rho_g, p_g = stats.spearmanr(g_hat[mc], cons[mc])
rho_absd, p_absd = stats.spearmanr(np.abs(d[mc]), cons[mc])
ehi = f.EHI.to_numpy(float)
rho_ehi, p_ehi = stats.spearmanr(ehi[mc], cons[mc])

# pearson partial correlation
def partial_r(x, y, z):
    A = np.column_stack([np.ones_like(z), z])
    bx, *_ = np.linalg.lstsq(A, x, rcond=None)
    by, *_ = np.linalg.lstsq(A, y, rcond=None)
    rx, ry = x - A @ bx, y - A @ by
    return float(stats.pearsonr(rx, ry)[0])

# spearman partial correlation
def partial_rho(x, y, z):
    rx_ = stats.rankdata(x); ry_ = stats.rankdata(y); rz_ = stats.rankdata(z)
    return partial_r(rx_, ry_, rz_)

pr_g = partial_r(g_hat[mc], cons[mc], np.abs(d[mc]))
pr_ehi = partial_r(ehi[mc], cons[mc], np.abs(d[mc]))
prho_g = partial_rho(g_hat[mc], cons[mc], np.abs(d[mc]))
prho_ehi = partial_rho(ehi[mc], cons[mc], np.abs(d[mc]))

# permutation test for group difference
def perm_group_diff(x, atyp_mask, n_perm=5000, alternative="atyp_lower", seed=20260102):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    s_, am = x[ok], atyp_mask[ok]
    obs = float(np.mean(s_[am]) - np.mean(s_[~am]))
    r_ = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        pp_ = r_.permutation(s_)
        dif = np.mean(pp_[am]) - np.mean(pp_[~am])
        cnt += (dif <= obs) if alternative == "atyp_lower" else (dif >= obs)
    return obs, (cnt + 1) / (n_perm + 1)

obs_cons, p_cons = perm_group_diff(cons, lab == "ATYP", alternative="atyp_lower")
out["consistency"] = {
    "spearman_g": {"rho": float(rho_g), "p": float(p_g), "n": int(mc.sum())},
    "spearman_absd": {"rho": float(rho_absd), "p": float(p_absd)},
    "spearman_EHI": {"rho": float(rho_ehi), "p": float(p_ehi)},
    "partial_r_g_given_absd": pr_g,
    "partial_r_EHI_given_absd": pr_ehi,
    "partial_rho_g_given_absd": prho_g,
    "partial_rho_EHI_given_absd": prho_ehi,
    "mean_consistency_TYP": float(np.nanmean(cons[lab == "TYP"])),
    "mean_consistency_ATYP": float(np.nanmean(cons[lab == "ATYP"])),
    "consistency_ATYP_minus_TYP": obs_cons, "perm_p_consistency_ATYP_lower": p_cons,
    "mean_frac_leftward_ATYP": float(np.nanmean(frac_left[lab == "ATYP"])),
    "mean_frac_leftward_TYP": float(np.nanmean(frac_left[lab == "TYP"])),
    "mean_plow_ATYP": float(np.nanmean(p_low[lab == "ATYP"])),
    "mean_plow_TYP": float(np.nanmean(p_low[lab == "TYP"])),
    "mean_pleftward_ATYP": float(np.nanmean(p_left[lab == "ATYP"])),
    "mean_pleftward_TYP": float(np.nanmean(p_left[lab == "TYP"])),
    "mean_certainty_ATYP": float(np.nanmean(cert[lab == "ATYP"])),
    "mean_certainty_TYP": float(np.nanmean(cert[lab == "TYP"])),
    "labels": {"spearman_*": "simple Spearman rank correlation",
               "partial_r_*": "Pearson partial correlation (OLS residuals)",
               "partial_rho_*": "Spearman partial correlation (rank residuals)"},
}

COGS = {"COG_SPA": "Visuospatial PC1", "COG_PHONO": "Phonological PC2", "COG_MEM": "Verbal memory PC3",
        "COG_VERB": "Verbal PC4", "COG_MRT": "Mental rotation", "COG_RAVEN": "Raven IQ"}
cov = np.column_stack([np.ones(len(f)), f.AGE.to_numpy(float), (f.SEX == "F").astype(float)])
med = np.nanmedian(cov, axis=0)
cov = np.where(np.isfinite(cov), cov, med)
res_cog = []
for c, nm in COGS.items():
    y = f[c].to_numpy(float)
    for pname, pred in [("commit_general", f.DER_commit_general.to_numpy(float)),
                        ("g_hat", g_hat),
                        ("lang_direction", d)]:
        X = np.column_stack([cov, pred])
        mm = np.isfinite(X).all(axis=1) & np.isfinite(y)
        if mm.sum() < 100:
            continue
        Xm, ym = X[mm], y[mm]
        beta, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        resid = ym - Xm @ beta
        dof = mm.sum() - Xm.shape[1]
        s2 = resid @ resid / dof
        se = np.sqrt(np.diag(np.linalg.inv(Xm.T @ Xm) * s2))
        t = beta[-1] / se[-1]
        p = 2 * (1 - stats.t.cdf(abs(t), dof))
        sst = ((ym - ym.mean()) ** 2).sum()
        pes = (sst - resid @ resid) / sst if sst > 0 else float("nan")
        res_cog.append({"cognitive": nm, "predictor": pname, "beta": float(beta[-1]),
                        "t": float(t), "p": float(p), "partial_eta_sq": float(pes), "n": int(mm.sum())})
pv = np.array([r["p"] for r in res_cog])
qq = stats.false_discovery_control(pv, method="bh")
for r, q in zip(res_cog, qq):
    r["q"] = float(q)
out["cognitive_correlates"] = res_cog

m = np.isfinite(g_hat) & np.isfinite(ehi)
r_ehi_g, p_ehi_g = stats.pearsonr(ehi[m], g_hat[m])
r_ehi_b, p_ehi_b = stats.pearsonr(ehi[m], b_hat[m])
r_ehi_pl, p_ehi_pl = stats.pearsonr(ehi[m], p_low[m])
r_ehi_cert, p_ehi_cert = stats.pearsonr(ehi[m], cert[m])
out["handedness_vs_attractor"] = {
    "r_EHI_g": float(r_ehi_g), "p_EHI_g": float(p_ehi_g),
    "r_EHI_b": float(r_ehi_b), "p_EHI_b": float(p_ehi_b),
    "r_EHI_plow": float(r_ehi_pl), "p_EHI_plow": float(p_ehi_pl),
    "r_EHI_certainty": float(r_ehi_cert), "p_EHI_certainty": float(p_ehi_cert),
    "r_squared_EHI_g": float(r_ehi_g ** 2),
    "r_squared_EHI_b": float(r_ehi_b ** 2),
    "r_squared_EHI_plow": float(r_ehi_pl ** 2),
    "r_squared_EHI_certainty": float(r_ehi_cert ** 2),
    "pct_shared_variance_EHI_g": float(100 * r_ehi_g ** 2),
    "n": int(m.sum()),
    "note": "r is Pearson; r_squared is squared r (shared variance); EHI = handedness strength",
}

pdf = pd.DataFrame({
    "id": f.id, "label_mmhc2": f.LABEL_MMHC2, "label_mmhc3": f.LABEL_MMHC3,
    "lang_direction": d, "lang_commit": f.DER_lang_commit,
    "att_commit": f.DER_att_commit, "num_commit": f.DER_num_commit,
    "commit_general": f.DER_commit_general, "g_hat": g_hat, "b_hat": b_hat,
    "p_leftward": p_left, "directional_certainty": cert, "p_low_regime": p_low,
    "sign_consistency": cons, "frac_leftward": frac_left, "EHI": ehi,
})
pdf.to_csv(ROOT / "outputs" / "04_individual.csv", index=False)
out["n_saved"] = int(len(pdf))

with open(ROOT / "outputs" / "04_individual.json", "w") as fh:
    # save individual analysis results
    json.dump(out, fh, indent=1)

print("split-half r =", round(r_split, 3), "SB =", round(sb, 3))
print("consistency (TRUE cross-task agreement): g rho =", round(rho_g, 3), "p = %.2e" % p_g,
      "| |d| rho =", round(rho_absd, 3), "| EHI rho =", round(rho_ehi, 3), "p = %.3f" % p_ehi)
print("partial r (g|||d|) =", round(pr_g, 3), " partial r (EHI|||d|) =", round(pr_ehi, 3),
      "| partial rho (g|||d|) =", round(prho_g, 3), " partial rho (EHI|||d|) =", round(prho_ehi, 3))
print("consistency TYP/ATYP: %.3f / %.3f  diff=%+.3f p=%.4f" %
      (out["consistency"]["mean_consistency_TYP"], out["consistency"]["mean_consistency_ATYP"],
       obs_cons, p_cons))
print("frac leftward TYP/ATYP:", round(out["consistency"]["mean_frac_leftward_TYP"], 3),
      round(out["consistency"]["mean_frac_leftward_ATYP"], 3))
print("p_leftward ATYP/TYP:", round(out["consistency"]["mean_pleftward_ATYP"], 3),
      round(out["consistency"]["mean_pleftward_TYP"], 3))
print("certainty ATYP/TYP:", round(out["consistency"]["mean_certainty_ATYP"], 3),
      round(out["consistency"]["mean_certainty_TYP"], 3))
print("EHI vs g: r=%.3f (r^2=%.3f, %.1f%% shared) p=%.3f | EHI vs b: r=%.3f | EHI vs p_low: r=%.3f"
      % (r_ehi_g, r_ehi_g ** 2, 100 * r_ehi_g ** 2, p_ehi_g, r_ehi_b, r_ehi_pl))
print("cognitive correlates (q<0.05):")
for r in res_cog:
    if r["q"] < 0.05:
        print("   %-22s ~ %-14s beta=%+.3f t=%+.2f p=%.4g q=%.3f" %
              (r["cognitive"], r["predictor"], r["beta"], r["t"], r["p"], r["q"]))
print("all cognitive tests n =", len(res_cog))
