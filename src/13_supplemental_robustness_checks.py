#!/usr/bin/env python3
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

SEED = 20260416
rng = np.random.default_rng(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "features.csv")
OUT_PATH = os.path.join(BASE_DIR, "outputs", "13_supplemental_robustness.json")

df = pd.read_csv(DATA_PATH)

LANG_COLS = [
    "LANG_SENTCORE_PROD", "LANG_SENTCORE_LISN", "LANG_SENTCORE_READ",
    "LANG_SENTHUBS_PROD", "LANG_SENTHUBS_LISN", "LANG_SENTHUBS_READ",
]

# leave-one-task-out sign agreement check
L = df[LANG_COLS].to_numpy(dtype=float)
d = L.mean(axis=1)
n_subj, n_tasks = L.shape

loto_agr = np.zeros(n_subj)
for m in range(n_tasks):
    other_mean = np.delete(L, m, axis=1).mean(axis=1)
    loto_agr += (np.sign(L[:, m]) == np.sign(other_mean)).astype(float)
loto_agr /= n_tasks

right_mask = d < 0
left_mask = d >= 0
atyp_mask = (df["LABEL_MMHC2"] == "ATYP").to_numpy()
typ_mask = (df["LABEL_MMHC2"] == "TYP").to_numpy()

n_right = int(right_mask.sum())
n_mc = 2000
null_loto_means = np.empty(n_mc)
for b in range(n_mc):
    Z = rng.standard_normal((n_right, n_tasks))
    agr_b = np.zeros(n_right)
    for m in range(n_tasks):
        om = np.delete(Z, m, axis=1).mean(axis=1)
        agr_b += (np.sign(Z[:, m]) == np.sign(om)).astype(float)
    null_loto_means[b] = (agr_b / n_tasks).mean()

obs_loto_right = float(loto_agr[right_mask].mean())
p_loto_noise = float((np.sum(null_loto_means >= obs_loto_right) + 1) / (n_mc + 1))

# density-potential null-model checks
sub = df.dropna(subset=["DER_lang_direction", "DER_att_commit", "DER_num_commit"]).copy()
d_sub = sub["DER_lang_direction"].to_numpy()
cA_z = (sub["DER_att_commit"].to_numpy() - sub["DER_att_commit"].mean()) / sub["DER_att_commit"].std(ddof=1)
cN_z = (sub["DER_num_commit"].to_numpy() - sub["DER_num_commit"].mean()) / sub["DER_num_commit"].std(ddof=1)
cNL_sub = 0.5 * (cA_z + cN_z)
atyp_sub = (sub["LABEL_MMHC2"] == "ATYP").to_numpy()
n_cc = len(sub)
n_atyp_cc = int(atyp_sub.sum())

X = np.vstack([d_sub, cNL_sub])
kde = stats.gaussian_kde(X, bw_method="scott")
U_obs = -np.log(np.maximum(kde(X), 1e-300))

def cohen_d(x1, x0):
    n1, n0 = len(x1), len(x0)
    s = np.sqrt(((n1 - 1) * x1.var(ddof=1) + (n0 - 1) * x0.var(ddof=1)) / (n1 + n0 - 2))
    return float((x1.mean() - x0.mean()) / s)

obs_delta_U = float(U_obs[atyp_sub].mean() - U_obs[~atyp_sub].mean())
obs_d_U = cohen_d(U_obs[atyp_sub], U_obs[~atyp_sub])

null_rand_dU = np.empty(n_mc)
for b in range(n_mc):
    idx = rng.choice(n_cc, size=n_atyp_cc, replace=False)
    m = np.zeros(n_cc, dtype=bool)
    m[idx] = True
    null_rand_dU[b] = U_obs[m].mean() - U_obs[~m].mean()

mu_2d = X.mean(axis=1)
cov_2d = np.cov(X)
null_gauss_dU = np.empty(n_mc)
null_gauss_d = np.empty(n_mc)
for b in range(n_mc):
    Xb = rng.multivariate_normal(mu_2d, cov_2d, size=n_cc).T
    kde_b = stats.gaussian_kde(Xb, bw_method="scott")
    Ub = -np.log(np.maximum(kde_b(Xb), 1e-300))
    tail_idx = np.argsort(Xb[0])[:n_atyp_cc]
    mb = np.zeros(n_cc, dtype=bool)
    mb[tail_idx] = True
    null_gauss_dU[b] = Ub[mb].mean() - Ub[~mb].mean()
    null_gauss_d[b] = cohen_d(Ub[mb], Ub[~mb])

p_gauss_dU = float((np.sum(null_gauss_dU >= obs_delta_U) + 1) / (n_mc + 1))

# spearman rank correlation helper
def corr_pair(df_in, col1, col2):
    s = df_in[[col1, col2]].dropna()
    pr, pp = stats.pearsonr(s[col1], s[col2])
    sr, sp = stats.spearmanr(s[col1], s[col2])
    return {"n": int(len(s)), "pearson_r": round(float(pr), 4), "pearson_p": float(pp),
            "spearman_rho": round(float(sr), 4), "spearman_p": float(sp)}

typ_df = df[df["LABEL_MMHC2"] == "TYP"]

# check subject id uniqueness
id_audit = {
    "n_rows": int(len(df)),
    "n_unique_id": int(df["id"].nunique()),
    "n_unique_id_2020": int(df["id_2020"].nunique()),
    "one_to_one_unique": bool(df["id"].nunique() == len(df) and df["id_2020"].nunique() == len(df)),
}

results = {
    "seed": SEED,
    "id_audit": id_audit,
    "loto_sign_agreement": {
        "composite_rightward_n": n_right,
        "composite_rightward_loto_mean": round(obs_loto_right, 4),
        "composite_leftward_loto_mean": round(float(loto_agr[left_mask].mean()), 4),
        "atyp_loto_mean": round(float(loto_agr[atyp_mask].mean()), 4),
        "typ_loto_mean": round(float(loto_agr[typ_mask].mean()), 4),
        "pure_noise_null_mean": round(float(null_loto_means.mean()), 4),
        "pure_noise_null_95_hi": round(float(np.quantile(null_loto_means, 0.95)), 4),
        "p_vs_pure_noise_null": p_loto_noise,
    },
    "delta_U_null_models": {
        "n_complete_cases": n_cc,
        "n_atyp_complete_cases": n_atyp_cc,
        "observed_delta_U": round(obs_delta_U, 4),
        "observed_cohen_d": round(obs_d_U, 4),
        "random_subgroup_null_delta_U_mean": round(float(null_rand_dU.mean()), 4),
        "random_subgroup_null_delta_U_95_hi": round(float(np.quantile(null_rand_dU, 0.95)), 4),
        "unimodal_gaussian_tail_delta_U_mean": round(float(null_gauss_dU.mean()), 4),
        "unimodal_gaussian_tail_delta_U_95_ci": [
            round(float(np.quantile(null_gauss_dU, 0.025)), 4),
            round(float(np.quantile(null_gauss_dU, 0.975)), 4),
        ],
        "unimodal_gaussian_tail_cohen_d_mean": round(float(null_gauss_d.mean()), 4),
        "p_obs_gt_gaussian_tail": p_gauss_dU,
    },
    "spearman_checks": {
        "lang_commit_vs_att_commit": corr_pair(df, "DER_lang_commit", "DER_att_commit"),
        "lang_commit_vs_num_commit": corr_pair(df, "DER_lang_commit", "DER_num_commit"),
        "att_commit_vs_num_commit": corr_pair(df, "DER_att_commit", "DER_num_commit"),
        "within_typ_dir_vs_att_commit": corr_pair(typ_df, "DER_lang_direction", "DER_att_commit"),
    },
}

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
