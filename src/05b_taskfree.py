#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(20261201)
ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
att = json.load(open(ROOT / "outputs" / "03_attractor.json"))
pool = np.array(att["abc"]["M4"]["posterior_sample"])

d_obs = f["DER_lang_direction"].to_numpy(float)
att_obs = f["DER_att_commit"].to_numpy(float)
num_obs = f["DER_num_commit"].to_numpy(float)
m0 = np.isfinite(d_obs) & np.isfinite(att_obs) & np.isfinite(num_obs)
N_POP = int(m0.sum())
y = (f["LABEL_MMHC2"] == "ATYP").astype(int).to_numpy()
lab = f["LABEL_MMHC2"].to_numpy()

JS, JC = 1.0, 0.55
PHI = np.tanh

# compute fixed point asymmetry
def fp_asym_big(g, b):
    kL = np.zeros_like(g); kR = np.zeros_like(g)
    for _ in range(300):
        nL = -kL + PHI(g * (JS * kL - JC * kR) + b / 2.0)
        nR = -kR + PHI(g * (JS * kR - JC * kL) - b / 2.0)
        kL = kL + 0.4 * nL; kR = kR + 0.4 * nR
    return kL - kR

r_ = np.random.default_rng(321)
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
    tasks = (rep(th[:, 9], N_POP) * a_lang)[:, None] * np.ones((1, 6)) + r_.normal(0, 1, (T * N_POP, 6)) * tk[:, None]
    dd_ = tasks.mean(axis=1)
    aa_ = rep(th[:, 10], N_POP) * a_att + r_.normal(0, 1, T * N_POP) * (st + tk / np.sqrt(6))
    nn_ = rep(th[:, 11], N_POP) * a_num + r_.normal(0, 1, T * N_POP) * (st + tk / np.sqrt(6))
    sim_d.append(dd_); sim_a.append(aa_); sim_n.append(nn_)
    sim_g.append(g_eff); sim_b.append(bL); sim_low.append(low.astype(float))
sim_d = np.concatenate(sim_d); sim_a = np.concatenate(sim_a); sim_n = np.concatenate(sim_n)
sim_g = np.concatenate(sim_g); sim_b = np.concatenate(sim_b); sim_low = np.concatenate(sim_low)

bw = np.array([0.18, 0.20])
g_nl = np.full(len(f), np.nan); b_nl = np.full(len(f), np.nan)
p_nl = np.full(len(f), np.nan); p_left_nl = np.full(len(f), np.nan); cert_nl = np.full(len(f), np.nan)
for i in np.where(m0)[0]:
    w = np.exp(-0.5 * ((sim_a - att_obs[i]) / bw[0]) ** 2) * np.exp(-0.5 * ((sim_n - num_obs[i]) / bw[1]) ** 2)
    if w.sum() < 1e-12:
        continue
    w /= w.sum()
    g_nl[i] = float(np.sum(w * sim_g)); b_nl[i] = float(np.sum(w * sim_b))
    p_nl[i] = float(np.sum(w * sim_low))
    p_left_nl[i] = float(np.sum(w * (sim_d > 0).astype(float)))
    cert_nl[i] = float(max(p_left_nl[i], 1.0 - p_left_nl[i]))

atyp = lab == "ATYP"


def perm_group_diff(x, atyp_mask, n_perm=5000, alternative="atyp_higher", seed=20260103):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    s_, am = x[ok], atyp_mask[ok]
    obs = float(np.mean(s_[am]) - np.mean(s_[~am]))
    rr = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        pp_ = rr.permutation(s_)
        dif = np.mean(pp_[am]) - np.mean(pp_[~am])
        cnt += (dif >= obs) if alternative == "atyp_higher" else (dif <= obs)
    return obs, (cnt + 1) / (n_perm + 1)


obs_pnl, p_pnl = perm_group_diff(p_nl, atyp, alternative="atyp_higher")
print("language-free p_low: ATYP=%.3f TYP=%.3f diff=%+.3f perm_p=%.4f"
      % (np.nanmean(p_nl[atyp]), np.nanmean(p_nl[~atyp]), obs_pnl, p_pnl))
print("language-free g:     ATYP=%.3f TYP=%.3f" % (np.nanmean(g_nl[atyp]), np.nanmean(g_nl[~atyp])))
print("language-free certainty: ATYP=%.3f TYP=%.3f" % (np.nanmean(cert_nl[atyp]), np.nanmean(cert_nl[~atyp])))
out_nl = {"p_low_nl_ATYP": float(np.nanmean(p_nl[atyp])), "p_low_nl_TYP": float(np.nanmean(p_nl[~atyp])),
          "p_low_nl_diff": obs_pnl, "perm_p_pnl_ATYP_higher": p_pnl,
          "g_nl_ATYP": float(np.nanmean(g_nl[atyp])), "g_nl_TYP": float(np.nanmean(g_nl[~atyp])),
          "certainty_nl_ATYP": float(np.nanmean(cert_nl[atyp])),
          "certainty_nl_TYP": float(np.nanmean(cert_nl[~atyp])),
          "n": int(m0.sum())}

X = pd.DataFrame(index=f.index)
X["EHI"] = f.EHI
X["MP_left"] = (f.MP == "LH").astype(float)
X["AGE"] = f.AGE
X["SEX_F"] = (f.SEX == "F").astype(float)
X["EDUC"] = f.EDUC
for c in ["GM_ASYM", "WM_ASYM", "CCVOL", "ITV", "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
          "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP"]:
    X[c] = f[c]
X["g_nl"] = g_nl
X["p_nl"] = p_nl
X["certainty_nl"] = cert_nl

E_COLS = ["EHI", "MP_left", "AGE", "SEX_F", "EDUC", "GM_ASYM", "WM_ASYM", "CCVOL", "ITV",
          "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
          "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP",
          "g_nl", "p_nl", "certainty_nl"]

def fit_pool(seed):
    return [
        ("logit_l2_c1.0", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=seed))])),
        ("logit_l2_c0.1", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=seed))])),
        ("logit_l2_c0.01", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=2000, random_state=seed))])),
        ("gb_depth2", GradientBoostingClassifier(max_depth=2, n_estimators=100, learning_rate=0.05, random_state=seed)),
        ("gb_depth1", GradientBoostingClassifier(max_depth=1, n_estimators=100, learning_rate=0.05, random_state=seed)),
    ]

# run task-free nested cross-validation
def nested_cv(cols, n_outer=5, n_rep=5):
    Xd = X[cols].copy()
    miss_cols = [c for c in cols if Xd[c].isna().any()]
    for c in miss_cols:
        Xd[f"{c}_miss"] = Xd[c].isna().astype(float)
    Xa = Xd.to_numpy(float)
    oof_reps = np.full((n_rep, len(f)), np.nan)
    chosen = []
    for rep_i in range(n_rep):
        outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=1000 + rep_i)
        for tr, te in outer.split(Xa, y):
            med = np.nanmedian(Xa[tr], axis=0)
            Xf = np.where(np.isfinite(Xa), Xa, med)
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=2000 + rep_i)
            best_auc, best_name = -1, None
            for name, mdl in fit_pool(3000 + rep_i):
                aucs = []
                for itr, ite in inner.split(Xf[tr], y[tr]):
                    m_ = mdl.fit(Xf[tr][itr], y[tr][itr])
                    if len(np.unique(y[tr][ite])) > 1:
                        aucs.append(roc_auc_score(y[tr][ite], m_.predict_proba(Xf[tr][ite])[:, 1]))
                a = np.mean(aucs) if aucs else 0.5
                if a > best_auc:
                    best_auc, best_name = a, name
            mdl = dict(fit_pool(3000 + rep_i))[best_name]
            mdl.fit(Xf[tr], y[tr])
            oof_reps[rep_i, te] = mdl.predict_proba(Xf[te])[:, 1]
            chosen.append(best_name)
    return oof_reps, chosen

oof_reps_E, chosen_E = nested_cv(E_COLS)
oof_E = np.nanmean(oof_reps_E, axis=0)
mE = np.isfinite(oof_E)
auc_E = roc_auc_score(y[mE], oof_E[mE])
bs = np.empty(2000)
idx = np.where(mE)[0]
for b in range(2000):
    s = rng.choice(idx, len(idx), replace=True)
    if len(np.unique(y[s])) > 1:
        bs[b] = roc_auc_score(y[s], oof_E[s])
th = np.quantile(oof_E[mE][y[mE] == 0], 0.90)
sens_E = float(np.mean(oof_E[mE][y[mE] == 1] >= th))
z_ = np.log(np.clip(oof_E[mE], 1e-6, 1 - 1e-6) / (1 - np.clip(oof_E[mE], 1e-6, 1 - 1e-6)))
lr = LogisticRegression(C=1e6).fit(z_.reshape(-1, 1), y[mE])
per_rep = {"auc": [], "brier": [], "cal_slope": [], "sens90": []}
for rr in range(oof_reps_E.shape[0]):
    p_ = oof_reps_E[rr]
    mm = np.isfinite(p_)
    per_rep["auc"].append(roc_auc_score(y[mm], p_[mm]))
    per_rep["brier"].append(float(np.mean((p_[mm] - y[mm]) ** 2)))
    zz = np.log(np.clip(p_[mm], 1e-6, 1 - 1e-6) / (1 - np.clip(p_[mm], 1e-6, 1 - 1e-6)))
    lrr = LogisticRegression(C=1e6).fit(zz.reshape(-1, 1), y[mm])
    per_rep["cal_slope"].append(float(lrr.coef_[0][0]))
    thr_ = np.quantile(p_[mm][y[mm] == 0], 0.90)
    per_rep["sens90"].append(float(np.mean(p_[mm][y[mm] == 1] >= thr_)))

res_E = {"auc": float(auc_E), "auc_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
         "sens_at_90spec": sens_E, "threshold_at_90spec": float(th),
         "brier": float(np.mean((oof_E[mE] - y[mE]) ** 2)),
         "calibration_slope": float(lr.coef_[0][0]), "calibration_intercept": float(lr.intercept_[0]),
         "per_repeat": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in per_rep.items()},
         "n": int(mE.sum()), "model_choices": pd.Series(chosen_E).value_counts().to_dict(),
         "miss_indicator_cols": [c for c in E_COLS if X[c].isna().any()],
         "n_pos": int(y[mE].sum()),
         "oof_basis": "repeat-averaged out-of-fold probabilities (mean over 5 repeated 5-fold CVs)",
         "feature_leakage_audit": "no language-task variable, no label-derived variable; attractor indices recomputed from non-language observables only"}

# compute conformal sets for task-free screen
def conformal_sets(p, yv, level):
    alpha = 1 - level
    p = np.asarray(p, float)
    sets = np.zeros(len(p), dtype=int)
    for i in range(len(p)):
        cal = np.arange(len(p)) != i
        sc_atyp = 1 - p[cal][yv[cal] == 1]
        sc_typ = p[cal][yv[cal] == 0]
        n1, n0 = len(sc_atyp), len(sc_typ)
        q1 = np.quantile(sc_atyp, min(1.0, np.ceil((n1 + 1) * (1 - alpha)) / n1), method="higher")
        q0 = np.quantile(sc_typ, min(1.0, np.ceil((n0 + 1) * (1 - alpha)) / n0), method="higher")
        inc_atyp = (1 - p[i]) <= q1
        inc_typ = p[i] <= q0
        if inc_atyp and inc_typ:
            sets[i] = 3
        elif inc_atyp:
            sets[i] = 1
        elif inc_typ:
            sets[i] = 2
        else:
            sets[i] = 0
    cov = float(np.mean([(sets[i] == 3) or (sets[i] == (1 if yv[i] == 1 else 2)) for i in range(len(p))]))
    return {"coverage": cov,
            "pct_singleton": float(np.mean(sets == 1) + np.mean(sets == 2)),
            "pct_empty": float(np.mean(sets == 0)),
            "pct_both": float(np.mean(sets == 3)),
            "singleton_when_atyp": float(np.mean(sets[yv == 1] == 1)) if (yv == 1).any() else None,
            "singleton_atyp_correct": float(np.mean((sets == 1)[yv == 1]))}

conf_E = {}
for level in [0.90, 0.95]:
    conf_E[f"E_taskfree_{int(level*100)}"] = conformal_sets(oof_E, y, level)
    print("conformal E_taskfree %d: coverage=%.3f" % (int(level*100), conf_E[f"E_taskfree_{int(level*100)}"]["coverage"]))

triage_E = []
for t in [0.10, 0.20, 0.30, 0.50]:
    ref = oof_E >= t
    triage_E.append({"t": t, "refer_rate": float(ref.mean()),
                     "sensitivity": float(np.mean(ref[y == 1])),
                     "misses": int(np.sum(~ref[y == 1])), "n_refer": int(ref.sum())})

def net_benefit(probs, thr, yv):
    tp = np.sum((probs >= thr) & (yv == 1)); fp = np.sum((probs >= thr) & (yv == 0))
    n = len(yv)
    return tp / n - fp / n * (thr / (1 - thr))

dca_E = {str(round(t, 2)): float(net_benefit(oof_E, t, y)) for t in np.arange(0.05, 0.5, 0.05)}

oof_all = dict(np.load(ROOT / "outputs" / "05_oof.npz", allow_pickle=True))
oof_all["E_taskfree"] = oof_E
KEY_PAIRS = [("A_hand", "B_demo_struct"), ("B_demo_struct", "C_nl_tasks"), ("B_demo_struct", "E_taskfree"),
             ("C_nl_tasks", "E_taskfree"), ("A_hand", "C_nl_tasks"), ("A_hand", "E_taskfree")]
REF_PAIRS = [("A_hand", "D_attractor"), ("C_nl_tasks", "D_attractor"), ("E_taskfree", "D_attractor"),
             ("A_hand", "D0_lang_raw"), ("E_taskfree", "D0_lang_raw")]
pairs = {}
for a_name, b_name in KEY_PAIRS + REF_PAIRS:
    pa, pb = oof_all[a_name], oof_all[b_name]
    mm = np.isfinite(pa) & np.isfinite(pb)
    da = roc_auc_score(y[mm], pa[mm]); db = roc_auc_score(y[mm], pb[mm])
    idx2 = np.where(mm)[0]
    diffs = np.empty(2000)
    for b in range(2000):
        s = rng.choice(idx2, len(idx2), replace=True)
        if len(np.unique(y[s])) > 1:
            diffs[b] = roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s])
    p_boot = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    pairs[f"{a_name}_vs_{b_name}"] = {"auc_a": float(da), "auc_b": float(db),
                                      "diff": float(db - da),
                                      "boot_p_two_sided": min(p_boot, 1.0),
                                      "role": "key_incremental" if (a_name, b_name) in KEY_PAIRS else "reference"}
    print("%-34s %.3f vs %.3f diff=%+.3f p=%.4f" %
          (f"{a_name}_vs_{b_name}", da, db, db - da, pairs[f"{a_name}_vs_{b_name}"]["boot_p_two_sided"]))

cl = json.load(open(ROOT / "outputs" / "05_clinical.json"))
cl["results"]["E_taskfree"] = res_E
cl["language_free_indices"] = out_nl
cl["conformal"].update(conf_E)
cl["triage"]["E_taskfree"] = triage_E
cl["dca"]["E_taskfree"] = dca_E
cl["auc_paired_bootstrap_tests"] = pairs
cl["leakage_disclosure"]["E_taskfree"] = ("attractor indices recomputed by marginalizing over language direction "
                                          "(weights use attention/numerical commitments only); set E is the honest task-free screen")
with open(ROOT / "outputs" / "05_clinical.json", "w") as fh:
    # merge task-free results into clinical json
    json.dump(cl, fh, indent=1)
np.savez(ROOT / "outputs" / "05_oof.npz", **oof_all, reps_E_taskfree=oof_reps_E)

print("E_taskfree AUC=%.4f CI[%.3f,%.3f] sens@90spec=%.3f Brier=%.3f cal_slope=%.2f (per-rep AUC %.3f±%.3f)" %
      (res_E["auc"], res_E["auc_ci"][0], res_E["auc_ci"][1], res_E["sens_at_90spec"], res_E["brier"],
       res_E["calibration_slope"], res_E["per_repeat"]["auc"]["mean"], res_E["per_repeat"]["auc"]["sd"]))
