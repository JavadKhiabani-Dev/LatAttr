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

rng = np.random.default_rng(20261130)
ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
ind = np.load(ROOT / "outputs" / "03_individual_indices.npz")

y = (f["LABEL_MMHC2"] == "ATYP").astype(int).to_numpy()

FEATURE_SETS = {
    "A_hand": ["EHI", "MP_left"],
    "B_demo_struct": ["EHI", "MP_left", "AGE", "SEX_F", "EDUC", "GM_ASYM", "WM_ASYM", "CCVOL", "ITV"],
    "C_nl_tasks": ["EHI", "MP_left", "AGE", "SEX_F", "EDUC", "GM_ASYM", "WM_ASYM", "CCVOL", "ITV",
                   "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
                   "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP"],
    "D_attractor": ["EHI", "MP_left", "AGE", "SEX_F", "EDUC", "GM_ASYM", "WM_ASYM", "CCVOL", "ITV",
                    "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
                    "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP",
                    "g_hat", "b_hat", "certainty", "p_low"],
    "D0_lang_raw": ["lang_raw"],
}
X = pd.DataFrame(index=f.index)
X["EHI"] = f.EHI
X["MP_left"] = (f.MP == "LH").astype(float)
X["AGE"] = f.AGE
X["SEX_F"] = (f.SEX == "F").astype(float)
X["EDUC"] = f.EDUC
for c in ["GM_ASYM", "WM_ASYM", "CCVOL", "ITV", "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
          "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP"]:
    X[c] = f[c]
X["g_hat"] = ind["g_hat"].astype(float)
X["b_hat"] = ind["b_hat"].astype(float)
X["certainty"] = ind["certainty"].astype(float)
X["p_low"] = ind["p_low"].astype(float)
X["lang_raw"] = -f.DER_lang_direction.to_numpy(float)

LEAKAGE_FORBIDDEN = set(["LABEL"] + [c for c in f.columns if c.startswith("LANG_") or c.startswith("DER_")
                        or c.startswith("sent") or c in ["LABEL_MMHC2", "LABEL_MMHC3", "LABEL_GMM",
                        "LABEL_DISSOC", "LABEL_LATBIN25", "LABEL_SVM_L", "LABEL_SVM_R", "IHHIC_LANG", "DC_ASYM_LANG"]])
CLEAN_SETS = ["A_hand", "B_demo_struct", "C_nl_tasks"]
used_clean = set(sum([FEATURE_SETS[s] for s in CLEAN_SETS], []))
assert not (used_clean & LEAKAGE_FORBIDDEN), f"LEAKAGE: {used_clean & LEAKAGE_FORBIDDEN}"


def fit_pool(inner_seed):
    return [
        ("logit_l2_c1.0", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=inner_seed))])),
        ("logit_l2_c0.1", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=inner_seed))])),
        ("logit_l2_c0.01", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=2000, random_state=inner_seed))])),
        ("gb_depth2", GradientBoostingClassifier(max_depth=2, n_estimators=100, learning_rate=0.05, random_state=inner_seed)),
        ("gb_depth1", GradientBoostingClassifier(max_depth=1, n_estimators=100, learning_rate=0.05, random_state=inner_seed)),
    ]


# run repeated nested cross-validation
def nested_cv(cols, n_outer=5, n_rep=5):
    Xd = X[cols].copy()
    miss_cols = [c for c in cols if Xd[c].isna().any()]
    for c in miss_cols:
        Xd[f"{c}_miss"] = Xd[c].isna().astype(float)
    Xa = Xd.to_numpy(float)
    oof_reps = np.full((n_rep, len(f)), np.nan)
    chosen = []
    for rep in range(n_rep):
        outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=1000 + rep)
        for tr, te in outer.split(Xa, y):
            med = np.nanmedian(Xa[tr], axis=0)
            Xf = np.where(np.isfinite(Xa), Xa, med)
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=2000 + rep)
            best_auc, best_name = -1, None
            for name, mdl in fit_pool(3000 + rep):
                aucs = []
                for itr, ite in inner.split(Xf[tr], y[tr]):
                    m_ = mdl.fit(Xf[tr][itr], y[tr][itr])
                    if len(np.unique(y[tr][ite])) > 1:
                        aucs.append(roc_auc_score(y[tr][ite], m_.predict_proba(Xf[tr][ite])[:, 1]))
                a = np.mean(aucs) if aucs else 0.5
                if a > best_auc:
                    best_auc, best_name = a, name
            mdl = dict(fit_pool(3000 + rep))[best_name]
            mdl.fit(Xf[tr], y[tr])
            oof_reps[rep, te] = mdl.predict_proba(Xf[te])[:, 1]
            chosen.append(best_name)
    return oof_reps, chosen, miss_cols


# evaluate out-of-fold predictions
def evaluate(oof_reps, chosen, missc):
    n_rep = oof_reps.shape[0]
    per_rep = {"auc": [], "brier": [], "cal_slope": [], "sens90": []}
    for r in range(n_rep):
        p = oof_reps[r]
        m = np.isfinite(p)
        per_rep["auc"].append(roc_auc_score(y[m], p[m]))
        per_rep["brier"].append(float(np.mean((p[m] - y[m]) ** 2)))
        z_ = np.log(np.clip(p[m], 1e-6, 1 - 1e-6) / (1 - np.clip(p[m], 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1e6).fit(z_.reshape(-1, 1), y[m])
        per_rep["cal_slope"].append(float(lr.coef_[0][0]))
        th = np.quantile(p[m][y[m] == 0], 0.90)
        per_rep["sens90"].append(float(np.mean(p[m][y[m] == 1] >= th)))
    oof_mean = np.nanmean(oof_reps, axis=0)
    m = np.isfinite(oof_mean)
    auc = roc_auc_score(y[m], oof_mean[m])
    bs = np.empty(2000)
    idx = np.where(m)[0]
    for b in range(2000):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) > 1:
            bs[b] = roc_auc_score(y[s], oof_mean[s])
    th = np.quantile(oof_mean[m][y[m] == 0], 0.90)
    z_ = np.log(np.clip(oof_mean[m], 1e-6, 1 - 1e-6) / (1 - np.clip(oof_mean[m], 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6).fit(z_.reshape(-1, 1), y[m])
    return {
        "auc": float(auc), "auc_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "sens_at_90spec": float(np.mean(oof_mean[m][y[m] == 1] >= th)),
        "threshold_at_90spec": float(th),
        "calibration_slope": float(lr.coef_[0][0]), "calibration_intercept": float(lr.intercept_[0]),
        "brier": float(np.mean((oof_mean[m] - y[m]) ** 2)),
        "per_repeat": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in per_rep.items()},
        "n": int(m.sum()), "model_choices": pd.Series(chosen).value_counts().to_dict(),
        "miss_indicator_cols": missc, "n_pos": int(y[m].sum()),
        "oof_basis": "repeat-averaged out-of-fold probabilities (mean over 5 repeated 5-fold CVs)"}


results = {}
oof_store = {}
reps_store = {}
for name, cols in FEATURE_SETS.items():
    oof_reps, chosen, missc = nested_cv(cols)
    reps_store[name] = oof_reps
    oof_store[name] = np.nanmean(oof_reps, axis=0)
    results[name] = evaluate(oof_reps, chosen, missc)
    print(f"{name:14s} AUC={results[name]['auc']:.4f} "
          f"[{results[name]['auc_ci'][0]:.3f},{results[name]['auc_ci'][1]:.3f}] "
          f"per-rep AUC {results[name]['per_repeat']['auc']['mean']:.3f}±{results[name]['per_repeat']['auc']['sd']:.3f}",
          flush=True)


# compute conformal prediction sets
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
    return {
        "coverage": cov,
        "pct_singleton": float(np.mean(sets == 1) + np.mean(sets == 2)),
        "pct_empty": float(np.mean(sets == 0)),
        "pct_both": float(np.mean(sets == 3)),
        "singleton_when_atyp": float(np.mean(sets[yv == 1] == 1)) if (yv == 1).any() else None,
        "singleton_atyp_correct": float(np.mean((sets == 1)[yv == 1])),
    }


conf = {}
for name in ["D_attractor", "D0_lang_raw"]:
    for level in [0.90, 0.95]:
        conf[f"{name}_{int(level*100)}"] = conformal_sets(oof_store[name], y, level)
        print(f"conformal {name} {int(level*100)}: coverage={conf[f'{name}_{int(level*100)}']['coverage']:.3f}", flush=True)


# decision curve net benefit
def net_benefit(probs, thr, yv):
    tp = np.sum((probs >= thr) & (yv == 1)); fp = np.sum((probs >= thr) & (yv == 0))
    n = len(yv)
    return tp / n - fp / n * (thr / (1 - thr))


dca = {}
for name in ["A_hand", "C_nl_tasks", "D_attractor"]:
    p_ = oof_store[name]
    dca[name] = {str(round(t, 2)): float(net_benefit(p_, t, y)) for t in np.arange(0.05, 0.5, 0.05)}
prev = y.mean()
dca["treat_all"] = {str(round(t, 2)): float(prev - (1 - prev) * t / (1 - t)) for t in np.arange(0.05, 0.5, 0.05)}
dca["treat_none"] = {str(round(t, 2)): 0.0 for t in np.arange(0.05, 0.5, 0.05)}

triage = {}
for name in ["A_hand", "B_demo_struct", "C_nl_tasks", "D_attractor"]:
    p_ = oof_store[name]
    rows = []
    for t in [0.10, 0.20, 0.30, 0.50]:
        ref = p_ >= t
        rows.append({"t": t, "refer_rate": float(ref.mean()),
                     "sensitivity": float(np.mean(ref[y == 1])),
                     "misses": int(np.sum(~ref[y == 1])),
                     "n_refer": int(ref.sum())})
    triage[name] = rows

out = {"prevalence": float(y.mean()), "n": int(len(f)), "n_pos": int(y.sum()),
       "feature_sets": {k: v for k, v in FEATURE_SETS.items()},
       "leakage_audit": ("sets A/B/C asserted free of language-task, label-derived, and DER_* columns; "
                         "D_attractor and D0_lang_raw are language-informed REFERENCE sets "
                         "(disclosed; excluded from task-free claims)"),
       "results": results, "conformal": conf, "dca": dca, "triage": triage,
       "leakage_disclosure": {
           "D_attractor": "indices g_hat/b_hat/certainty/p_low were computed using language-task observables; set D quantifies language-informed diagnostic value (compression/sanity reference), NOT task-free screening",
           "D0_lang_raw": "raw language direction alone: the MMHC label is nearly deterministically defined by the 6 language tasks, so D0's AUC quantifies that circularity (~1.0 expected), not clinical screening value",
           "E_taskfree": "(filled by 05b) attractor indices recomputed by marginalizing over language direction",
           "population_fitting_note": "the M4 population model was fitted once on the full sample (label-free); per-fold refitting was not performed - optimistic bias possible but limited because fitting uses no labels and only population-level statistics",
       }}
with open(ROOT / "outputs" / "05_clinical.json", "w") as fh:
    json.dump(out, fh, indent=1)
np.savez(ROOT / "outputs" / "05_oof.npz", y=y,
         **{f"reps_{k}": v for k, v in reps_store.items()},
         **{k: v for k, v in oof_store.items()})

print("prevalence:", out["prevalence"], "n_pos:", out["n_pos"])
for name, r in results.items():
    print(f"{name:14s} AUC={r['auc']:.4f} CI[{r['auc_ci'][0]:.3f},{r['auc_ci'][1]:.3f}] "
          f"sens@90spec={r['sens_at_90spec']:.3f} Brier={r['brier']:.3f} cal_slope={r['calibration_slope']:.2f} "
          f"(per-rep AUC {r['per_repeat']['auc']['mean']:.3f}±{r['per_repeat']['auc']['sd']:.3f})")
for k, v in conf.items():
    print("conformal", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
