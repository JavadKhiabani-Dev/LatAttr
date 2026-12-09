#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
ind_df = pd.read_csv(ROOT / "outputs" / "04_individual.csv")
clin0 = json.load(open(ROOT / "outputs" / "05_clinical.json"))
oof0 = np.load(ROOT / "outputs" / "05_oof.npz")

y = (f["LABEL_MMHC2"] == "ATYP").astype(int).to_numpy()
is_lh = (f["MP"] == "LH").to_numpy()
d_obs = f["DER_lang_direction"].to_numpy(float)
att_obs = f["DER_att_commit"].to_numpy(float)
num_obs = f["DER_num_commit"].to_numpy(float)
cNL_obs = (att_obs + num_obs) / 2.0
m_cNL = np.isfinite(d_obs) & np.isfinite(cNL_obs)

def stratified_kfold_splits(y_vec, n_splits, seed):
    rr = np.random.default_rng(seed)
    idx0 = np.where(y_vec == 0)[0].copy()
    idx1 = np.where(y_vec == 1)[0].copy()
    rr.shuffle(idx0); rr.shuffle(idx1)
    folds0 = np.array_split(idx0, n_splits)
    folds1 = np.array_split(idx1, n_splits)
    splits = []
    for k in range(n_splits):
        te = np.sort(np.concatenate([folds0[k], folds1[k]]))
        mask = np.ones(len(y_vec), dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        splits.append((tr, te))
    return splits

def roc_curve_np(y_true, y_score, sample_weight=None):
    y_true = np.asarray(y_true, float)
    y_score = np.asarray(y_score, float)
    w = np.ones_like(y_true) if sample_weight is None else np.asarray(sample_weight, float)
    order = np.argsort(-y_score, kind="mergesort")
    y_t = y_true[order]; s_t = y_score[order]; w_t = w[order]
    distinct = np.where(np.diff(s_t))[0]
    thr_idx = np.r_[distinct, y_t.size - 1]
    tps = np.cumsum(y_t * w_t)[thr_idx]
    fps = np.cumsum((1.0 - y_t) * w_t)[thr_idx]
    tps = np.r_[0.0, tps]; fps = np.r_[0.0, fps]
    tpr = tps / max(tps[-1], 1e-12)
    fpr = fps / max(fps[-1], 1e-12)
    return fpr, tpr

def roc_auc_np(y_true, y_score, sample_weight=None):
    fpr, tpr = roc_curve_np(y_true, y_score, sample_weight)
    return float(np.trapezoid(tpr, fpr))

# l2-regularized logistic regression
class L2Logistic:
    def __init__(self, C=1.0):
        self.C = C
    def fit(self, X, y_tr, sample_weight=None):
        self.mu_ = X.mean(axis=0)
        self.sd_ = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
        Xs = (X - self.mu_) / self.sd_
        n, p = Xs.shape
        w_s = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        lam = 1.0 / self.C
        def loss_grad(params):
            w = params[:p]; b = params[p]
            z = Xs @ w + b
            loss = np.sum(w_s * (np.logaddexp(0.0, z) - y_tr * z)) + 0.5 * lam * np.dot(w, w)
            prob = expit(z)
            diff = w_s * (prob - y_tr)
            gw = Xs.T @ diff + lam * w
            gb = np.sum(diff)
            return loss, np.append(gw, gb)
        res = minimize(loss_grad, np.zeros(p + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.w_ = res.x[:p]; self.b_ = res.x[p]
        return self
    def predict_proba(self, X):
        Xs = (X - self.mu_) / self.sd_
        return expit(Xs @ self.w_ + self.b_)

# lightweight gradient boosted trees
class SimpleGBDT:
    def __init__(self, max_depth=1, n_estimators=60, lr=0.05):
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.lr = lr
    @staticmethod
    def _best_split(X, r):
        n, p = X.shape
        best_gain = -1.0; best_j = 0; best_t = 0.0; best_lv = 0.0; best_rv = 0.0
        tot = r.sum(); tot2 = tot * tot / max(n, 1)
        for j in range(p):
            col = X[:, j]
            qs = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
            for t in qs:
                m = col <= t
                nl = m.sum(); nr = n - nl
                if nl < 3 or nr < 3:
                    continue
                sl = r[m].sum(); sr = tot - sl
                gain = (sl * sl / nl + sr * sr / nr) - tot2
                if gain > best_gain:
                    best_gain = gain; best_j = j; best_t = float(t)
                    best_lv = float(sl / nl); best_rv = float(sr / nr)
        return best_j, best_t, best_lv, best_rv
    def _fit_tree(self, X, r, depth):
        j, t, lv, rv = self._best_split(X, r)
        if depth <= 1:
            return ("leaf_split", j, t, lv, rv)
        m = X[:, j] <= t
        left = self._fit_tree(X[m], r[m], depth - 1) if m.sum() >= 8 else ("val", lv)
        right = self._fit_tree(X[~m], r[~m], depth - 1) if (~m).sum() >= 8 else ("val", rv)
        return ("node", j, t, left, right)
    def _pred_tree(self, node, X):
        kind = node[0]
        if kind == "val":
            return np.full(len(X), node[1])
        if kind == "leaf_split":
            _, j, t, lv, rv = node
            return np.where(X[:, j] <= t, lv, rv)
        _, j, t, left, right = node
        m = X[:, j] <= t
        out = np.empty(len(X))
        if m.any(): out[m] = self._pred_tree(left, X[m])
        if (~m).any(): out[~m] = self._pred_tree(right, X[~m])
        return out
    def fit(self, X, y_tr):
        p0 = np.clip(y_tr.mean(), 1e-4, 1 - 1e-4)
        self.f0_ = float(np.log(p0 / (1.0 - p0)))
        F = np.full(len(y_tr), self.f0_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            prob = expit(F)
            resid = y_tr - prob
            tr_node = self._fit_tree(X, resid, self.max_depth)
            pred = self._pred_tree(tr_node, X)
            F = F + self.lr * pred * 4.0
            self.trees_.append(tr_node)
        return self
    def predict_proba(self, X):
        F = np.full(len(X), self.f0_)
        for tr_node in self.trees_:
            F = F + self.lr * self._pred_tree(tr_node, X) * 4.0
        return expit(F)

def cal_slope_np(probs, y_vec, sample_weight=None):
    z = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / (1.0 - np.clip(probs, 1e-6, 1 - 1e-6)))
    w_s = np.ones(len(y_vec)) if sample_weight is None else np.asarray(sample_weight, float)
    def lg(params):
        a, b = params[0], params[1]
        eta = a * z + b
        loss = np.sum(w_s * (np.logaddexp(0.0, eta) - y_vec * eta)) + 1e-6 * a * a
        p = expit(eta)
        d = w_s * (p - y_vec)
        return loss, np.array([np.dot(d, z) + 2e-6 * a, np.sum(d)])
    res = minimize(lg, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return float(res.x[0])

JS, JC = 1.0, 0.55
PHI = np.tanh

def fp_asym_fast(g, b, max_iter=120, tol=1e-6):
    kL = np.zeros_like(g); kR = np.zeros_like(g)
    for _ in range(max_iter):
        nL = -kL + PHI(g * (JS * kL - JC * kR) + b / 2.0)
        nR = -kR + PHI(g * (JS * kR - JC * kL) - b / 2.0)
        kL_new = kL + 0.4 * nL; kR_new = kR + 0.4 * nR
        if np.max(np.abs(kL_new - kL)) < tol and np.max(np.abs(kR_new - kR)) < tol:
            kL, kR = kL_new, kR_new
            break
        kL, kR = kL_new, kR_new
    return kL - kR

# fit fold-specific m4 pool on training split
def fit_fold_m4_pool(tr_idx, seed):
    sub = tr_idx[np.isfinite(d_obs[tr_idx]) & np.isfinite(att_obs[tr_idx]) & np.isfinite(num_obs[tr_idx])]
    d_tr, a_tr, n_tr = d_obs[sub], att_obs[sub], num_obs[sub]
    r_tr = np.random.default_rng(seed)
    cNL_tr = (a_tr + n_tr) / 2.0
    t_obs = np.array([
        d_tr.mean(), d_tr.std(ddof=1), float(np.mean(d_tr < 0)),
        a_tr.mean(), a_tr.std(ddof=1), n_tr.mean(), n_tr.std(ddof=1),
        float(np.corrcoef(a_tr, n_tr)[0, 1]), float(np.corrcoef(d_tr, cNL_tr)[0, 1]),
    ])
    t_sd = np.array([0.02, 0.02, 0.025, 0.05, 0.05, 0.025, 0.025, 0.06, 0.06])
    lo_b = np.array([-1.2, 0.05, 0.08, 0.25, 0.8, 0.15, 0.5, 0.10, 0.02, 0.15, 0.6, 0.2, 0.2, 0.3, 0.10, 0.15, 0.20])
    hi_b = np.array([-0.1, 0.35, 0.40, 0.80, 2.2, 0.65, 1.4, 0.30, 0.22, 0.40, 1.8, 0.65, 0.9, 1.0, 0.50, 0.55, 0.92])
    cand = r_tr.uniform(lo_b, hi_b, size=(400, 17))
    n_sim = len(sub)
    dists = np.empty(400)
    for k in range(400):
        th = cand[k]
        gg = np.exp(r_tr.normal(th[0], th[1], n_sim))
        low = r_tr.random(n_sim) < th[2]
        g_eff = gg * np.where(low, th[3], 1.0)
        bL = np.where(low, r_tr.normal(0.0, th[6], n_sim), r_tr.normal(th[4], th[5], n_sim))
        u_ = r_tr.standard_normal(n_sim); v_ = r_tr.standard_normal(n_sim)
        bA = th[12] + th[14] * u_
        bN = th[13] + th[15] * (th[16] * u_ + np.sqrt(max(1 - th[16]**2, 0.0)) * v_)
        aL = fp_asym_fast(g_eff, bL); aA = fp_asym_fast(g_eff, bA); aN = fp_asym_fast(g_eff, bN)
        dd = th[9] * aL + r_tr.normal(0, th[7] / np.sqrt(6), n_sim)
        aa = th[10] * aA + r_tr.normal(0, th[8] + th[7] / np.sqrt(6), n_sim)
        nn = th[11] * aN + r_tr.normal(0, th[8] + th[7] / np.sqrt(6), n_sim)
        s_k = np.array([
            dd.mean(), dd.std(ddof=1), float(np.mean(dd < 0)),
            aa.mean(), aa.std(ddof=1), nn.mean(), nn.std(ddof=1),
            float(np.corrcoef(aa, nn)[0, 1]), float(np.corrcoef(dd, (aa + nn) / 2.0)[0, 1]),
        ])
        dists[k] = np.sqrt(np.mean(((s_k - t_obs) / t_sd) ** 2))
    top_th = cand[np.argsort(dists)[:35]]
    M = 150; rep = np.repeat; T = len(top_th)
    gg = np.exp(r_tr.normal(rep(top_th[:, 0], M), rep(top_th[:, 1], M)))
    low = r_tr.random(T * M) < rep(top_th[:, 2], M)
    g_eff = gg * np.where(low, rep(top_th[:, 3], M), 1.0)
    bL = np.where(low, r_tr.normal(0, 1, T * M) * rep(top_th[:, 6], M),
                  r_tr.normal(rep(top_th[:, 4], M), rep(top_th[:, 5], M)))
    u_ = r_tr.standard_normal(T * M); v_ = r_tr.standard_normal(T * M)
    rho = rep(top_th[:, 16], M)
    bA = rep(top_th[:, 12], M) + rep(top_th[:, 14], M) * u_
    bN = rep(top_th[:, 13], M) + rep(top_th[:, 15], M) * (rho * u_ + np.sqrt(np.clip(1 - rho**2, 0, 1)) * v_)
    aL = fp_asym_fast(g_eff, bL); aA = fp_asym_fast(g_eff, bA); aN = fp_asym_fast(g_eff, bN)
    st = rep(top_th[:, 8], M); tk = rep(top_th[:, 7], M)
    dd = rep(top_th[:, 9], M) * aL + r_tr.normal(0, 1, T * M) * (tk / np.sqrt(6))
    aa = rep(top_th[:, 10], M) * aA + r_tr.normal(0, 1, T * M) * (st + tk / np.sqrt(6))
    nn = rep(top_th[:, 11], M) * aN + r_tr.normal(0, 1, T * M) * (st + tk / np.sqrt(6))
    return dd, aa, nn, g_eff, bL, low.astype(float)

def infer_nl_indices(pool_tuple, idxs):
    sim_d, sim_a, sim_n, sim_g, sim_b, sim_low = pool_tuple
    bw_a, bw_n = 0.18, 0.20
    out = np.full((len(idxs), 4), np.nan)
    for j, i in enumerate(idxs):
        if not (np.isfinite(att_obs[i]) and np.isfinite(num_obs[i])):
            continue
        w = np.exp(-0.5 * ((sim_a - att_obs[i]) / bw_a) ** 2 - 0.5 * ((sim_n - num_obs[i]) / bw_n) ** 2)
        ws = w.sum()
        if ws < 1e-12:
            continue
        w /= ws
        p_left = float(np.sum(w * (sim_d > 0).astype(float)))
        out[j, 0] = float(np.sum(w * sim_g))
        out[j, 1] = float(np.sum(w * sim_b))
        out[j, 2] = float(np.sum(w * sim_low))
        out[j, 3] = float(max(p_left, 1.0 - p_left))
    return out

def make_candidates():
    return [
        ("logit_l2_c1.0", lambda: L2Logistic(C=1.0)),
        ("logit_l2_c0.1", lambda: L2Logistic(C=0.1)),
        ("logit_l2_c0.01", lambda: L2Logistic(C=0.01)),
        ("gb_depth2", lambda: SimpleGBDT(max_depth=2, n_estimators=50, lr=0.05)),
        ("gb_depth1", lambda: SimpleGBDT(max_depth=1, n_estimators=50, lr=0.05)),
    ]

Xbase = pd.DataFrame(index=f.index)
Xbase["EHI"] = f.EHI
Xbase["MP_left"] = (f.MP == "LH").astype(float)
Xbase["AGE"] = f.AGE
Xbase["SEX_F"] = (f.SEX == "F").astype(float)
Xbase["EDUC"] = f.EDUC
for c in ["GM_ASYM", "WM_ASYM", "CCVOL", "ITV", "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
          "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP"]:
    Xbase[c] = f[c]

B_COLS = ["EHI", "MP_left", "AGE", "SEX_F", "EDUC", "GM_ASYM", "WM_ASYM", "CCVOL", "ITV"]
C_COLS = B_COLS + ["ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
                   "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP"]

# run leak-free nested cross-validation
def run_leakfree_nested_cv(n_outer=5, n_rep=5):
    oof_E = np.full((n_rep, len(f)), np.nan)
    oof_Eonly = np.full((n_rep, len(f)), np.nan)
    for rep_i in range(n_rep):
        for fold_j, (tr, te) in enumerate(stratified_kfold_splits(y, n_outer, 1000 + rep_i)):
            pool_tr = fit_fold_m4_pool(tr, seed=50000 + rep_i * 100 + fold_j)
            nl_tr = infer_nl_indices(pool_tr, tr)
            nl_te = infer_nl_indices(pool_tr, te)
            for base_cols, oof_arr in [(C_COLS, oof_E), (B_COLS, oof_Eonly)]:
                X_tr_raw = np.column_stack([Xbase.iloc[tr][base_cols].to_numpy(float), nl_tr])
                X_te_raw = np.column_stack([Xbase.iloc[te][base_cols].to_numpy(float), nl_te])
                miss_idx = [c for c in range(X_tr_raw.shape[1]) if np.isnan(X_tr_raw[:, c]).any() or np.isnan(X_te_raw[:, c]).any()]
                if miss_idx:
                    X_tr_raw = np.column_stack([X_tr_raw, np.isnan(X_tr_raw[:, miss_idx]).astype(float)])
                    X_te_raw = np.column_stack([X_te_raw, np.isnan(X_te_raw[:, miss_idx]).astype(float)])
                med = np.nanmedian(X_tr_raw, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med)
                X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med)

                inner_splits = stratified_kfold_splits(y[tr], 4, 2000 + rep_i)
                best_auc, best_ctor = -1.0, None
                for name, ctor in make_candidates():
                    aucs = []
                    for itr, ite in inner_splits:
                        if len(np.unique(y[tr][ite])) > 1:
                            m_ = ctor().fit(X_tr[itr], y[tr][itr])
                            aucs.append(roc_auc_np(y[tr][ite], m_.predict_proba(X_tr[ite])))
                    a = float(np.mean(aucs)) if aucs else 0.5
                    if a > best_auc:
                        best_auc, best_ctor = a, ctor
                mdl = best_ctor().fit(X_tr, y[tr])
                oof_arr[rep_i, te] = mdl.predict_proba(X_te)
    return oof_E, oof_Eonly

print("Running zero-leakage fold-nested 5x5 CV for Set E_leakfree and Set E_only...")
oof_reps_E_lf, oof_reps_E_only = run_leakfree_nested_cv(5, 5)
oof_E_lf = np.nanmean(oof_reps_E_lf, axis=0)
oof_E_only = np.nanmean(oof_reps_E_only, axis=0)

def eval_oof(oof_reps, oof_mean, seed=777):
    rr = np.random.default_rng(seed)
    auc = roc_auc_np(y, oof_mean)
    bs = []
    for _ in range(2000):
        s = rr.integers(0, len(y), len(y))
        if len(np.unique(y[s])) > 1:
            bs.append(roc_auc_np(y[s], oof_mean[s]))
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    th90 = np.quantile(oof_mean[y == 0], 0.90)
    sens90 = float(np.mean(oof_mean[y == 1] >= th90))
    brier = float(np.mean((oof_mean - y) ** 2))
    cal_slope = cal_slope_np(oof_mean, y)
    rep_aucs = [roc_auc_np(y, oof_reps[k]) for k in range(oof_reps.shape[0])]
    triage = []
    for t in [0.10, 0.20, 0.30, 0.50]:
        ref = oof_mean >= t
        n_ref = int(ref.sum())
        tp = int((ref & (y == 1)).sum())
        tn = int(((~ref) & (y == 0)).sum())
        triage.append({
            "t": t, "n_refer": n_ref, "refer_rate": float(ref.mean()),
            "sensitivity": float(tp / y.sum()), "misses": int(y.sum() - tp),
            "ppv": float(tp / n_ref) if n_ref > 0 else None,
            "npv": float(tn / (~ref).sum()) if (~ref).sum() > 0 else None,
        })
    return {
        "auc": auc, "ci95": ci,
        "rep_auc_mean": float(np.mean(rep_aucs)), "rep_auc_sd": float(np.std(rep_aucs, ddof=1)),
        "sens_at_90spec": sens90, "brier": brier, "cal_slope": cal_slope, "triage": triage
    }

res_E_lf = eval_oof(oof_reps_E_lf, oof_E_lf, seed=701)
res_E_only = eval_oof(oof_reps_E_only, oof_E_only, seed=702)

oof_A = np.nanmean(oof0["A_hand"], axis=0) if oof0["A_hand"].ndim == 2 else oof0["A_hand"]
oof_B = np.nanmean(oof0["B_demo_struct"], axis=0) if oof0["B_demo_struct"].ndim == 2 else oof0["B_demo_struct"]
oof_C = np.nanmean(oof0["C_nl_tasks"], axis=0) if oof0["C_nl_tasks"].ndim == 2 else oof0["C_nl_tasks"]

def paired_boot(p1, p2, seed=801, n_boot=2000):
    rr = np.random.default_rng(seed)
    a1, a2 = roc_auc_np(y, p1), roc_auc_np(y, p2)
    diffs = []
    for _ in range(n_boot):
        s = rr.integers(0, len(y), len(y))
        if len(np.unique(y[s])) > 1:
            diffs.append(roc_auc_np(y[s], p2[s]) - roc_auc_np(y[s], p1[s]))
    diffs = np.array(diffs)
    p_two = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {"auc_1": float(a1), "auc_2": float(a2), "diff": float(a2 - a1), "p_two_sided": min(p_two, 1.0)}

paired_lf = {
    "A_vs_E_leakfree": paired_boot(oof_A, oof_E_lf, 801),
    "B_vs_E_leakfree": paired_boot(oof_B, oof_E_lf, 802),
    "C_vs_E_leakfree": paired_boot(oof_C, oof_E_lf, 803),
    "A_vs_E_only": paired_boot(oof_A, oof_E_only, 804),
    "B_vs_E_only": paired_boot(oof_B, oof_E_only, 805),
    "C_vs_E_only": paired_boot(oof_C, oof_E_only, 806),
}
print("Set E (leak-free): AUC=%.3f [%.3f, %.3f], Rep=%.3f±%.3f, Sens90=%.3f, Brier=%.3f, Cal=%.2f" % (
    res_E_lf["auc"], res_E_lf["ci95"][0], res_E_lf["ci95"][1], res_E_lf["rep_auc_mean"], res_E_lf["rep_auc_sd"],
    res_E_lf["sens_at_90spec"], res_E_lf["brier"], res_E_lf["cal_slope"]))
print("Set E_only (4 indices, no 11 raw): AUC=%.3f [%.3f, %.3f], Rep=%.3f±%.3f, Sens90=%.3f, Brier=%.3f, Cal=%.2f" % (
    res_E_only["auc"], res_E_only["ci95"][0], res_E_only["ci95"][1], res_E_only["rep_auc_mean"], res_E_only["rep_auc_sd"],
    res_E_only["sens_at_90spec"], res_E_only["brier"], res_E_only["cal_slope"]))
print("Paired tests:", json.dumps(paired_lf, indent=2))

def weighted_kde_landscape(d_vals, c_vals, w_vals, grid_n=50):
    w_norm = w_vals / w_vals.sum()
    n_eff = (w_vals.sum() ** 2) / np.sum(w_vals ** 2)
    mu_d = np.sum(w_norm * d_vals); sd_d = np.sqrt(np.sum(w_norm * (d_vals - mu_d) ** 2))
    mu_c = np.sum(w_norm * c_vals); sd_c = np.sqrt(np.sum(w_norm * (c_vals - mu_c) ** 2))
    bw_d = sd_d * (n_eff ** (-1.0 / 6.0))
    bw_c = sd_c * (n_eff ** (-1.0 / 6.0))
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
            if not supp[r, c]:
                continue
            patch = U[r-1:r+2, c-1:c+2]
            if U[r, c] <= patch.min() + 1e-12 and U[r, c] < np.sort(patch.ravel())[1]:
                minima.append((r, c))
    if not minima:
        idx_min = np.unravel_index(np.argmin(np.where(supp, U, np.inf)), U.shape)
        minima = [idx_min]
    ix = np.clip(np.searchsorted(gx, d_vals), 1, grid_n - 2)
    iy = np.clip(np.searchsorted(gy, c_vals), 1, grid_n - 2)
    basin_w = np.zeros(len(minima))
    for k in range(len(d_vals)):
        r, c = iy[k], ix[k]
        for _ in range(80):
            patch = U[max(0, r-1):min(grid_n, r+2), max(0, c-1):min(grid_n, c+2)]
            dr, dc = np.unravel_index(np.argmin(patch), patch.shape)
            nr, nc = max(0, r-1) + dr, max(0, c-1) + dc
            if (nr, nc) == (r, c):
                break
            r, c = nr, nc
        dists_m = [(r - mr)**2 + (c - mc)**2 for mr, mc in minima]
        basin_w[int(np.argmin(dists_m))] += w_norm[k]
    n_subst = int(np.sum(basin_w >= 0.10))
    U_ind = np.empty(len(d_vals))
    for k in range(len(d_vals)):
        p_k = np.sum(w_norm * np.exp(-0.5 * (((d_vals[k] - d_vals)/bw_d)**2 + ((c_vals[k] - c_vals)/bw_c)**2))) / (2 * np.pi * bw_d * bw_c)
        U_ind[k] = -np.log(max(p_k, 1e-12))
    return n_subst, U_ind, float(n_eff)

# run ipw handedness sensitivity scenario
def run_ipw_scenario(p_lh_pop, seed=900):
    p_lh_samp = float(is_lh.mean())
    w = np.where(is_lh, p_lh_pop / p_lh_samp, (1.0 - p_lh_pop) / (1.0 - p_lh_samp))
    w_norm = w / w.sum()
    prev_w = float(np.sum(w_norm * y))
    p_low_vec = ind_df["p_low_regime"].to_numpy(float)
    m_pl = np.isfinite(p_low_vec)
    E_w_plow = float(np.sum(w[m_pl] * p_low_vec[m_pl]) / np.sum(w[m_pl]))

    d_c, c_c, w_c, y_c = d_obs[m_cNL], cNL_obs[m_cNL], w[m_cNL], y[m_cNL]
    n_basins, U_ind, n_eff = weighted_kde_landscape(d_c, c_c, w_c, grid_n=50)
    w_at = w_c[y_c == 1]; w_ty = w_c[y_c == 0]
    m_at = float(np.sum(w_at * U_ind[y_c == 1]) / w_at.sum())
    m_ty = float(np.sum(w_ty * U_ind[y_c == 0]) / w_ty.sum())
    v_at = float(np.sum(w_at * (U_ind[y_c == 1] - m_at)**2) / w_at.sum())
    v_ty = float(np.sum(w_ty * (U_ind[y_c == 0] - m_ty)**2) / w_ty.sum())
    d_w = float((m_at - m_ty) / np.sqrt(0.5 * (v_at + v_ty)))

    rr = np.random.default_rng(seed)
    p_resamp = w_c / w_c.sum()
    ge2 = 0
    for _ in range(500):
        idx = rr.choice(len(d_c), size=len(d_c), replace=True, p=p_resamp)
        nb, _, _ = weighted_kde_landscape(d_c[idx], c_c[idx], np.ones(len(idx)), grid_n=35)
        if nb >= 2:
            ge2 += 1

    screens = {}
    for name, probs in [("A_hand", oof_A), ("B_demo_struct", oof_B), ("C_nl_tasks", oof_C),
                        ("E_leakfree", oof_E_lf), ("E_only", oof_E_only)]:
        auc_w = roc_auc_np(y, probs, sample_weight=w)
        brier_w = float(np.sum(w_norm * (probs - y) ** 2))
        cal_w = cal_slope_np(probs, y, sample_weight=w)
        triage_w = []
        for t in [0.10, 0.20, 0.30]:
            ref = probs >= t
            ref_rate_w = float(np.sum(w_norm[ref]))
            tp_w = float(np.sum(w_norm[ref & (y == 1)]))
            tn_w = float(np.sum(w_norm[(~ref) & (y == 0)]))
            sens_w = float(tp_w / prev_w) if prev_w > 0 else None
            ppv_w = float(tp_w / ref_rate_w) if ref_rate_w > 0 else None
            npv_w = float(tn_w / (1.0 - ref_rate_w)) if (1.0 - ref_rate_w) > 0 else None
            triage_w.append({
                "t": t, "refer_rate_w": ref_rate_w, "sensitivity_w": sens_w,
                "ppv_w": ppv_w, "npv_w": npv_w
            })
        screens[name] = {"auc_w": auc_w, "brier_w": brier_w, "cal_slope_w": cal_w, "triage_w": triage_w}
    return {
        "p_lh_pop": p_lh_pop, "p_lh_sample": p_lh_samp, "n_eff_landscape": n_eff,
        "atyp_prevalence_w": prev_w, "E_w_p_low": E_w_plow,
        "n_substantial_basins_w": n_basins, "boot_pct_ge2_basins_w": float(ge2 / 500.0),
        "U_atyp_w": m_at, "U_typ_w": m_ty, "delta_U_w": float(m_at - m_ty), "cohens_d_U_w": d_w,
        "screens_w": screens,
    }

print("Running IPW handedness-oversampling sensitivity (10% LH primary, 12% LH secondary)...")
ipw_10 = run_ipw_scenario(0.10, seed=910)
ipw_12 = run_ipw_scenario(0.12, seed=912)

print("IPW 10%% LH: prev=%.3f, E_w[P(low)]=%.3f, basins=%d (ge2=%.1f%%), dU=%.2f (d=%.2f), AUC_C=%.3f, AUC_Elf=%.3f, AUC_Eonly=%.3f" % (
    ipw_10["atyp_prevalence_w"], ipw_10["E_w_p_low"], ipw_10["n_substantial_basins_w"],
    100*ipw_10["boot_pct_ge2_basins_w"], ipw_10["delta_U_w"], ipw_10["cohens_d_U_w"],
    ipw_10["screens_w"]["C_nl_tasks"]["auc_w"], ipw_10["screens_w"]["E_leakfree"]["auc_w"], ipw_10["screens_w"]["E_only"]["auc_w"]))
print("IPW 12%% LH: prev=%.3f, E_w[P(low)]=%.3f, basins=%d (ge2=%.1f%%), dU=%.2f (d=%.2f), AUC_C=%.3f, AUC_Elf=%.3f, AUC_Eonly=%.3f" % (
    ipw_12["atyp_prevalence_w"], ipw_12["E_w_p_low"], ipw_12["n_substantial_basins_w"],
    100*ipw_12["boot_pct_ge2_basins_w"], ipw_12["delta_U_w"], ipw_12["cohens_d_U_w"],
    ipw_12["screens_w"]["C_nl_tasks"]["auc_w"], ipw_12["screens_w"]["E_leakfree"]["auc_w"], ipw_12["screens_w"]["E_only"]["auc_w"]))

out_json = {
    "leakfree_screening": {
        "E_leakfree": res_E_lf,
        "E_only": res_E_only,
        "paired_bootstrap": paired_lf,
    },
    "ipw_sensitivity": {
        "lh_10pct": ipw_10,
        "lh_12pct": ipw_12,
    },
}
with open(ROOT / "outputs" / "11a_ipw_and_leakfree.json", "w") as fp:
    json.dump(out_json, fp, indent=2)
np.savez(ROOT / "outputs" / "11a_leakfree_oof.npz", E_leakfree=oof_reps_E_lf, E_only=oof_reps_E_only)

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.0})
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=300)

ax = axes[0]
curves = [
    ("A: Handedness", oof_A, "#7f7f7f", clin0["results"]["A_hand"]["auc"]),
    ("B: + Demo/Struct", oof_B, "#1f77b4", clin0["results"]["B_demo_struct"]["auc"]),
    ("C: + Non-lang tasks", oof_C, "#2ca02c", clin0["results"]["C_nl_tasks"]["auc"]),
    ("E: + Lang-free attr. (LF)", oof_E_lf, "#9467bd", res_E_lf["auc"]),
    ("E_only: 4 attr. indices", oof_E_only, "#ff7f0e", res_E_only["auc"]),
]
for lab_c, pr, col, auc_v in curves:
    fpr, tpr = roc_curve_np(y, pr)
    ax.plot(fpr, tpr, label=f"{lab_c} ({auc_v:.3f})", color=col, lw=1.6)
ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("(a) ROC: language-task-free\ndetection of atypical organization")
ax.legend(loc="lower right", frameon=True, framealpha=0.85)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
qs = np.quantile(oof_C, np.linspace(0, 1, 6))
qs[0] -= 1e-6; qs[-1] += 1e-6
mx, my, yerr = [], [], []
for b_i in range(5):
    m_b = (oof_C > qs[b_i]) & (oof_C <= qs[b_i + 1])
    nb = m_b.sum()
    p_hat = y[m_b].mean()
    mx.append(oof_C[m_b].mean()); my.append(p_hat)
    yerr.append(1.96 * np.sqrt(max(p_hat * (1 - p_hat) / max(nb, 1), 1e-9)))
ax.errorbar(mx, my, yerr=yerr, fmt="o-", color="#2ca02c", lw=1.5, capsize=3, label="Set C (primary)")
ax.plot([0, 0.7], [0, 0.7], "k--", lw=0.8, alpha=0.6)
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed atypical proportion")
ax.set_title("(b) Calibration: language-task-free\nscreen C (slope %.2f, Brier %.3f)" % (
    clin0["results"]["C_nl_tasks"]["calibration_slope"], clin0["results"]["C_nl_tasks"]["brier"]))
ax.set_xlim(-0.02, 0.65); ax.set_ylim(-0.02, 0.70)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[2]
ts = np.linspace(0.02, 0.55, 60)
for lab_c, pr, col in [("A: Handedness", oof_A, "#7f7f7f"),
                       ("C: + Non-lang tasks", oof_C, "#2ca02c"),
                       ("E: Leak-free attr.", oof_E_lf, "#9467bd"),
                       ("E_only: 4 indices", oof_E_only, "#ff7f0e")]:
    refs = [np.mean(pr >= t) * 100 for t in ts]
    sens = [np.mean(pr[y == 1] >= t) * 100 for t in ts]
    ax.plot(refs, sens, label=lab_c, color=col, lw=1.6)
ax.set_xlabel("Cases referred (%)"); ax.set_ylabel("Atypical cases captured (%)")
ax.set_title("(c) Triage operating curves\n(language-task-free screens)")
ax.legend(loc="lower right", frameon=True, framealpha=0.85)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(ROOT / "figures" / "fig5_clinical.pdf", bbox_inches="tight")
fig.savefig(ROOT / "figures" / "fig5_clinical.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved outputs/11a_ipw_and_leakfree.json and regenerated fig5_clinical.pdf/.png!")
