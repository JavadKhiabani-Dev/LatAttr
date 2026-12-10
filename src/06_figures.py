#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(20261202)

f = pd.read_csv(ROOT / "data" / "features.csv")
L2 = json.load(open(ROOT / "outputs" / "02_landscape.json"))
A3 = json.load(open(ROOT / "outputs" / "03_attractor.json"))
A4 = json.load(open(ROOT / "outputs" / "04_individual.json"))
A5 = json.load(open(ROOT / "outputs" / "05_clinical.json"))
arr = np.load(ROOT / "outputs" / "02_landscape_arrays.npz", allow_pickle=True)
ind = np.load(ROOT / "outputs" / "03_individual_indices.npz", allow_pickle=True)
oof = np.load(ROOT / "outputs" / "05_oof.npz", allow_pickle=True)
U11a = json.load(open(ROOT / "outputs" / "11a_ipw_and_leakfree.json"))
U11b = json.load(open(ROOT / "outputs" / "11b_circuit_cv_and_m4_ext.json"))
oof_lf = np.load(ROOT / "outputs" / "11a_leakfree_oof.npz", allow_pickle=True)

def roc_curve_np(y_true, y_score):
    y_true = np.asarray(y_true, float)
    y_score = np.asarray(y_score, float)
    order = np.argsort(-y_score, kind="mergesort")
    y_t = y_true[order]; s_t = y_score[order]
    distinct = np.where(np.diff(s_t))[0]
    thr_idx = np.r_[distinct, y_t.size - 1]
    tps = np.cumsum(y_t)[thr_idx]
    fps = np.cumsum(1.0 - y_t)[thr_idx]
    tps = np.r_[0.0, tps]; fps = np.r_[0.0, fps]
    return fps / max(fps[-1], 1e-12), tps / max(tps[-1], 1e-12)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
C_T = "#3B6FB6"
C_A = "#D1615D"
C_N = "#4C9F70"

manifest = {}

def register(fig, name):
    axes = []
    for i, ax in enumerate(fig.axes):
        n_art = len(ax.lines) + len(ax.collections) + len(ax.patches) + len(ax.images) \
            + sum(len(cont) for cont in ax.containers)
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        axes.append({"axis": i, "n_artists": int(n_art),
                     "extent_nonzero": bool((x1 - x0) > 0 and (y1 - y0) > 0)})
    manifest[name] = axes

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# export figure as pdf and png
def save(fig, name):
    register(fig, name)
    fig.savefig(ROOT / "figures" / f"{name}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax = axes[0]
lc, ac, nc = f.DER_lang_commit.to_numpy(float), f.DER_att_commit.to_numpy(float), f.DER_num_commit.to_numpy(float)
lab = f.LABEL_MMHC2.to_numpy()
m = np.isfinite(lc) & np.isfinite(ac) & np.isfinite(nc)
ax.scatter(ac[m], nc[m], s=14, c=[C_A if v == "ATYP" else C_T for v in lab[m]], alpha=0.65, lw=0)
r = L2["f1_coupling"]["r_att_num"]
ax.set_xlabel("Attention commitment (LBJ, canonical-oriented)")
ax.set_ylabel("Numerical commitment (LUCA)")
ax.set_title("(a) Commitment manifold\natt–num r = %.2f [%.2f, %.2f]" % (r["r"], r["ci"][0], r["ci"][1]))
ax.annotate("ATYP", xy=(ac[m & (lab == 'ATYP')].mean(), nc[m & (lab == 'ATYP')].mean()),
            xytext=(ac[m & (lab == 'ATYP')].mean() + 0.25, nc[m & (lab == 'ATYP')].mean() + 0.12),
            color=C_A, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_A, lw=1))
ax = axes[1]
d = f.DER_lang_direction.to_numpy(float)
m2 = np.isfinite(d) & np.isfinite(ac)
ax.scatter(np.abs(d[m2]), ac[m2], s=14, c=[C_A if v == "ATYP" else C_T for v in lab[m2]], alpha=0.65, lw=0)
r1 = L2["f1_coupling"]["r_lang_att"]
ax.set_xlabel("|Language direction| (commitment)")
ax.set_ylabel("Attention commitment")
ax.set_title("(b) Magnitude coupling is weak\n|lang|–att r = %.2f" % r1["r"])
ax = axes[2]
names = list(L2["pca"]["pc1_loadings"].keys())
vals = [L2["pca"]["pc1_loadings"][k] for k in names]
short = [n.replace("LANG_SENTCORE_", "L·SC·").replace("LANG_SENTHUBS_", "L·SH·").replace("LANG_", "L·")
         .replace("ATT_", "A·").replace("NUM_CALC_", "N·C·").replace("NUM_COMP_", "N·K·") for n in names]
order = np.argsort(vals)
ax.barh(np.arange(len(names)), [vals[i] for i in order], color=C_N, alpha=0.85)
ax.set_yticks(np.arange(len(names)))
ax.set_yticklabels([short[i] for i in order], fontsize=7)
ax.set_xlabel("PC1 loading (all positive)")
ax.set_title("(c) Positive manifold\nPC1 = %.1f%% of variance" % (100 * L2["pca"]["var_explained"][0]))
fig.tight_layout()
save(fig, "fig1_factorization")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
GX, GY, U, dens = arr["GX"], arr["GY"], arr["U"], arr["dens"]
pts, pl = arr["pts"], arr["lab"]
ax = axes[0]
c = ax.contourf(GX, GY, U, levels=18, cmap="viridis_r")
ax.scatter(pts[:, 0], pts[:, 1], s=8, c=["white" for _ in pl], alpha=0.5, lw=0)
for a, b, u_, dd_ in [(mm["x"], mm["y"], mm["U"], mm["density"]) for mm in L2["f2_landscape"]["minima"][:3]]:
    ax.plot(a, b, marker="*", ms=13, color="#FFD700", mec="k", mew=0.6)
ax.set_xlabel("Language direction (+ leftward)")
ax.set_ylabel("Non-language commitment")
ax.set_title("(a) Potential landscape U = −ln p̂", pad=10)
cb = plt.colorbar(c, ax=ax, pad=0.02)
cb.set_label("Potential U", rotation=270, fontsize=8, labelpad=14)
U_ind = arr["U_ind"]
ax = axes[1]
vals_u = [U_ind[pl == "TYP"], U_ind[pl == "ATYP"]]
vals_u = [v[np.isfinite(v)] for v in vals_u]
bp = ax.boxplot(vals_u, patch_artist=True, widths=0.55, labels=["Typical (n=%d)" % len(vals_u[0]),
                                                                "Atypical (n=%d)" % len(vals_u[1])])
for patch, col in zip(bp["boxes"], [C_T, C_A]):
    patch.set_facecolor(col); patch.set_alpha(0.6)
for i, v in enumerate(vals_u):
    ax.plot(rng.normal(i + 1, 0.06, len(v)), v, ".", ms=2.5, alpha=0.45, color="k")
ax.set_ylim(top=max(np.nanmax(v) for v in vals_u) * 1.10)
ax.set_ylabel("Potential U at individual location")
ui = L2["f2_landscape"]["U_individuals"]
ax.set_title("(b) Atypicals on the shelf\nΔ = %.2f, d = %.2f, p < .001" % (ui["mean_U_ATYP"] - ui["mean_U_TYP"], ui["cohen_d"]))
ax = axes[2]
prof = L2["f2_heteroscedasticity"]["profile"]
qs = [p["quintile"] + 1 for p in prof]
sds = [p["sd_direction"] for p in prof]
pct = [100 * p["pct_rightward"] for p in prof]
ax.bar(qs, sds, color=C_N, alpha=0.7, label="SD of direction")
ax2 = ax.twinx()
ax2.plot(qs, pct, "o-", color=C_A, lw=1.5, label="% rightward")
ax2.set_ylabel("% rightward language", color=C_A)
ax.set_xlabel("Non-language commitment quintile")
ax.set_ylabel("SD of language direction")
ax.set_title("(c) State-dependent noise")
ax.set_xticks(qs)
h1, l1 = ax.get_legend_handles_labels(); h2, l2_ = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2_, loc="upper right", fontsize=7, frameon=False)
fig.tight_layout()
save(fig, "fig2_landscape")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
mc = A3["model_comparison"]
models = ["M1", "M2", "M2p", "M3", "M4"]
mlabels = ["M1 mirror (k=%d)" % mc["k_free_parameters"]["M1"],
           "M2 indep. (k=%d)" % mc["k_free_parameters"]["M2"],
           "M2p smooth (k=%d)" % mc["k_free_parameters"]["M2p"],
           "M3 regime (k=%d)" % mc["k_free_parameters"]["M3"],
           "M4 two-factor (k=%d)" % mc["k_free_parameters"]["M4"]]
ax = axes[0]
best = [mc["best_fit_distance"][m] for m in models]
cv5_mean = [U11b["cv5_summary"][m]["mean_abs_z_mean"] for m in models]
cv5_sd = [U11b["cv5_summary"][m]["mean_abs_z_sd"] for m in models]
xpos = np.arange(5)
b1 = ax.bar(xpos - 0.19, best, 0.36, color=[C_A, "#A6403D", "#C98A5E", C_N, C_T], label="In-sample fit (RMS z)")
ax.set_ylabel("In-sample ABC distance (RMS z)", fontsize=8)
ax.set_ylim(0, 3.35)
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(True)
b2 = ax2.bar(xpos + 0.19, cv5_mean, 0.36, yerr=cv5_sd, capsize=2.5,
             color="#6E6E6E", alpha=0.60, ecolor="#333333", error_kw={"lw": 0.9},
             label="5-fold CV held-out |z| (±SD)")
ax2.set_ylabel("5-fold CV held-out mean |z|", color="#444444", fontsize=8)
ax2.tick_params(axis="y", colors="#444444")
ax2.set_ylim(0, 1.85)
ax.axhline(2.0, ls="--", color="#AAAAAA", lw=0.8)
ax.set_xticks(xpos)
ax.set_xticklabels([m.split()[0] + "\n" + m.split()[1] + f"\n(k={mc['k_free_parameters'][m.split()[0]]})" for m in mlabels], rotation=0, fontsize=7)
ax.set_title("(a) In-sample fit vs. 5-fold CV")
h1, l1 = ax.get_legend_handles_labels(); h2, l2_ = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2_, fontsize=6.2, loc="upper right", frameon=False)
ax = axes[1]
STAT = A3["summary_stat_names"]
key_stats = ["r_cA_cN", "r_d_cNL", "partial_r_d_cA_given_absd", "task_agreement_rightward"]
S_obs = np.array(A3["summary_stats_obs"])
x = np.arange(len(key_stats))
w = 0.15
for j, m in enumerate(models):
    res = A3["abc"][m]
    vals = [res["pp_mean"][STAT.index(k)] for k in key_stats]
    ax.bar(x + (j - 2) * w, vals, w, label=m)
obs_vals = [S_obs[STAT.index(k)] for k in key_stats]
ax.plot(x, obs_vals, "D", color="k", ms=7, label="Observed", zorder=5)
ax.set_xticks(x); ax.set_xticklabels(["att–num\nr", "dir–commit\nr", "partial r\n(dir,att||d|)", "rightward\ntask agree."], fontsize=7)
ax.set_title("(b) Discriminating statistics")
ax.legend(fontsize=6.5, frameon=False, ncol=2)
ax = axes[2]
res = A3["abc"]["M4"]
zs = np.abs(np.array(res["pp_z"]))
ax.barh(range(19), zs, color=C_T, alpha=0.8)
ax.axvline(2, ls="--", color=C_A, lw=1)
ax.set_yticks(range(19)); ax.set_yticklabels([s.replace("_d_cA_given_absd", "").replace("task_agreement_", "agr_") for s in STAT], fontsize=6)
ax.set_xlabel("|z| (posterior predictive)")
ax.set_title("(c) M4 posterior predictive checks")
fig.tight_layout()
save(fig, "fig3_modelcomparison")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
lab = ind["lab"].astype(str)
p_low, g_hat = ind["p_low"].astype(float), ind["g_hat"].astype(float)
cert, p_left = ind["certainty"].astype(float), ind["p_leftward"].astype(float)
ax = axes[0]
vals0 = [p_low[lab == "TYP"], p_low[lab == "ATYP"]]
vals0 = [v[np.isfinite(v)] for v in vals0]
bp = ax.boxplot(vals0, patch_artist=True, widths=0.55, labels=["Typical", "Atypical"])
for patch, col in zip(bp["boxes"], [C_T, C_A]):
    patch.set_facecolor(col); patch.set_alpha(0.6)
for i, v in enumerate(vals0):
    ax.plot(rng.normal(i + 1, 0.06, len(v)), v, ".", ms=2.5, alpha=0.45, color="k")
ii = A3["individual_indices"]
ax.set_ylabel("P(under-differentiated regime)")
ax.set_title("(a) Regime probability\nATYP %.2f vs TYP %.2f, p < .001" % (ii["p_low_ATYP"], ii["p_low_TYP"]))
ax = axes[1]
vals1 = [g_hat[lab == "TYP"], g_hat[lab == "ATYP"]]
vals1 = [v[np.isfinite(v)] for v in vals1]
bp = ax.boxplot(vals1, patch_artist=True, widths=0.55, labels=["Typical", "Atypical"])
for patch, col in zip(bp["boxes"], [C_T, C_A]):
    patch.set_facecolor(col); patch.set_alpha(0.6)
for i, v in enumerate(vals1):
    ax.plot(rng.normal(i + 1, 0.06, len(v)), v, ".", ms=2.5, alpha=0.45, color="k")
ax.set_ylabel("Latent gain ĝ")
ax.set_title("(b) Differentiation gain\nATYP %.2f vs TYP %.2f, p < .001" % (ii["g_ATYP"], ii["g_TYP"]))
ax = axes[2]
pdf = pd.read_csv(ROOT / "outputs" / "04_individual.csv")
m = np.isfinite(pdf.g_hat) & np.isfinite(pdf.sign_consistency)
resid_g = pdf.g_hat[m] - np.polyval(np.polyfit(np.abs(pdf.lang_direction[m]), pdf.g_hat[m], 1), np.abs(pdf.lang_direction[m]))
resid_c = pdf.sign_consistency[m] - np.polyval(np.polyfit(np.abs(pdf.lang_direction[m]), pdf.sign_consistency[m], 1), np.abs(pdf.lang_direction[m]))
ax.scatter(resid_g, resid_c, s=13, alpha=0.6, lw=0, color=[C_A if v == "ATYP" else C_T for v in pdf.label_mmhc2[m]])
ax.set_xlabel("ĝ residual (|direction| partialed out)")
ax.set_ylabel("Cross-task sign agreement residual")
ax.set_title("(c) Gain predicts stability\npartial r = %.2f (EHI: %.2f)"
             % (A4["consistency"]["partial_r_g_given_absd"], A4["consistency"]["partial_r_EHI_given_absd"]))
fig.tight_layout()
save(fig, "fig4_individual")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
yv = oof["y"]
oof_E_lf = np.nanmean(oof_lf["E_leakfree"], axis=0)
sets = [
    ("A_hand", "A: handedness", "#888888", "-", oof["A_hand"], A5["results"]["A_hand"]["auc"]),
    ("B_demo_struct", "B: + demo/structural", "#D97B38", "-", oof["B_demo_struct"], A5["results"]["B_demo_struct"]["auc"]),
    ("C_nl_tasks", "C: + non-lang. tasks", C_N, "-", oof["C_nl_tasks"], A5["results"]["C_nl_tasks"]["auc"]),
    ("E_leakfree", "E: + lang.-free indices", C_T, "--", oof_E_lf, U11a["leakfree_screening"]["E_leakfree"]["auc"]),
]
ax = axes[0]
for name, lbl, col, ls_, p, auc in sets:
    mm = np.isfinite(p)
    fpr, tpr = roc_curve_np(yv[mm], p[mm])
    ax.plot(fpr, tpr, color=col, ls=ls_, lw=1.7, label="%s (%.3f)" % (lbl, auc))
ax.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.8)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(fontsize=6.5, loc="lower right", frameon=False)
ax.set_title("(a) ROC: language-task-free\ndetection of atypical organization")

ax = axes[1]
pC = oof["C_nl_tasks"]
mm = np.isfinite(pC)
p_, y_ = pC[mm], yv[mm]
n_bins = 5
qs = np.quantile(p_, np.linspace(0, 1, n_bins + 1))
qs[0] -= 1e-9
bin_id = np.digitize(p_, qs[1:-1])
bx, by, bci = [], [], []
for b_ in range(n_bins):
    sel = bin_id == b_
    n_b = int(sel.sum())
    obs = float(np.mean(y_[sel]))
    pred = float(np.mean(p_[sel]))
    ci = 1.96 * np.sqrt(max(obs * (1 - obs), 1.0 / max(n_b, 1)) / max(n_b, 1))
    bx.append(pred); by.append(obs); bci.append(ci)
ax.errorbar(bx, by, yerr=bci, fmt="o-", ms=5.5, color=C_N, capsize=3, lw=1.4, label="Set C (quintile bins)")
ax.plot([0, 0.72], [0, 0.72], ls=":", color="gray", lw=0.9, label="perfect calibration")
rC = A5["results"]["C_nl_tasks"]
ax.set_xlabel("Mean predicted P(ATYP) (quintile bin)")
ax.set_ylabel("Observed ATYP proportion")
ax.set_xlim(-0.02, 0.72); ax.set_ylim(-0.05, 0.85)
ax.legend(fontsize=6.8, loc="upper left", frameon=False)
ax.set_title("(b) Calibration, screen C\n(slope %.2f, Brier %.3f)" % (rC["calibration_slope"], rC["brier"]))

ax = axes[2]
ts = np.linspace(0.02, 0.60, 50)
for name, lbl, col, ls_, p, _ in sets:
    mm = np.isfinite(p)
    sens = [np.mean(p[mm][yv[mm] == 1] >= t) for t in ts]
    ref = [np.mean(p[mm] >= t) for t in ts]
    ax.plot(ref, sens, color=col, ls=ls_, lw=1.7, label=lbl.split(":")[0])
ax.set_xlabel("Referral rate (fraction screened in)")
ax.set_ylabel("Sensitivity (atypicals caught)")
ax.legend(fontsize=7, loc="lower right", frameon=False)
ax.set_title("(c) Triage operating curves\n(language-task-free screens)")
fig.tight_layout()
save(fig, "fig5_clinical")

# plot circuit schematic and regimes
JS, JC = 1.0, 0.55
def nullclines(g, b, n=400):
    kl = np.linspace(-1.2, 1.2, n)
    KL, KR = np.meshgrid(kl, kl)
    fL = -KL + np.tanh(g * (JS * KL - JC * KR) + b / 2)
    fR = -KR + np.tanh(g * (JS * KR - JC * KL) - b / 2)
    return KL, KR, fL, fR

p4 = A3["abc"]["M4"]["posterior_mean"]
mu_logg, sd_logg, pi_low, kappa, b0_high = p4[0], p4[1], p4[2], p4[3], p4[4]
g_hi = float(np.exp(mu_logg + sd_logg ** 2 / 2))
g_lo = float(kappa * g_hi)
b_hi = float(b0_high)

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
for ax, (g_, b_, ttl) in zip(axes, [(g_hi, b_hi, "Committed regime (high gain)"),
                                    (g_lo, 0.0, "Under-differentiated regime (κ·gain)")]):
    KL, KR, fL, fR = nullclines(g_, b_)
    ax.contour(KL, KR, fL, levels=[0], colors=C_T, linewidths=1.6)
    ax.contour(KL, KR, fR, levels=[0], colors=C_A, linewidths=1.6)
    kL_, kR_ = 0.2, -0.2
    for _ in range(400):
        nL = -kL_ + np.tanh(g_ * (JS * kL_ - JC * kR_) + b_ / 2)
        nR = -kR_ + np.tanh(g_ * (JS * kR_ - JC * kL_) - b_ / 2)
        kL_ += 0.35 * nL; kR_ += 0.35 * nR
    ax.plot(kL_, kR_, "*", ms=15, color="#FFD700", mec="k", mew=0.7)
    ax.set_xlabel("$\\kappa_L$ (left-mode activity)")
    ax.set_ylabel("$\\kappa_R$ (right-mode activity)")
    ax.set_title(ttl, fontsize=9)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.text(0.03, 0.04, "fixed point: $\\kappa_L = %.2f$, $\\kappa_R = %.2f$" % (kL_, kR_),
            transform=ax.transAxes, fontsize=7)
axes[0].text(0.42, 0.93, "g = %.2f, b = %.2f (posterior)" % (g_hi, b_hi), transform=axes[0].transAxes,
             fontsize=7.5, color=C_T)
axes[1].text(0.42, 0.93, "g = %.2f (κ·g), b = %.2f" % (g_lo, 0.0), transform=axes[1].transAxes,
             fontsize=7.5, color=C_A)
fig.suptitle("Rank-2 competing-modes circuit: two developmental regimes", fontsize=10, y=1.02)
fig.tight_layout()
save(fig, "fig6_schematic")

with open(ROOT / "outputs" / "06_figures_manifest.json", "w") as fh:
    # save figure manifest
    json.dump(manifest, fh, indent=1)
print("figures written:", sorted(p.name for p in FIG_DIR.glob("*.pdf")))
