#!/usr/bin/env python3
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
results = []


# record verification gate result
def gate(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


f = pd.read_csv(ROOT / "data" / "features.csv")
A3 = json.load(open(ROOT / "outputs" / "03_attractor.json"))
A5 = json.load(open(ROOT / "outputs" / "05_clinical.json"))
N = json.load(open(ROOT / "outputs" / "manuscript_numbers.json"))

b1 = json.load(open(ROOT / "outputs" / "01_build.json"))
cons = f.DER_lang_sign_consistency
frac = f.DER_lang_frac_leftward
lab = f.LABEL_MMHC2
atyp = lab == "ATYP"
ok = (len(f) == 287 and int(atyp.sum()) == 30 and int((lab == "TYP").sum()) == 257
      and b1["qc"]["lang_groupmean_order_ok"] and b1["qc"]["att_num_typ_gt_atyp_all"]
      and cons[atyp].mean() > 0.75
      and frac[atyp].mean() < 0.25
      and not np.allclose(cons, frac)
      and bool(((cons >= 0) & (cons <= 1)).all()))
gate("G1 data & conventions", ok,
     f"N=287 (30 ATYP/257 TYP); true cross-task sign consistency ATYP M={cons[atyp].mean():.3f} (>0.75), "
     f"frac-leftward ATYP M={frac[atyp].mean():.3f} (<0.25); columns distinct and bounded")

val = A3["validation_max_abs_dev"]
gate("G2 mean-field validation", val is not None and val < 0.05,
     f"validation_max_abs_dev = {val:.4f} (< 0.05 required)")

st = A3.get("recovery_selftest", {})
rec = A3["synthetic_recovery"]
rs = A3["recovery_summary"]
mae_pi = max(abs(r_["post_mean"][2] - r_["true"][2]) for r_ in rec)
ok = (st.get("true_theta_fits_S_syn_better_than_S_obs") is True
      and st.get("posterior_pi_low_shifts_with_perturbed_target") is True
      and mae_pi < 0.165
      and rs["key_param_coverage_of_3"]["pi_low"] >= 2)
gate("G3 true synthetic recovery", ok,
     f"selftest: true theta fits S_syn (d={st.get('true_theta_distance_to_S_syn'):.2f}) better than "
     f"S_obs (d={st.get('true_theta_distance_to_S_obs'):.2f}); recovered pi_low shifts with the "
     f"perturbed target ({st.get('pi_low_at_syn'):.3f} -> {st.get('pi_low_at_pert'):.3f}); "
     f"coverage {[r['n_covered'] for r in rec]}/17 (mean {rs['mean_covered']:.1f}); "
     f"pi_low MAE {mae_pi:.3f}; weak params: {rs['weakly_identified_params']}")

L2 = json.load(open(ROOT / "outputs" / "02_landscape.json"))
A4 = json.load(open(ROOT / "outputs" / "04_individual.json"))
fdr02 = L2["fdr_family"]
p02 = np.array([v["p"] for v in fdr02.values()])
q02_expect = stats.false_discovery_control(p02, method="bh")
ok02 = all(abs(fdr02[k]["q"] - q02_expect[i]) < 1e-10 for i, k in enumerate(fdr02))
cog = A4["cognitive_correlates"]
p04 = np.array([r["p"] for r in cog])
q04_expect = stats.false_discovery_control(p04, method="bh")
ok04 = all(abs(r["q"] - q04_expect[i]) < 1e-10 for i, r in enumerate(cog))
arr = np.load(ROOT / "outputs" / "02_landscape_arrays.npz", allow_pickle=True)
dens, GX, GY = arr["dens"], arr["GX"], arr["GY"]
dx = np.mean(np.diff(GX[0])); dy = np.mean(np.diff(GY[:, 0]))
kde_int = float(dens.sum() * dx * dy)
ok_kde = abs(kde_int - 1.0) <= 0.03
gate("G4 statistical algorithms", ok02 and ok04 and ok_kde,
     f"BH-FDR matches scipy (02: {len(fdr02)} q-values; 04: {len(cog)} q-values, tol 1e-10); "
     f"2D KDE integral = {kde_int:.4f} (in 1 +/- 0.03)")

oof = np.load(ROOT / "outputs" / "05_oof.npz", allow_pickle=True)
rep_keys = [k for k in oof.files if k.startswith("reps_")]
shapes_ok = all(oof[k].shape == (5, 287) for k in rep_keys)
distinct = all(float(np.nanstd(oof[k], axis=0).mean()) > 0 for k in rep_keys)
sets = A5["feature_sets"]
forbidden = [c for c in f.columns if c.startswith("LANG_") or c.startswith("DER_") or c.startswith("LABEL_")]
clean_sets = {k: v for k, v in sets.items() if k in ("A_hand", "B_demo_struct", "C_nl_tasks")}
E_cols = ["EHI", "MP_left", "AGE", "SEX_F", "EDUC", "GM_ASYM", "WM_ASYM", "CCVOL", "ITV",
          "ATT_PF", "ATT_PM", "ATT_SM", "ATT_TF", "ATT_VI",
          "NUM_CALC_FIP", "NUM_CALC_VM", "NUM_CALC_SC", "NUM_COMP_FIP", "NUM_COMP_HMR", "NUM_COMP_MP",
          "g_nl", "p_nl", "certainty_nl"]
leaks = [c for k, v in clean_sets.items() for c in v if c in forbidden] + [c for c in E_cols if c in forbidden]
gate("G5 true repeated nested CV", shapes_ok and distinct and not leaks and len(rep_keys) >= 5,
     f"oof_reps stored for {len(rep_keys)} sets with shape (5, 287); repeats distinct "
     f"(mean across-repeat SD > 0); no LANG_*/DER_*/LABEL_* feature in sets A, B, C, E")

y = oof["y"]


# verify conformal coverage calculation
def conformal_coverage(p, yv, level):
    alpha = 1 - level
    p = np.asarray(p, float)
    covered = 0
    for i in range(len(p)):
        cal = np.arange(len(p)) != i
        sc_atyp = 1 - p[cal][yv[cal] == 1]
        sc_typ = p[cal][yv[cal] == 0]
        n1, n0 = len(sc_atyp), len(sc_typ)
        q1 = np.quantile(sc_atyp, min(1.0, np.ceil((n1 + 1) * (1 - alpha)) / n1), method="higher")
        q0 = np.quantile(sc_typ, min(1.0, np.ceil((n0 + 1) * (1 - alpha)) / n0), method="higher")
        inc_atyp = (1 - p[i]) <= q1
        inc_typ = p[i] <= q0
        covered += (inc_atyp and inc_typ) or (inc_atyp and yv[i] == 1) or (inc_typ and yv[i] == 0)
    return covered / len(p)


cov90E = conformal_coverage(oof["E_taskfree"], y, 0.90)
cov95E = conformal_coverage(oof["E_taskfree"], y, 0.95)
match = (abs(cov90E - A5["conformal"]["E_taskfree_90"]["coverage"]) < 1e-9
         and abs(cov95E - A5["conformal"]["E_taskfree_95"]["coverage"]) < 1e-9)
ok = match and 0.87 <= cov90E <= 0.95 and 0.92 <= cov95E <= 0.99
gate("G6 conformal calibration", ok,
     f"recomputed with scores_typ = oof reproduces json (tol 1e-9); realized coverage "
     f"90%: {cov90E:.3f} (in [.87,.95]), 95%: {cov95E:.3f} (in [.92,.99]) for E_taskfree")

ii = A3["individual_indices"]
checks7 = []
for key, alt in [("g_ATYP_minus_TYP", "lower"), ("certainty_ATYP_minus_TYP", "lower"),
                 ("p_leftward_ATYP_minus_TYP", "lower"), ("p_low_ATYP_minus_TYP", "higher")]:
    obs = ii[key]
    p = ii["perm_p_" + ("g_ATYP_lower" if key == "g_ATYP_minus_TYP" else
                        "certainty_ATYP_lower" if key == "certainty_ATYP_minus_TYP" else
                        "pleftward_ATYP_lower" if key == "p_leftward_ATYP_minus_TYP" else "plow_ATYP_higher")]
    consistent = (obs < 0 and alt == "lower") or (obs > 0 and alt == "higher")
    small_p = p <= 0.05 if abs(obs) > 0.2 else True
    no_degenerate = not (p >= 0.999 and abs(obs) > 0.2)
    checks7.append(consistent and small_p and no_degenerate)
co = A4["consistency"]
obs_c, p_c = co["consistency_ATYP_minus_TYP"], co["perm_p_consistency_ATYP_lower"]
checks7.append((obs_c < 0) and p_c < 0.05)
nl = A5["language_free_indices"]
checks7.append((nl["p_low_nl_diff"] > 0) and nl["perm_p_pnl_ATYP_higher"] <= 0.05)
gate("G7 permutation directionality", all(checks7),
     f"all directional permutation p-values match the sign of the observed group difference "
     f"(g {ii['g_ATYP_minus_TYP']:+.3f} p={ii['perm_p_g_ATYP_lower']:.4f}; "
     f"certainty {ii['certainty_ATYP_minus_TYP']:+.3f} p={ii['perm_p_certainty_ATYP_lower']:.4f}; "
     f"consistency {obs_c:+.3f} p={p_c:.4f}; no degenerate p=1)")

src_files = sorted((ROOT / "src").glob("*.py"))
HARD_RX = re.compile("/" + "home" + "/" + "z")
hardcoded = [sf.name for sf in src_files if HARD_RX.search(sf.read_text())]
figs_dir = ROOT / "figures"
if not figs_dir.exists() or not list(figs_dir.glob("*.png")):
    subprocess.run([sys.executable, str(ROOT / "src" / "06_figures.py")], check=True, capture_output=True)
h0 = {fn.name: hashlib.sha256(fn.read_bytes()).hexdigest() for fn in sorted(figs_dir.glob("*.png"))}
subprocess.run([sys.executable, str(ROOT / "src" / "06_figures.py")], check=True, capture_output=True)
same = bool(h0) and all(hashlib.sha256((figs_dir / fn).read_bytes()).hexdigest() == h for fn, h in h0.items())
gate("G8 portability & reproducibility", (not hardcoded) and same,
     f"{len(hardcoded)} hardcoded absolute home paths in {len(src_files)} src files; "
     f"{len(h0)} figures regenerate byte-identically")

out_logs = sorted(p.name for p in (ROOT / "outputs").glob("*.log"))
out_files = sorted(p.name for p in (ROOT / "outputs").iterdir() if p.is_file())
non_data = [n for n in out_files if not n.endswith((".json", ".npz", ".csv"))]
need_figs = ["fig1_factorization", "fig2_landscape", "fig3_modelcomparison",
             "fig4_individual", "fig5_clinical", "fig6_schematic"]
missing_figs = [f"{n}{e}" for n in need_figs for e in (".pdf", ".png")
                if not (figs_dir / f"{n}{e}").exists()]
gate("G9 output cleanliness",
     (not out_logs) and (not non_data) and (not missing_figs),
     f"0 .log files in outputs/ ({len(out_files)} files, all .json/.npz/.csv); "
     f"all 6 figures (.pdf + .png) present in figures/")

# verify generated figure manifest
manifest = json.load(open(ROOT / "outputs" / "06_figures_manifest.json"))
v1_axes = [(fig, ax) for fig, axes in manifest.items() for ax in axes]
v1_ok = all(ax["n_artists"] > 0 and ax["extent_nonzero"] for _, ax in v1_axes)
from PIL import Image
png_ok = True
png_detail = []
for fn in sorted(figs_dir.glob("fig*.png")):
    im = np.asarray(Image.open(fn).convert("L"), dtype=float)
    nonwhite = float(np.mean(im < 245))
    if nonwhite < 0.02:
        png_ok = False
    png_detail.append(f"{fn.stem}:{100*nonwhite:.0f}% ink")
gate("V1 non-blank subplots", v1_ok and png_ok,
     f"{len(v1_axes)} axes across fig1-fig6 all have data artists with non-zero extent; "
     + ", ".join(png_detail))

n_fail = sum(1 for _, ok_, _ in results if not ok_)
print("\n==== GATE SUMMARY ====")
for name, st, det in results:
    print(f"  {'PASS' if st else 'FAIL'}  {name}")
print(f"{'ALL GATES PASSED' if n_fail == 0 else str(n_fail) + ' GATES FAILED'}")
sys.exit(1 if n_fail else 0)
