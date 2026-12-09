#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
f = pd.read_csv(ROOT / "data" / "features.csv")
L2 = json.load(open(ROOT / "outputs" / "02_landscape.json"))
A3 = json.load(open(ROOT / "outputs" / "03_attractor.json"))
A4 = json.load(open(ROOT / "outputs" / "04_individual.json"))
A5 = json.load(open(ROOT / "outputs" / "05_clinical.json"))
B1 = json.load(open(ROOT / "outputs" / "01_build.json"))

N = {}
# collect sample and coupling metrics
N["n_total"] = 287
N["n_typ"] = 257
N["n_atyp"] = 30
N["n_female"] = int((f.SEX == "F").sum())
N["n_male"] = int((f.SEX == "H").sum())
N["age_mean"] = float(f.AGE.mean()); N["age_sd"] = float(f.AGE.std(ddof=1))
N["n_left_hand_MP"] = int((f.MP == "LH").sum()); N["n_right_hand_MP"] = int((f.MP == "RH").sum())
N["n_complete_lang_att_num"] = B1["qc"]["n_complete_all_asym"]
N["n_complete_lang"] = B1["qc"]["n_complete_lang"]
N["ehi_mean"] = float(f.EHI.mean()); N["ehi_sd"] = float(f.EHI.std(ddof=1))
N["itv_cm3_mean"] = float(f.ITV.mean() / 1000); N["itv_cm3_sd"] = float(f.ITV.std(ddof=1) / 1000)

c = L2["f1_coupling"]
N["f1_r_lang_att"] = c["r_lang_att"]["r"]; N["f1_ci_lang_att"] = c["r_lang_att"]["ci"]; N["f1_n_lang_att"] = c["r_lang_att"]["n"]
N["f1_r_lang_num"] = c["r_lang_num"]["r"]; N["f1_ci_lang_num"] = c["r_lang_num"]["ci"]; N["f1_n_lang_num"] = c["r_lang_num"]["n"]
N["f1_r_att_num"] = c["r_att_num"]["r"]; N["f1_ci_att_num"] = c["r_att_num"]["ci"]; N["f1_n_att_num"] = c["r_att_num"]["n"]
N["f1_r_att_num_within_typ"] = c["r_att_num"]["r_within_TYP"]; N["f1_ci_att_num_within_typ"] = c["r_att_num"]["ci_within_TYP"]
N["f1_lambda1_share"] = L2["f1_commitment_factor"]["lambda1_share"]
N["f1_pc1_var"] = L2["pca"]["var_explained"][0]
N["f1_pc1_all_positive"] = L2["pca"]["pc1_all_positive_loading"]
di = L2["f1_direction_independence"]
N["f1_partial_r_dir_att"] = di["partial_r_langdirection_attcommit_given_langcommit"]["r"]
N["f1_partial_p"] = di["partial_r_langdirection_attcommit_given_langcommit"]["p"]
N["f1_r_dir_att_within_typ"] = di["r_direction_att_within_TYP"]["r"]
N["f1_r_ehi_att"] = di["r_EHI_attcommit"]["r"]
g = L2["f1_group_contrast_att"]
N["f1_att_typ_mean"] = g["mean_TYP"]; N["f1_att_atyp_mean"] = g["mean_ATYP"]
N["f1_att_group_d"] = g["cohens_d"]; N["f1_att_group_p"] = g["welch_p"]
gl = L2["f1_group_contrast_langcommit"]
N["f1_langcommit_typ"] = gl["mean_TYP"]; N["f1_langcommit_atyp"] = gl["mean_ATYP"]; N["f1_langcommit_d"] = gl["cohens_d"]
N["f1_q_lang_att"] = L2["fdr_family"]["f1_lang_att"]["q"]
N["f1_q_att_num"] = L2["fdr_family"]["f1_att_num"]["q"]
N["f1_q_partial"] = L2["fdr_family"]["f1_partial_dir_att"]["q"]
S = A3["summary_stat_names"]; SO = A3["summary_stats_obs"]
N["f1_r_absd_cA"] = SO[S.index("r_absd_cA")]

u = L2["f2_unimodality"]
N["f2_dip"] = u["dip"]; N["f2_dip_p_asym"] = u["dip_p_asymptotic"]; N["f2_dip_p_sim"] = u["dip_p_sim_skewnorm"]
N["f2_silverman_p"] = u["silverman_p_boot_multimodality"]
N["f2_skew"] = u["direction_skewness"]; N["f2_pct_rightward"] = u["pct_rightward"]
mx = L2["f2_mixture"]
N["f2_bic1"] = mx["bic_1"]; N["f2_bic2"] = mx["bic_2"]; N["f2_lrt_p"] = mx["lrt_boot_p"]
N["f2_mix_means"] = mx["means_2"]; N["f2_mix_weights"] = mx["weights_2"]
h = L2["f2_heteroscedasticity"]
N["f2_sd_lowQ"] = h["profile"][0]["sd_direction"]; N["f2_sd_highQ"] = h["profile"][-1]["sd_direction"]
N["f2_permF_p"] = h["p_perm"]; N["f2_logit_p"] = h["logit_rightward"]["p"]
N["f2_logit_or"] = h["logit_rightward"]["or_per_0.5_commit"]
lb = L2["f2_landscape"]
N["f2_kde_integral"] = lb["kde_grid_integral"]
N["f2_n_substantial_basins"] = lb["basin_populations"]["n_substantial_basins_ge10pct"]
N["f2_boot_pct_ge2_basins"] = lb["bootstrap_substantial_basins"]["pct_ge2"]
N["f2_U_atyp"] = lb["U_individuals"]["mean_U_ATYP"]; N["f2_U_typ"] = lb["U_individuals"]["mean_U_TYP"]
N["f2_U_d"] = lb["U_individuals"]["cohen_d"]
N["f2_U_delta"] = lb["U_individuals"]["mean_U_ATYP"] - lb["U_individuals"]["mean_U_TYP"]
N["f2_right_lowQ"] = L2["f2_lowcommit_region"]["pct_rightward_low"]
N["f2_right_highQ"] = L2["f2_lowcommit_region"]["pct_rightward_high"]
N["f2_fisher_p"] = L2["f2_lowcommit_region"]["fisher_p"]
N["f2_task_agreement_right"] = A3["task_agreement"]["rightward"]
N["f2_task_agreement_left"] = A3["task_agreement"]["leftward"]
N["f2_mean_neg_tasks_right"] = A3["task_agreement"]["mean_neg_tasks_rightward"]
N["f2_n_rightward"] = A3["task_agreement"]["n_rightward"]

# collect attractor model metrics
mc = A3["model_comparison"]
N["f3_best_dist"] = mc["best_fit_distance"]
N["f3_max_z"] = mc["adequacy_max_abs_z"]
N["f3_n_below2"] = mc["adequacy_n_stats_z_below_2"]
N["f3_ppost_z"] = mc["postdiction_mean_abs_z"]
N["f3_ppost_max_z"] = mc["postdiction_max_abs_z"]
N["f3_k"] = mc["k_free_parameters"]
N["f3_validation_max_dev"] = A3["validation_max_abs_dev"]
N["f3_obs_partial_r"] = SO[S.index("partial_r_d_cA_given_absd")]
N["f3_obs_r_cAcN"] = SO[S.index("r_cA_cN")]
N["f3_obs_agrR"] = SO[S.index("task_agreement_rightward")]
N["f3_oos"] = {m: mc["oos_holdout"][m] for m in ["M1", "M2", "M2p", "M3", "M4"]}
N["f3_oos_n_test"] = mc["oos_holdout"]["n_test"]
for m in ["M1", "M2", "M2p", "M3", "M4"]:
    r = A3["abc"][m]
    N[f"f3_{m}_max_z"] = r["max_abs_z"]
    N[f"f3_{m}_n_below2"] = r["n_z_below_2"]
    N[f"f3_{m}_pp_partial"] = r["pp_mean"][S.index("partial_r_d_cA_given_absd")]
    N[f"f3_{m}_pp_r_cAcN"] = r["pp_mean"][S.index("r_cA_cN")]
    N[f"f3_{m}_pp_agrR"] = r["pp_mean"][S.index("task_agreement_rightward")]
    N[f"f3_{m}_partial_z"] = r["pp_z"][S.index("partial_r_d_cA_given_absd")]
p4 = A3["abc"]["M4"]
N["f3_M4_pi_low"] = p4["posterior_mean"][2]; N["f3_M4_pi_low_ci"] = A3["individual_indices"]["pi_low_95CI"]
N["f3_M4_kappa"] = p4["posterior_mean"][3]; N["f3_M4_kappa_ci"] = A3["individual_indices"]["kappa_95CI"]
N["f3_M4_rho_bAN"] = p4["posterior_mean"][16]; N["f3_M4_rho_bAN_ci"] = A3["individual_indices"]["rho_bAN_95CI"]
N["f3_M4_sd_logg"] = p4["posterior_mean"][1]
N["f3_recovery"] = [r["n_covered"] for r in A3["synthetic_recovery"]]
N["f3_recovery_mean_covered"] = A3["recovery_summary"]["mean_covered"]
N["f3_recovery_key_cov"] = A3["recovery_summary"]["key_param_coverage_of_3"]
N["f3_recovery_key_mae"] = {kk: float(np.mean([r["key_param_mae"][kk] for r in A3["synthetic_recovery"]]))
                            for kk in ["pi_low", "kappa", "rho_bAN"]}
N["f3_recovery_weak"] = A3["recovery_weak_params"]
N["f3_recovery_selftest"] = A3["recovery_selftest"]
N["f3_M4_skew_z"] = p4["pp_z"][S.index("skew_d")]
N["f3_M4_ppost_max_z"] = p4["ppost_max_abs_z"]

ii = A3["individual_indices"]
N["f4_p_low_atyp"] = ii["p_low_ATYP"]; N["f4_p_low_typ"] = ii["p_low_TYP"]
N["f4_p_low_p"] = ii["perm_p_plow_ATYP_higher"]
N["f4_g_atyp"] = ii["g_ATYP"]; N["f4_g_typ"] = ii["g_TYP"]; N["f4_g_p"] = ii["perm_p_g_ATYP_lower"]
N["f4_p_leftward_atyp"] = ii["p_leftward_ATYP"]; N["f4_p_leftward_typ"] = ii["p_leftward_TYP"]
N["f4_p_leftward_p"] = ii["perm_p_pleftward_ATYP_lower"]
N["f4_cert_atyp"] = ii["certainty_ATYP"]; N["f4_cert_typ"] = ii["certainty_TYP"]
N["f4_cert_p"] = ii["perm_p_certainty_ATYP_lower"]
N["f4_split_half"] = A4["split_half_language_direction"]["r"]
N["f4_spearman_brown"] = A4["split_half_language_direction"]["spearman_brown"]
co = A4["consistency"]
N["f4_rho_g_consistency"] = co["spearman_g"]["rho"]; N["f4_p_g_consistency"] = co["spearman_g"]["p"]
N["f4_rho_ehi_consistency"] = co["spearman_EHI"]["rho"]; N["f4_p_ehi_consistency"] = co["spearman_EHI"]["p"]
N["f4_partial_g"] = co["partial_r_g_given_absd"]; N["f4_partial_ehi"] = co["partial_r_EHI_given_absd"]
N["f4_partial_rho_g"] = co["partial_rho_g_given_absd"]; N["f4_partial_rho_ehi"] = co["partial_rho_EHI_given_absd"]
N["f4_consistency_typ"] = co["mean_consistency_TYP"]; N["f4_consistency_atyp"] = co["mean_consistency_ATYP"]
N["f4_consistency_p"] = co["perm_p_consistency_ATYP_lower"]
N["f4_frac_left_typ"] = co["mean_frac_leftward_TYP"]; N["f4_frac_left_atyp"] = co["mean_frac_leftward_ATYP"]
hv = A4["handedness_vs_attractor"]
N["f4_r_ehi_g"] = hv["r_EHI_g"]; N["f4_r_ehi_b"] = hv["r_EHI_b"]; N["f4_r_ehi_plow"] = hv["r_EHI_plow"]
N["f4_r2_ehi_g"] = hv["r_squared_EHI_g"]; N["f4_pct_var_ehi_g"] = hv["pct_shared_variance_EHI_g"]
N["f4_r_ehi_certainty"] = hv["r_EHI_certainty"]; N["f4_p_ehi_g"] = hv["p_EHI_g"]
N["f4_n_cog_tests"] = len(A4["cognitive_correlates"])
N["f4_n_cog_sig"] = int(sum(1 for r in A4["cognitive_correlates"] if r["q"] < 0.05))
N["f4_cog_sig_desc"] = "; ".join(f"{r['cognitive']} with {r['predictor']} (q={r['q']:.3f})"
                                 for r in A4["cognitive_correlates"] if r["q"] < 0.05)
N["f4_cog_min_q"] = float(min(r["q"] for r in A4["cognitive_correlates"]))
N["f4_cog_sig_names"] = sorted({r["cognitive"] for r in A4["cognitive_correlates"] if r["q"] < 0.05})

# collect clinical screening metrics
res = A5["results"]
N["f5_prevalence"] = A5["prevalence"]
N["f5_gain_C_to_E"] = res["E_taskfree"]["auc"] - res["C_nl_tasks"]["auc"]
for k in ["A_hand", "B_demo_struct", "C_nl_tasks", "E_taskfree", "D0_lang_raw", "D_attractor"]:
    v = res[k]
    N[f"f5_auc_{k}"] = v["auc"]; N[f"f5_ci_{k}"] = v["auc_ci"]
    N[f"f5_sens_{k}"] = v["sens_at_90spec"]; N[f"f5_brier_{k}"] = v["brier"]
    N[f"f5_calslope_{k}"] = v["calibration_slope"]
    N[f"f5_auc_rep_mean_{k}"] = v["per_repeat"]["auc"]["mean"]
    N[f"f5_auc_rep_sd_{k}"] = v["per_repeat"]["auc"]["sd"]
pt = A5["auc_paired_bootstrap_tests"]
N["f5_p_A_vs_B"] = pt["A_hand_vs_B_demo_struct"]["boot_p_two_sided"]
N["f5_p_B_vs_C"] = pt["B_demo_struct_vs_C_nl_tasks"]["boot_p_two_sided"]
N["f5_p_B_vs_E"] = pt["B_demo_struct_vs_E_taskfree"]["boot_p_two_sided"]
N["f5_p_C_vs_E"] = pt["C_nl_tasks_vs_E_taskfree"]["boot_p_two_sided"]
N["f5_p_A_vs_C"] = pt["A_hand_vs_C_nl_tasks"]["boot_p_two_sided"]
N["f5_p_A_vs_E"] = pt["A_hand_vs_E_taskfree"]["boot_p_two_sided"]
N["f5_p_A_vs_D0"] = pt["A_hand_vs_D0_lang_raw"]["boot_p_two_sided"]
N["f5_p_E_vs_D0"] = pt["E_taskfree_vs_D0_lang_raw"]["boot_p_two_sided"]
N["f5_p_E_vs_D"] = pt["E_taskfree_vs_D_attractor"]["boot_p_two_sided"]
N["f5_p_C_vs_D"] = pt["C_nl_tasks_vs_D_attractor"]["boot_p_two_sided"]
N["f5_p_A_vs_D"] = pt["A_hand_vs_D_attractor"]["boot_p_two_sided"]
N["f5_gain_A_to_B"] = res["B_demo_struct"]["auc"] - res["A_hand"]["auc"]
N["f5_gain_B_to_C"] = res["C_nl_tasks"]["auc"] - res["B_demo_struct"]["auc"]
N["f5_gain_B_to_E"] = res["E_taskfree"]["auc"] - res["B_demo_struct"]["auc"]
tr = A5["triage"]["E_taskfree"]
N["f5_triageE_t10_refer"] = tr[0]["refer_rate"]; N["f5_triageE_t10_sens"] = tr[0]["sensitivity"]
N["f5_triageE_t10_misses"] = tr[0]["misses"]
ta = A5["triage"]["A_hand"]
N["f5_triageA_t10_refer"] = ta[0]["refer_rate"]; N["f5_triageA_t10_sens"] = ta[0]["sensitivity"]
N["f5_triageA_t10_misses"] = ta[0]["misses"]
cf = A5["conformal"]
N["f5_conformal90_E_coverage"] = cf["E_taskfree_90"]["coverage"]
N["f5_conformal90_E_both"] = cf["E_taskfree_90"]["pct_both"]
N["f5_conformal95_E_coverage"] = cf["E_taskfree_95"]["coverage"]
N["f5_conformal90_D_coverage"] = cf["D_attractor_90"]["coverage"]
N["f5_conformal95_D_coverage"] = cf["D_attractor_95"]["coverage"]
nl = A5["language_free_indices"]
N["f5_pnl_atyp"] = nl["p_low_nl_ATYP"]; N["f5_pnl_typ"] = nl["p_low_nl_TYP"]
N["f5_pnl_p"] = nl["perm_p_pnl_ATYP_higher"]
N["f5_gnl_atyp"] = nl["g_nl_ATYP"]; N["f5_gnl_typ"] = nl["g_nl_TYP"]
N["f5_certnl_atyp"] = nl["certainty_nl_ATYP"]; N["f5_certnl_typ"] = nl["certainty_nl_TYP"]
N["f5_leakage_disclosure_E"] = res["E_taskfree"]["feature_leakage_audit"]

with open(ROOT / "outputs" / "manuscript_numbers.json", "w") as fh:
    # write consolidated manuscript numbers
    json.dump(N, fh, indent=1)
print("numbers consolidated:", len(N), "keys")
for k in ["f1_r_att_num", "f2_dip_p_sim", "f2_U_delta", "f3_validation_max_dev", "f4_p_low_atyp",
          "f4_consistency_atyp", "f4_r2_ehi_g", "f5_auc_E_taskfree", "f5_auc_D0_lang_raw", "f5_auc_D_attractor"]:
    print(" ", k, "=", N[k])
