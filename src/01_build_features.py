#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(20261127)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# locate raw input datasets
def find_raw():
    cands = {
        "d20": [ROOT.parent / "data" / "287_Labache_2020_eLife.txt",
                ROOT / "data_raw" / "287_Labache_2020_eLife.txt"],
        "d25": [ROOT.parent / "data" / "Labache_2025_IndLat" / "Data" / "BIL&GIN_287participants_ALANsLUCA_TaskRest.txt",
                ROOT / "data_raw" / "BIL&GIN_287participants_ALANsLUCA_TaskRest.txt"],
        "mp": [ROOT.parent / "kaggle" / "bilgin-stup-data" / "id_mapping_2020_2025.csv",
               ROOT / "data_raw" / "id_mapping_2020_2025.csv"],
    }
    out = {}
    for k, lst in cands.items():
        for p in lst:
            if p.exists():
                out[k] = p
                break
    return out


lang_map = {
    "LANG_SENTCORE_PROD": "sentCORE_PROD_Asym", "LANG_SENTCORE_LISN": "sentCORE_LISN_Asym",
    "LANG_SENTCORE_READ": "sentCORE_READ_Asym", "LANG_SENTHUBS_PROD": "sentHUBS_PROD_Asym",
    "LANG_SENTHUBS_LISN": "sentHUBS_LISN_Asym", "LANG_SENTHUBS_READ": "sentHUBS_READ_Asym",
}
att_map = {
    "ATT_PF": "ALANs_LBJ_weighted_BOLD_ParietoFrontal_Asym",
    "ATT_PM": "ALANs_LBJ_weighted_BOLD_PosteriorMedial_Asym",
    "ATT_SM": "ALANs_LBJ_weighted_BOLD_SomatoMotor_Asym",
    "ATT_TF": "ALANs_LBJ_weighted_BOLD_TemporoFrontal_Asym",
    "ATT_VI": "ALANs_LBJ_weighted_BOLD_VISU_Asym",
}
num_map = {
    "NUM_CALC_FIP": "LUCA_Calc_weighted_BOLD_FrontoIntraParietal_Asym",
    "NUM_CALC_VM": "LUCA_Calc_weighted_BOLD_VisuoMotor_Asym",
    "NUM_CALC_SC": "LUCA_Calc_weighted_BOLD_SubCortical_Asym",
    "NUM_COMP_FIP": "LUCA_Comp_weighted_BOLD_FrontoIntraParietal_Asym",
    "NUM_COMP_HMR": "LUCA_Comp_weighted_BOLD_HandMotorResponse_Asym",
    "NUM_COMP_MP": "LUCA_Comp_weighted_BOLD_MedioParietal_Asym",
}
lang_items = list(lang_map)
att_items = list(att_map)
num_items = list(num_map)

DERIVED_DOC = {
    "DER_lang_direction": "mean of the 6 language asymmetries (+ = leftward)",
    "DER_lang_commit": "|DER_lang_direction|",
    "DER_att_commit": "mean of the 5 attention canonical-oriented asymmetries",
    "DER_num_commit": "mean of the 6 numerical canonical-oriented asymmetries",
    "DER_commit_general": "mean of the three domain commitments",
    "DER_lang_frac_leftward": "fraction of the 6 language task asymmetries that are leftward (positive)",
    "DER_lang_sign_consistency": "fraction of the 6 language task asymmetries whose sign matches the sign of the participant's own composite DER_lang_direction (cross-task sign agreement; 1 = every task agrees with the composite)",
}


# compute derived lateralization features
def add_derived(f):
    f["DER_lang_direction"] = f[lang_items].mean(axis=1)
    f["DER_lang_commit"] = f[lang_items].mean(axis=1).abs()
    f["DER_att_commit"] = f[att_items].mean(axis=1)
    f["DER_num_commit"] = f[num_items].mean(axis=1)
    f["DER_commit_general"] = pd.concat([f.DER_lang_commit, f.DER_att_commit, f.DER_num_commit], axis=1).mean(axis=1)
    f["DER_lang_frac_leftward"] = (np.sign(f[lang_items]) > 0).sum(axis=1) / len(lang_items)
    sgn = np.sign(f["DER_lang_direction"].to_numpy())[:, None]
    agree = (np.sign(f[lang_items].to_numpy()) == sgn).sum(axis=1) / len(lang_items)
    f["DER_lang_sign_consistency"] = agree
    return f


raw = find_raw()
if all(k in raw for k in ("d20", "d25", "mp")):
    BASE20, BASE25, MPP = raw["d20"], raw["d25"], raw["mp"]
    d20 = pd.read_csv(BASE20, sep="\t", decimal=",")
    d25 = pd.read_csv(BASE25, sep=",")
    mp = pd.read_csv(MPP)

    assert len(d20) == 287 and len(d25) == 287 and len(mp) == 287
    d25 = d25.merge(mp, left_on="Participant", right_on="Participant_2025", validate="1:1")
    d25 = d25.merge(d20, left_on="ID_2020", right_on="ID", validate="1:1", suffixes=("_25", "_20"))

    f = pd.DataFrame()
    f["id"] = d25["Participant"]
    f["id_2020"] = d25["ID_2020"]

    for new, old in lang_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")
    for new, old in att_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")
    for new, old in num_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")

    sec_map = {
        "ATT_PF_STR": "ALANs_strength_ParietoFrontal_Asym", "ATT_PM_STR": "ALANs_strength_PosteriorMedial_Asym",
        "ATT_SM_STR": "ALANs_strength_SomatoMotor_Asym", "ATT_TF_STR": "ALANs_strength_TemporoFrontal_Asym",
        "ATT_VI_STR": "ALANs_strength_VISU_Asym",
        "NUM_CALC_FIP_STR": "LUCA_Calc_strength_FrontoIntraParietal_Asym",
        "NUM_CALC_VM_STR": "LUCA_Calc_strength_VisuoMotor_Asym",
        "NUM_CALC_SC_STR": "LUCA_Calc_strength_SubCortical_Asym",
        "NUM_COMP_FIP_STR": "LUCA_Comp_strength_FrontoIntraParietal_Asym",
        "NUM_COMP_HMR_STR": "LUCA_Comp_strength_HandMotorResponse_Asym",
        "NUM_COMP_MP_STR": "LUCA_Comp_strength_MedioParietal_Asym",
    }
    for new, old in sec_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")

    sum_map = {
        "ATT_PF_SUM": "ALANs_strength_ParietoFrontal_Sum", "ATT_PM_SUM": "ALANs_strength_PosteriorMedial_Sum",
        "ATT_SM_SUM": "ALANs_strength_SomatoMotor_Sum", "ATT_TF_SUM": "ALANs_strength_TemporoFrontal_Sum",
        "ATT_VI_SUM": "ALANs_strength_VISU_Sum",
        "NUM_CALC_FIP_SUM": "LUCA_Calc_strength_FrontoIntraParietal_Sum",
        "NUM_CALC_VM_SUM": "LUCA_Calc_strength_VisuoMotor_Sum",
        "NUM_CALC_SC_SUM": "LUCA_Calc_strength_SubCortical_Sum",
        "NUM_COMP_FIP_SUM": "LUCA_Comp_strength_FrontoIntraParietal_Sum",
        "NUM_COMP_HMR_SUM": "LUCA_Comp_strength_HandMotorResponse_Sum",
        "NUM_COMP_MP_SUM": "LUCA_Comp_strength_MedioParietal_Sum",
    }
    for new, old in sum_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")

    rest_map = {
        "IHHIC_ATT_PF": "ALANs_IHHIC_ParietoFrontal", "IHHIC_ATT_PM": "ALANs_IHHIC_PosteriorMedial",
        "IHHIC_ATT_SM": "ALANs_IHHIC_SomatoMotor", "IHHIC_ATT_TF": "ALANs_IHHIC_TemporoFrontal",
        "IHHIC_ATT_VI": "ALANs_IHHIC_VISU",
        "IHHIC_NUM_CALC_FIP": "LUCA_Calc_IHHIC_FrontoIntraParietal", "IHHIC_NUM_CALC_VM": "LUCA_Calc_IHHIC_VisuoMotor",
        "IHHIC_NUM_CALC_SC": "LUCA_Calc_IHHIC_SubCortical",
        "IHHIC_NUM_COMP_FIP": "LUCA_Comp_IHHIC_FrontoIntraParietal", "IHHIC_NUM_COMP_HMR": "LUCA_Comp_IHHIC_HandMotorResponse",
        "IHHIC_NUM_COMP_MP": "LUCA_Comp_IHHIC_MedioParietal",
        "IHHIC_LANG": "zTransform_Rs_mIHHC",
        "DC_ASYM_LANG": "Rs_DC_Asymmetry",
    }
    for new, old in rest_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")

    f["GM_ASYM"] = pd.to_numeric(d25["GMasym"], errors="coerce")
    f["WM_ASYM"] = pd.to_numeric(d25["WMasym"], errors="coerce")
    f["CCVOL"] = pd.to_numeric(d25["CCvol"], errors="coerce")
    f["CCVOL_RES"] = pd.to_numeric(d25["residuals_CCvol"], errors="coerce")
    f["ITV"] = pd.to_numeric(d25["ITV"], errors="coerce")

    f["EHI"] = pd.to_numeric(d25["ES"], errors="coerce")
    f["MP"] = d25["MP"]
    f["MAN_PREF"] = d25["Manual_Preference"]
    f["MAINFUN"] = d25["MainFUN"]
    f["SEX"] = d25["Sex"]
    f["GENDER"] = d25["Gender"]
    f["AGE"] = pd.to_numeric(d25["Age_years"], errors="coerce")
    f["EDUC"] = pd.to_numeric(d25["EducLevel"], errors="coerce")

    cog_map = {"COG_SPA": "PC1_SPA", "COG_PHONO": "PC2_PHONO", "COG_MEM": "PC3_MEM", "COG_VERB": "PC4_VERB",
               "COG_MRT": "Residuals_MRT", "COG_RAVEN": "Residuals_ravenIQ", "COG_RSTE": "Residuals_RSTE",
               "COG_LSTE": "Residuals_LSTE", "COG_VOC": "Residuals_voc", "COG_GEN": "Residuals_gen",
               "COG_REY": "Residuals_rey", "COG_PSM": "Residuals_PSM", "COG_RHYM": "Residuals_rhym",
               "COG_CORSI": "Residuals_corsiE", "COG_MAZE": "Residuals_maze"}
    for new, old in cog_map.items():
        f[new] = pd.to_numeric(d25[old], errors="coerce")

    f["LABEL_MMHC3"] = d25["Classif_MMHC"]
    f["LABEL_MMHC2"] = d25["Classif_MMHC_2categories"]
    f["LABEL_GMM"] = d25["Class_HFLI_PROD_Mazoyer2014"]
    f["LABEL_DISSOC"] = d25["DISSOCIATIONS_2categories"]
    f["LABEL_LATBIN25"] = d25["Lateralization_binary"]
    f["LABEL_SVM_L"] = d25["Group_SVM_LeftHemisphere_Zago2017"]
    f["LABEL_SVM_R"] = d25["Group_SVM_RightHemisphere_Zago2017"]

    f = add_derived(f)
    sources = {
        "file_2020": {"path": str(BASE20), "sha256": sha256(BASE20),
                      "citation": "Labache et al. 2020, eLife 9:e58722", "decimal": ","},
        "file_2025": {"path": str(BASE25), "sha256": sha256(BASE25),
                      "citation": "Labache, Hesling & Zago 2025, BioRxiv 2025.11.23.690045", "decimal": "."},
        "id_mapping": {"path": str(MPP), "sha256": sha256(MPP)},
    }
    mode = "full rebuild from raw sources"
else:
    shipped_csv = ROOT / "data" / "features.csv"
    f = pd.read_csv(shipped_csv)
    f = add_derived(f)
    sources = {
        "features_csv": {
            "path": "data/features.csv",
            "sha256": sha256(shipped_csv),
            "citations": [
                "Mazoyer et al. 2016, NeuroImage 124:1225-1231",
                "Labache et al. 2020, eLife 9:e58722",
                "Labache, Hesling & Zago 2025, BioRxiv 2025.11.23.690045",
            ],
        },
        "note": "Harmonized feature table derived from public BIL&GIN 2020 and 2025 releases; derived columns verified in place from shipped item columns.",
    }
    mode = "in-place refresh from shipped features.csv"

qc = {}
qc["n_rows"] = int(len(f))
lab3 = f.groupby("LABEL_MMHC3")[lang_items].mean().loc[["TYP_STRONG", "TYP_MILD", "ATYP"]]
qc["lang_groupmean_order_ok"] = bool((lab3.loc["TYP_STRONG"] > lab3.loc["TYP_MILD"]).all()
                                     and (lab3.loc["TYP_MILD"] > lab3.loc["ATYP"]).all())
gm25 = f.groupby("LABEL_LATBIN25")[att_items + num_items].mean()
qc["att_num_typ_gt_atyp_all"] = bool((gm25.loc["TYP"] > gm25.loc["ATYP"]).all())
qc["label_mmhc2_counts"] = f.LABEL_MMHC2.value_counts().to_dict()
qc["label_mmhc3_counts"] = f.LABEL_MMHC3.value_counts().to_dict()
qc["sign_consistency_by_group"] = {
    grp: {"mean_sign_consistency": float(g.DER_lang_sign_consistency.mean()),
          "mean_frac_leftward": float(g.DER_lang_frac_leftward.mean())}
    for grp, g in f.groupby("LABEL_MMHC2")}
qc["sign_consistency_bounds_ok"] = bool(
    (f.DER_lang_sign_consistency.dropna() >= 0).all() and (f.DER_lang_sign_consistency.dropna() <= 1).all())
qc["missing"] = {k: int(v) for k, v in f.isna().sum().items() if v > 0}
qc["n_complete_lang"] = int(f[lang_items].notna().all(axis=1).sum())
qc["n_complete_all_asym"] = int(f[lang_items + att_items + num_items].notna().all(axis=1).sum())
qc["age_range"] = [float(f.AGE.min()), float(f.AGE.max())]
qc["n_female"] = int((f.SEX == "F").sum())

f.to_csv(ROOT / "data" / "features.csv", index=False)

codebook = {
    "sources": sources,
    "conventions": {
        "LANG_*": "positive = leftward canonical language dominance (empirically verified vs MMHC/GMM labels)",
        "ATT_*_ASYM/NUM_*_ASYM": "positive = toward the network's atlas-canonical hemisphere (atlas: ALANs 2024, LUCA 2025); 0 = bilateral; negative = reversed",
        "GM_ASYM/WM_ASYM/DC_ASYM_LANG": "left minus right (as documented in 2020 ReadMe)",
        "IHHIC_*": "interhemispheric homotopic intrinsic connectivity (Fisher-z for IHHIC_LANG)",
        "EHI": "Edinburgh laterality score -100..+100 (+ right-handed)",
        "ITV": "intracranial volume in mm^3 (raw; divide by 1000 for cm^3)",
    },
    "groups": {"LANG": sorted(lang_items), "ATT": sorted(att_items), "NUM": sorted(num_items),
              "STR": sorted([c for c in f.columns if c.endswith("_STR")]),
              "SUM": sorted([c for c in f.columns if c.endswith("_SUM")]),
              "COG": sorted([c for c in f.columns if c.startswith("COG_")]),
              "LABELS": ["LABEL_MMHC3", "LABEL_MMHC2", "LABEL_GMM",
                         "LABEL_DISSOC", "LABEL_LATBIN25", "LABEL_SVM_L", "LABEL_SVM_R"]},
    "derived": DERIVED_DOC,
}
with open(ROOT / "data" / "features_codebook.json", "w") as fh:
    # write codebook and qc outputs
    json.dump(codebook, fh, indent=1)
with open(ROOT / "outputs" / "01_build.json", "w") as fh:
    json.dump({"mode": mode, "qc": qc, "codebook_groups": codebook["groups"]}, fh, indent=1, default=str)

print("mode:", mode)
print("rows:", qc["n_rows"])
print("lang order ok (TYP_STRONG>TYP_MILD>ATYP):", qc["lang_groupmean_order_ok"])
print("att/num TYP>ATYP on every network:", qc["att_num_typ_gt_atyp_all"])
print("sign consistency by group:", qc["sign_consistency_by_group"])
print("complete cases lang / all-asym:", qc["n_complete_lang"], qc["n_complete_all_asym"])
print("label counts:", qc["label_mmhc2_counts"])
