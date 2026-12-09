#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT.parent / "data"
OUT = ROOT / "outputs"
MPP = ROOT.parent / "kaggle" / "bilgin-stup-data" / "id_mapping_2020_2025.csv"

if not BASE.exists():
    raise SystemExit("raw sources not found relative to the package; skipping exploration")

d20 = pd.read_csv(BASE / "287_Labache_2020_eLife.txt", sep="\t")
d25 = pd.read_csv(BASE / "Labache_2025_IndLat" / "Data" / "BIL&GIN_287participants_ALANsLUCA_TaskRest.txt", sep=",")
mp = pd.read_csv(MPP)

rep = {}
rep["n_2020"] = int(len(d20))
rep["n_2025"] = int(len(d25))
rep["n_mapping"] = int(len(mp))
rep["cols_2020"] = list(d20.columns)
rep["cols_2025"] = list(d25.columns)

# check id overlap across datasets
ids20 = set(d20["ID"].astype(str))
ids25 = set(d25["Participant"].astype(str))
map_ok = set(mp["ID_2020"].astype(str)) == ids20 and set(mp["Participant_2025"].astype(str)) == ids25
rep["mapping_consistent"] = bool(map_ok)
a = pd.to_numeric(d20.set_index(d20["ID"].astype(str))["Age"], errors="coerce")
b = pd.to_numeric(mp.set_index(mp["ID_2020"].astype(str))["Age"], errors="coerce")
common = a.index.intersection(b.index)
a2, b2 = a.loc[common].astype(float), b.loc[common].astype(float)
rep["age_max_abs_diff"] = float(np.nanmax(np.abs(a2.to_numpy() - b2.to_numpy())))
rep["age_n_mismatch_gt1y"] = int((np.abs(a2.to_numpy() - b2.to_numpy()) > 1.0).sum())

for c in ["MP", "Sex", "Class_HFLI_PROD_Mazoyer2014", "Classif_MMHC", "Classif_MMHC_2categories",
          "DISSOCIATIONS_2categories", "Group_SVM_LeftHemisphere_Zago2017", "Group_SVM_RightHemisphere_Zago2017"]:
    rep[f"2020_{c}"] = d20[c].value_counts(dropna=False).to_dict()
for c in ["Gender", "Manual_Preference", "MainFUN", "Lateralization_binary"]:
    rep[f"2025_{c}"] = d25[c].value_counts(dropna=False).to_dict()

# verify sign conventions
probes = {
    "sentCORE_PROD_Asym(R-L, expect neg for left-dominant language)": d20["sentCORE_PROD_Asym"],
    "sentHUBS_PROD_Asym(R-L, expect neg)": d20["sentHUBS_PROD_Asym"],
    "ALANs_LBJ_TemporoFrontal_Asym(right-dominant attention)": d25["ALANs_LBJ_weighted_BOLD_TemporoFrontal_Asym"],
    "ALANs_LBJ_ParietoFrontal_Asym": d25["ALANs_LBJ_weighted_BOLD_ParietoFrontal_Asym"],
    "ALANs_LBJ_VISU_Asym": d25["ALANs_LBJ_weighted_BOLD_VISU_Asym"],
    "LUCA_Calc_FrontoIntraParietal_Asym(left-dominant calculation)": d25["LUCA_Calc_weighted_BOLD_FrontoIntraParietal_Asym"],
    "LUCA_Comp_FrontoIntraParietal_Asym": d25["LUCA_Comp_weighted_BOLD_FrontoIntraParietal_Asym"],
    "LUCA_Comp_HandMotorResponse_Asym(right motor for right hand?)": d25["LUCA_Comp_weighted_BOLD_HandMotorResponse_Asym"],
}
signs = {}
for k, col in probes.items():
    v = pd.to_numeric(col, errors="coerce")
    signs[k] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)),
                "pct_positive": float((v > 0).mean()), "pct_negative": float((v < 0).mean()),
                "n_nan": int(v.isna().sum())}
rep["sign_probes"] = signs

m = d25.set_index("Participant")
mp_rev = mp.set_index("Participant_2025")
d25_idx = d25.assign(ID2020=mp_rev.loc[d25.Participant, "ID_2020"].values).set_index("ID2020")
lab = pd.DataFrame({
    "mmhc3": d20.set_index(d20.ID.astype(str))["Classif_MMHC"],
    "mmhc2": d20.set_index(d20.ID.astype(str))["Classif_MMHC_2categories"],
    "latbin25": d25_idx["Lateralization_binary"],
})
ct = pd.crosstab(lab.mmhc3, lab.latbin25)
rep["mmhc3_vs_latbin25"] = ct.to_dict()
ct2 = pd.crosstab(lab.mmhc2, lab.latbin25)
rep["mmhc2_vs_latbin25"] = ct2.to_dict()

ct3 = pd.crosstab(d20["Classif_MMHC_2categories"], d20["Class_HFLI_PROD_Mazoyer2014"])
rep["mmhc2_vs_gmm"] = ct3.to_dict()
ct4 = pd.crosstab(d20["Classif_MMHC_2categories"], d20["DISSOCIATIONS_2categories"])
rep["mmhc2_vs_dissoc"] = ct4.to_dict()

hp = pd.crosstab(d20.set_index(d20.ID.astype(str))["MP"], d25_idx["Manual_Preference"])
rep["MP_vs_ManualPreference"] = hp.to_dict()

key20 = ["ES", "Age", "Sex", "EducLevel", "sentCORE_PROD_Asym", "sentCORE_LISN_Asym", "sentCORE_READ_Asym",
         "sentHUBS_PROD_Asym", "sentHUBS_LISN_Asym", "sentHUBS_READ_Asym",
         "GMasym", "WMasym", "CCvol", "residuals_CCvol", "zTransform_Rs_mIHHC", "Rs_DC_Asymmetry",
         "PC1_SPA", "PC2_PHONO", "PC3_MEM", "PC4_VERB", "Residuals_MRT", "Residuals_ravenIQ"]
miss = {c: int(d20[c].isna().sum()) for c in key20}
miss25 = {c: int(d25[c].isna().sum()) for c in d25.columns if c not in ["Participant"]}
rep["missing_2020_key"] = miss
rep["missing_2025_total"] = sum(miss25.values())
rep["ES_range"] = [float(d20.ES.min()), float(d20.ES.max())]
rep["ES_hist"] = np.histogram(d20.ES.dropna(), bins=12)[0].tolist()
rep["ES_mean"], rep["ES_sd"] = float(d20.ES.mean()), float(d20.ES.std(ddof=1))

# save exploration summary
with open(f"{OUT}/00_explore.json", "w") as f:
    json.dump(rep, f, indent=1, default=str)

print("n2020=%d n2025=%d mapping_ok=%s age_maxdiff=%.4f" % (rep["n_2020"], rep["n_2025"], rep["mapping_consistent"], rep["age_max_abs_diff"]))
print("\n-- sign probes (mean / pct_pos / pct_neg) --")
for k, v in signs.items():
    print(f"{k[:70]:70s} {v['mean']:+.4f}  {v['pct_positive']:.2f}/{v['pct_negative']:.2f}")
print("\n-- mmhc3 vs latbin25 --"); print(ct)
print("\n-- mmhc2 vs latbin25 --"); print(ct2)
print("\n-- MP vs Manual_Preference --"); print(hp)
print("\n-- mmhc2 vs GMM --"); print(ct3)
print("\n-- mmhc2 vs DISSOCIATIONS --"); print(ct4)
print("\nmissing 2020 key:", {k: v for k, v in miss.items() if v > 0})
print("missing 2025 total:", rep["missing_2025_total"])
print("ES range/mean/sd:", rep["ES_range"], rep["ES_mean"], rep["ES_sd"])
