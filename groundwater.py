"""
Aquagar-AI - real groundwater-quality data (CGWB, India, 2019-2024).

Loads the six Central Ground Water Board station tables in data/cgwb/, puts every year
into one schema, and adds the drinking-water verdict under IS 10500:2012 and a
Water Quality Index (WQI) for every sample.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "cgwb")

# ---------------------------------------------------------------------------
# Drinking-water limits, IS 10500:2012 (Bureau of Indian Standards).
# acceptable = "requirement (acceptable limit)"
# permissible = "permissible limit in the absence of an alternate source"
# (None = "no relaxation": the acceptable limit is also the permissible one)
# ---------------------------------------------------------------------------
LIMITS = {
    "pH":  {"label": "pH", "unit": "", "acceptable": (6.5, 8.5), "permissible": (6.5, 8.5),
            "ref": "IS 10500 Table 1 (vi): 6.5-8.5, no relaxation",
            "health": "Outside 6.5-8.5 water tastes bitter or soapy and corrodes pipes, which can release metals."},
    "TDS": {"label": "Total dissolved solids", "unit": "mg/L", "acceptable": 500, "permissible": 2000,
            "ref": "IS 10500 Table 1 (viii)", "health": "Salty taste; very high TDS strains kidneys and harms crops."},
    "TH":  {"label": "Total hardness (as CaCO3)", "unit": "mg/L", "acceptable": 200, "permissible": 600,
            "ref": "IS 10500 Table 2 (xxi)", "health": "Scale in pipes and kettles; soap does not lather."},
    "Cl":  {"label": "Chloride", "unit": "mg/L", "acceptable": 250, "permissible": 1000,
            "ref": "IS 10500 Table 2 (viii)", "health": "Salty taste; sign of saline intrusion or sewage."},
    "F":   {"label": "Fluoride", "unit": "mg/L", "acceptable": 1.0, "permissible": 1.5,
            "ref": "IS 10500 Table 2 (x)", "health": "Long-term intake above 1.5 mg/L causes dental and skeletal fluorosis."},
    "NO3": {"label": "Nitrate", "unit": "mg/L", "acceptable": 45, "permissible": 45,
            "ref": "IS 10500 Table 2 (xvi), no relaxation",
            "health": "Blue-baby syndrome (methaemoglobinaemia) in infants; sign of fertiliser or sewage."},
    "SO4": {"label": "Sulphate", "unit": "mg/L", "acceptable": 200, "permissible": 400,
            "ref": "IS 10500 Table 2 (xx)", "health": "Laxative effect and bitter taste."},
    "Ca":  {"label": "Calcium", "unit": "mg/L", "acceptable": 75, "permissible": 200,
            "ref": "IS 10500 Table 2 (vi)", "health": "Hardness and scaling."},
    "Mg":  {"label": "Magnesium", "unit": "mg/L", "acceptable": 30, "permissible": 100,
            "ref": "IS 10500 Table 2 (xiv)", "health": "Hardness; laxative at high levels."},
    "Fe":  {"label": "Iron", "unit": "mg/L", "acceptable": 0.3, "permissible": 0.3,
            "ref": "IS 10500 Table 2 (xii), no relaxation", "health": "Metallic taste, brown stains, bacterial growth in pipes."},
    "As":  {"label": "Arsenic", "unit": "ppb", "acceptable": 10, "permissible": 10,
            "ref": "IS 10500 Table 3 (x) as amended, 0.01 mg/L", "health": "Skin lesions and cancers with long-term intake."},
    "U":   {"label": "Uranium", "unit": "ppb", "acceptable": 30, "permissible": 30,
            "ref": "IS 10500 Amendment 2 (2018), 0.03 mg/L", "health": "Kidney damage with long-term intake."},
    "Turbidity": {"label": "Turbidity", "unit": "NTU", "acceptable": 1, "permissible": 5,
                  "ref": "IS 10500 Table 1 (vii)", "health": "Cloudy water can hide germs and shield them from disinfection."},
}
LAB_PARAMS = ["pH", "TDS", "TH", "Cl", "F", "NO3", "SO4", "Ca", "Mg", "Fe", "As", "U"]

# Pollution families used for the "main concern" of a sample
FAMILY = {"TDS": "Salinity", "Cl": "Salinity", "SO4": "Salinity", "F": "Fluoride (geogenic)",
          "NO3": "Nitrate (fertiliser / sewage)", "TH": "Hardness", "Ca": "Hardness", "Mg": "Hardness",
          "pH": "pH imbalance", "Fe": "Heavy metals / radionuclides", "As": "Heavy metals / radionuclides",
          "U": "Heavy metals / radionuclides", "Turbidity": "Turbidity"}

# Weighted-arithmetic WQI (Brown et al. 1972; Tiwari & Mishra 1985), BIS acceptable limits as standards
WQI_STD = {"pH": 8.5, "TDS": 500, "TH": 200, "Cl": 250, "F": 1.0, "NO3": 45, "SO4": 200, "Ca": 75, "Mg": 30}
WQI_CLASSES = [(50, "Excellent"), (100, "Good"), (200, "Poor"), (300, "Very poor"), (np.inf, "Unsuitable")]
WQI_ORDER = [c for _, c in WQI_CLASSES]
WQI_COLOURS = {"Excellent": "#1f9d6b", "Good": "#5bb85d", "Poor": "#e0a800", "Very poor": "#e07a1f", "Unsuitable": "#d64545"}

# column name patterns -> standard name (matched on the lower-case, whitespace-normalised header)
_COLS = [
    (r"^(state|state/ ut)$", "state"), (r"^district$", "district"),
    (r"^(block|taluka|block/ taluka)$", "block"),
    (r"^(village|site|location|station name/ location)$", "location"),
    (r"^latitude", "lat"), (r"^longitude", "lon"), (r"^year$", "year"), (r"^season$", "season"),
    (r"^ph$", "pH"), (r"^ec\b", "EC"), (r"^tds\b", "TDS"), (r"^cl\b", "Cl"), (r"^f\b(?! *e)", "F"),
    (r"^f \(mg/l\)$", "F"), (r"^so4\b", "SO4"), (r"^no3\b", "NO3"), (r"^(th|total hardness)\b", "TH"),
    (r"^ca\b", "Ca"), (r"^mg\b(?!/)", "Mg"), (r"^mg \(mg/l\)$", "Mg"), (r"^na\b", "Na"), (r"^k\b", "K"),
    (r"^hco3\b", "HCO3"), (r"^fe\b", "Fe"), (r"^as\b", "As"), (r"^u\b|^u\(ppb\)|^u_ppb_", "U"),
]


def _std_name(col: str) -> str | None:
    c = re.sub(r"\s+", " ", col.replace("﻿", "")).strip().lower()
    for pat, name in _COLS:
        if re.search(pat, c):
            return name
    return None


def _num(s: pd.Series) -> pd.Series:
    """CGWB cells hold numbers, 'BDL', '<0.1', '-', 'ND'... -> float.
    Below detection limit -> 0 ('<x' -> x/2); blanks and dashes -> NaN."""
    def conv(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v)
        t = str(v).strip().replace(",", "")
        if t == "" or t in {"-", "--", "NA", "N.A.", "nan"}:
            return np.nan
        if t.upper() in {"BDL", "ND", "NIL", "TRACE"}:
            return 0.0
        if t.startswith("<"):
            try:
                return float(t[1:]) / 2
            except ValueError:
                return 0.0
        m = re.match(r"^-?\d+(\.\d+)?", t)
        return float(m.group(0)) if m else np.nan
    return s.map(conv).astype(float)


def _title(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    return t.str.replace(r"(\w)'S\b", r"\1's", regex=True).replace({"Nan": np.nan})


STATE_FIX = {"A&N Islands": "Andaman & Nicobar Islands", "Andaman And Nicobar Islands": "Andaman & Nicobar Islands",
             "Andaman & Nicobar": "Andaman & Nicobar Islands", "Dadra And Nagar Haveli": "Dadra & Nagar Haveli",
             "Jammu And Kashmir": "Jammu & Kashmir", "Orissa": "Odisha", "Pondicherry": "Puducherry",
             "Chhatisgarh": "Chhattisgarh", "Telengana": "Telangana", "Uttaranchal": "Uttarakhand",
             "Dadra & Nagar Haveli And Daman & Diu": "Dadra & Nagar Haveli", "Daman & Diu": "Dadra & Nagar Haveli",
             "Dadra And Nagar Haveli And Daman And Diu": "Dadra & Nagar Haveli", "Delhi": "Delhi",
             "Nct Of Delhi": "Delhi", "Tamilnadu": "Tamil Nadu", ")Bihar": "Bihar", "A.P.": "Andhra Pradesh",
             "Chandigarh Ut": "Chandigarh", "Dadra And Nagar": "Dadra & Nagar Haveli",
             "Dadra And Nagar Hav": "Dadra & Nagar Haveli", "Diu": "Dadra & Nagar Haveli",
             "Himanchal Pradesh": "Himachal Pradesh", "Hp": "Himachal Pradesh", "J&K": "Jammu & Kashmir",
             "M P": "Madhya Pradesh", "Mp": "Madhya Pradesh", "New Delhi": "Delhi", "U P": "Uttar Pradesh",
             "U.P": "Uttar Pradesh", "Up": "Uttar Pradesh", "Ut Of Puducherry": "Puducherry",
             "Uttrakhand": "Uttarakhand", "Wb": "West Bengal", "Daman And Diu": "Dadra & Nagar Haveli"}

NUMERIC = ["pH", "EC", "TDS", "Cl", "F", "SO4", "NO3", "TH", "Ca", "Mg", "Na", "K", "HCO3", "Fe", "As", "U"]


def load_raw() -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "all_india_long_*_coords_fixed.csv"))):
        d = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
        ren, seen = {}, set()
        for c in d.columns:
            n = _std_name(c)
            if n and n not in seen:
                ren[c] = n
                seen.add(n)
        d = d[list(ren)].rename(columns=ren)
        d["source_file"] = os.path.basename(path)
        d["file_year"] = int(re.search(r"(\d{4})", os.path.basename(path)).group(1))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for c in NUMERIC:
        df[c] = _num(df[c]) if c in df else np.nan
    for c in ("lat", "lon"):
        df[c] = _num(df[c])
    df["year"] = df["file_year"]
    df["season"] = df.get("season", pd.Series(index=df.index, dtype=object)).fillna("")
    df["state"] = _title(df["state"]).replace(STATE_FIX).replace({k.title(): v for k, v in STATE_FIX.items()})
    df["district"] = _title(df["district"])
    df["location"] = _title(df["location"]).fillna("")
    df["block"] = _title(df["block"]).fillna("") if "block" in df else ""
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Fe in mg/L (2023 file says ppm = mg/L); As and U in ppb.
    # Physically impossible values -> NaN (data-entry errors, e.g. pH 72)
    df.loc[(df.pH < 2) | (df.pH > 13), "pH"] = np.nan
    for c, mx in {"EC": 100000, "TDS": 70000, "Cl": 40000, "F": 30, "NO3": 2500, "SO4": 20000, "TH": 30000,
                  "Ca": 10000, "Mg": 10000, "Fe": 100, "As": 5000, "U": 5000}.items():
        df.loc[(df[c] < 0) | (df[c] > mx), c] = np.nan
    # TDS is not in every year's table: estimate it from EC (TDS ~ 0.64 x EC, the usual groundwater factor)
    df["TDS_measured"] = df["TDS"].notna()
    df["TDS"] = df["TDS"].fillna((df["EC"] * 0.64).round(0))
    df = df[df.state.notna() & df.district.notna()]
    df = df[df[["pH", "EC", "Cl", "F", "NO3", "TH"]].notna().sum(axis=1) >= 4].copy()
    # coordinates outside India's bounding box -> NaN
    bad = ~(df.lat.between(6, 38) & df.lon.between(68, 98))
    df.loc[bad, ["lat", "lon"]] = np.nan
    df = df.reset_index(drop=True)
    df.insert(0, "sample_id", [f"CGWB-{y}-{i:06d}" for i, y in zip(range(1, len(df) + 1), df.year)])
    return df


def exceed(param: str, value, level: str = "permissible") -> bool | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    lim = LIMITS[param][level]
    if isinstance(lim, tuple):
        return not (lim[0] <= value <= lim[1])
    return value > lim


def wqi(row) -> float:
    """Weighted arithmetic WQI over the parameters that were measured."""
    k = 1 / sum(1 / s for s in WQI_STD.values())
    num = den = 0.0
    for p, s in WQI_STD.items():
        v = row.get(p) if isinstance(row, dict) else row[p]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        w = k / s
        q = (abs(v - 7.0) / (s - 7.0) * 100) if p == "pH" else v / s * 100
        num += w * q
        den += w
    return float(num / den) if den else float("nan")


def wqi_class(v: float) -> str:
    for hi, name in WQI_CLASSES:
        if v < hi:
            return name
    return "Unsuitable"


def label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    flags = []
    for p in LAB_PARAMS:
        lim = LIMITS[p]["permissible"]
        v = df[p]
        if isinstance(lim, tuple):
            e = (v < lim[0]) | (v > lim[1])
        else:
            e = v > lim
        df[f"exceeds_{p}"] = e.where(v.notna()).astype("float")
        flags.append(f"exceeds_{p}")
    df["n_exceed"] = df[flags].fillna(0).sum(axis=1).astype(int)
    df["unsafe"] = (df["n_exceed"] > 0).astype(int)
    vals = df[list(WQI_STD)].to_numpy(dtype=float)
    k = 1 / sum(1 / s for s in WQI_STD.values())
    w = np.array([k / s for s in WQI_STD.values()])
    std = np.array(list(WQI_STD.values()))
    q = vals / std * 100
    q[:, 0] = np.abs(vals[:, 0] - 7.0) / (8.5 - 7.0) * 100
    m = ~np.isnan(q)
    df["WQI"] = np.round(np.nansum(np.where(m, q, 0) * w, axis=1) / np.maximum((m * w).sum(axis=1), 1e-9), 1)
    df["WQI_class"] = pd.cut(df["WQI"], [-np.inf] + [h for h, _ in WQI_CLASSES[:-1]] + [np.inf],
                             labels=WQI_ORDER, right=False).astype(str)

    def concern(r):
        worst, worst_ratio = "None", 0.0
        for p in LAB_PARAMS:
            v = r[p]
            if np.isnan(v):
                continue
            lim = LIMITS[p]["permissible"]
            if isinstance(lim, tuple):
                ratio = 1 + max(lim[0] - v, v - lim[1], -1) if (v < lim[0] or v > lim[1]) else 0
            else:
                ratio = v / lim if v > lim else 0
            if ratio > worst_ratio:
                worst, worst_ratio = FAMILY[p], ratio
        return worst
    df["main_concern"] = df.apply(concern, axis=1)
    return df


_CACHE: dict = {}


def dataset() -> pd.DataFrame:
    if "df" not in _CACHE:
        _CACHE["df"] = label(clean(load_raw()))
    return _CACHE["df"]


if __name__ == "__main__":
    d = dataset()
    print(d.shape)
    print(d.groupby("year").agg(n=("sample_id", "size"), unsafe=("unsafe", "mean"), states=("state", "nunique")))
    print(d[[f"exceeds_{p}" for p in LAB_PARAMS]].mean().round(3))
    print(d.WQI_class.value_counts())
    print(d.main_concern.value_counts())
    print(sorted(d.state.unique()))
