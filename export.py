"""Aquagar-AI - tables for Power BI (live CSV feeds and powerbi/sample-data)."""
from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pandas as pd

import groundwater as gw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE_DIR, "instance", "aquagar.db")
TABLES = ["Samples", "DistrictYear", "ParamLimits", "Backtest", "ModelMetrics", "StripAccuracy",
          "FeatureImportance", "Tests"]


def _metrics() -> dict:
    p = os.path.join(BASE_DIR, "instance", "metrics.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def samples() -> pd.DataFrame:
    d = gw.dataset()
    cols = ["sample_id", "year", "season", "state", "district", "block", "location", "lat", "lon"] + \
           ["pH", "EC", "TDS", "TH", "Cl", "F", "NO3", "SO4", "Ca", "Mg", "Na", "Fe", "As", "U"] + \
           ["WQI", "WQI_class", "unsafe", "n_exceed", "main_concern"] + [f"exceeds_{p}" for p in gw.LAB_PARAMS]
    out = d[cols].copy()
    out["map_location"] = out["district"] + ", " + out["state"] + ", India"
    return out


def district_year() -> pd.DataFrame:
    d = gw.dataset()
    agg = {"samples": ("sample_id", "size"), "unsafe_pct": ("unsafe", "mean"), "avg_WQI": ("WQI", "mean"),
           "lat": ("lat", "median"), "lon": ("lon", "median")}
    for p in ["F", "NO3", "TDS", "TH", "Cl", "Fe", "As", "U", "SO4", "pH"]:
        agg[f"{p}_exceed_pct"] = (f"exceeds_{p}", "mean")
        if p != "pH":
            agg[f"{p}_median"] = (p, "median")
    g = d.groupby(["state", "district", "year"]).agg(**agg).reset_index()
    for c in g.columns:
        if c.endswith("_pct"):
            g[c] = (g[c] * 100).round(1)
    g["avg_WQI"] = g["avg_WQI"].round(1)
    g["map_location"] = g["district"] + ", " + g["state"] + ", India"
    return g


def param_limits() -> pd.DataFrame:
    rows = []
    for p, l in gw.LIMITS.items():
        acc, per = l["acceptable"], l["permissible"]
        rows.append({"param": p, "label": l["label"], "unit": l["unit"],
                     "acceptable": acc if not isinstance(acc, tuple) else f"{acc[0]}-{acc[1]}",
                     "permissible": per if not isinstance(per, tuple) else f"{per[0]}-{per[1]}",
                     "family": gw.FAMILY.get(p, ""), "on_strip": int(p in ("pH", "TH", "NO3", "Cl", "F", "Fe")),
                     "standard": l["ref"], "health": l["health"]})
    return pd.DataFrame(rows)


def backtest() -> pd.DataFrame:
    p = os.path.join(BASE_DIR, "instance", "backtest.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def model_metrics() -> pd.DataFrame:
    m = _metrics()
    rows = []
    for r in m.get("verdict_table", []):
        rows.append({"section": "Verdict (real 2024 lab data)" if r["group"] == "verdict" else "Hidden-risk model",
                     "model": r["model"], "accuracy_pct": round(r["accuracy"] * 100, 1),
                     "balanced_accuracy_pct": round(r["balanced_accuracy"] * 100, 1),
                     "recall_unsafe_pct": round(r["recall_unsafe"] * 100, 1),
                     "precision_unsafe_pct": round(r["precision_unsafe"] * 100, 1),
                     "f1_pct": round(r["f1_unsafe"] * 100, 1), "roc_auc": round(r.get("roc_auc", np.nan), 3),
                     "is_ai": int(r["model"].startswith(("AI", "Hidden")))})
    for r in m.get("wqi_table", []):
        rows.append({"section": "WQI class", "model": r["model"], "accuracy_pct": round(r["accuracy"] * 100, 1),
                     "within_one_pct": round(r["within_one"] * 100, 1), "is_ai": int(r["model"].startswith("AI"))})
    for r in m.get("end_to_end", []):
        rows.append({"section": "End to end (simulated photos)", "model": r["model"],
                     "accuracy_pct": round(r["accuracy"] * 100, 1),
                     "balanced_accuracy_pct": round(r["balanced_accuracy"] * 100, 1),
                     "recall_unsafe_pct": round(r["recall_unsafe"] * 100, 1),
                     "precision_unsafe_pct": round(r["precision_unsafe"] * 100, 1), "is_ai": int("AI" in r["model"])})
    t = m.get("turbidity")
    if t:
        rows.append({"section": "Turbidity (simulated photos)", "model": "Secchi-cup reader",
                     "accuracy_pct": round(t["band_accuracy"] * 100, 1), "is_ai": 1})
    return pd.DataFrame(rows)


def strip_accuracy() -> pd.DataFrame:
    m = _metrics()
    df = pd.DataFrame(m.get("strip_pads", []))
    for c in ("block_accuracy", "within_one_block", "limit_agreement"):
        if c in df:
            df[c + "_pct"] = (df.pop(c) * 100).round(1)
    return df


def feature_importance() -> pd.DataFrame:
    return pd.DataFrame(_metrics().get("feature_importance", []))


def tests() -> pd.DataFrame:
    if not os.path.exists(DB):
        return pd.DataFrame(columns=["test_id", "created", "state", "district", "verdict", "p_hidden", "wqi_class",
                                     "pH", "TH", "NO3", "Cl", "F", "Fe", "EC", "turbidity", "concerns", "demo"])
    with sqlite3.connect(DB) as c:
        return pd.read_sql_query(
            "SELECT id AS test_id, created, state, district, verdict, p_hidden, wqi_class, pH, TH, NO3, Cl, F, Fe, "
            "EC, turbidity, concerns, demo FROM tests ORDER BY id", c)


BUILDERS = {"Samples": samples, "DistrictYear": district_year, "ParamLimits": param_limits, "Backtest": backtest,
            "ModelMetrics": model_metrics, "StripAccuracy": strip_accuracy, "FeatureImportance": feature_importance,
            "Tests": tests}


def table(name: str) -> pd.DataFrame:
    return BUILDERS[name]()


def write_sample_data(folder: str, include_tests: pd.DataFrame | None = None):
    os.makedirs(folder, exist_ok=True)
    for name in TABLES:
        df = include_tests if (name == "Tests" and include_tests is not None) else table(name)
        if name == "Tests" and include_tests is None and not len(df):
            continue
        df.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
