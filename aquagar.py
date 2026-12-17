"""
Aquagar-AI - the AI models and the final verdict.

What a phone + strip can see:      pH, hardness, nitrate, chloride, fluoride, iron, turbidity (+ EC from a TDS pen)
What only a laboratory can see:    TDS, sulphate, calcium, magnesium, arsenic, uranium ...

Model 1  "hidden-risk"  : probability that a parameter the strip CANNOT measure breaks the IS 10500 limit,
                          learned from 72,000 real CGWB lab analyses (strip values + location -> lab result).
Model 2  "WQI class"    : Water Quality Index class (Excellent ... Unsuitable) of the full lab panel.
Model 3  "turbidity"    : NTU from the Secchi-cup photo features (vision.cup_features).

Verdict = what the strip reads directly against the limits  +  the AI's hidden-risk estimate.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd

import groundwater as gw
import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
INSTANCE = os.path.join(BASE_DIR, "instance")
STRIP = ["pH", "TH", "NO3", "Cl", "F", "Fe"]
HIDDEN = ["TDS", "SO4", "Ca", "Mg", "As", "U"]
LOC = ["lat", "lon", "prior_hidden", "prior_unsafe", "prior_n"]
FEATURES = {"strip": STRIP + LOC, "strip_ec": STRIP + ["EC"] + LOC}


def hidden_target(df: pd.DataFrame) -> pd.Series:
    return (df[[f"exceeds_{p}" for p in HIDDEN]].fillna(0).sum(axis=1) > 0).astype(int)


def direct_exceed(df: pd.DataFrame) -> pd.Series:
    cols = [f"exceeds_{p}" for p in STRIP]
    return (df[cols].fillna(0).sum(axis=1) > 0).astype(int)


def district_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per state+district: centroid, sample count, share of samples with a hidden / any exceedance."""
    d = df.assign(hidden=hidden_target(df))
    g = d.groupby(["state", "district"]).agg(lat=("lat", "median"), lon=("lon", "median"),
                                              prior_n=("sample_id", "size"), prior_hidden=("hidden", "mean"),
                                              prior_unsafe=("unsafe", "mean")).reset_index()
    return g


def add_location_features(df: pd.DataFrame, stats: pd.DataFrame, shrink: float = 10.0,
                          national: tuple | None = None) -> pd.DataFrame:
    """Join district priors (shrunk towards the state, then national rate, when a district has few samples)."""
    out = df.drop(columns=[c for c in LOC if c in df], errors="ignore").merge(
        stats, on=["state", "district"], how="left", suffixes=("", "_d"))
    st = stats.groupby("state").apply(lambda g: pd.Series({
        "s_hidden": np.average(g.prior_hidden, weights=g.prior_n), "s_unsafe": np.average(g.prior_unsafe, weights=g.prior_n),
        "s_lat": g.lat.median(), "s_lon": g.lon.median()}), include_groups=False).reset_index()
    out = out.merge(st, on="state", how="left")
    nat_h, nat_u = national or (np.average(stats.prior_hidden, weights=stats.prior_n),
                                np.average(stats.prior_unsafe, weights=stats.prior_n))
    out["s_hidden"] = out["s_hidden"].fillna(nat_h)
    out["s_unsafe"] = out["s_unsafe"].fillna(nat_u)
    n = out["prior_n"].fillna(0)
    out["prior_hidden"] = (out["prior_hidden"].fillna(0) * n + out["s_hidden"] * shrink) / (n + shrink)
    out["prior_unsafe"] = (out["prior_unsafe"].fillna(0) * n + out["s_unsafe"] * shrink) / (n + shrink)
    out["prior_n"] = n
    if "lat_d" in out:
        out["lat"] = out["lat"].fillna(out["lat_d"])
        out["lon"] = out["lon"].fillna(out["lon_d"])
    out["lat"] = out["lat"].fillna(out["s_lat"])
    out["lon"] = out["lon"].fillna(out["s_lon"])
    return out.drop(columns=[c for c in ["s_hidden", "s_unsafe", "s_lat", "s_lon", "lat_d", "lon_d"] if c in out])


def leave_year_out_features(train: pd.DataFrame) -> pd.DataFrame:
    """Location priors for training rows, each year computed WITHOUT that year (no target leakage)."""
    parts = []
    for y in sorted(train.year.unique()):
        others = train[train.year != y]
        cur = train[train.year == y]
        parts.append(add_location_features(cur, district_stats(others)))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# inference (used by the web app)
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self):
        self.ok = False
        self.error = ""
        try:
            self.pot = joblib.load(os.path.join(MODEL_DIR, "potability.joblib"))
            self.wqi = joblib.load(os.path.join(MODEL_DIR, "wqi.joblib"))
            self.turb = joblib.load(os.path.join(MODEL_DIR, "turbidity.joblib"))
            self.stats = pd.read_csv(os.path.join(MODEL_DIR, "district_priors.csv"))
            with open(os.path.join(INSTANCE, "metrics.json"), encoding="utf-8") as f:
                self.metrics = json.load(f)
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}. Run  python train.py  first."

    def turbidity(self, feats: dict) -> float:
        x = np.array([[feats[k] for k in vision.FEATURE_ORDER]])
        return float(np.clip(10 ** self.turb["model"].predict(x)[0], 0.05, 200))

    def assess(self, readings: dict, state: str | None, district: str | None, ec: float | None = None,
               turbidity: float | None = None) -> dict:
        row = {p: readings.get(p, np.nan) for p in STRIP}
        row["EC"] = ec if ec not in (None, "") else np.nan
        row.update({"state": state or "", "district": district or "", "lat": np.nan, "lon": np.nan})
        X = add_location_features(pd.DataFrame([row]), self.stats)
        variant = "strip_ec" if not np.isnan(row["EC"]) else "strip"
        m = self.pot[variant]
        p_hidden = float(m["model"].predict_proba(X[FEATURES[variant]])[0, 1])
        wq = self.wqi[variant]
        probs = wq["model"].predict_proba(X[FEATURES[variant]])[0]
        classes = list(wq["model"].classes_)
        wqi_cls = classes[int(np.argmax(probs))]
        checks = []
        for p in STRIP:
            v = readings.get(p)
            if v is None:
                continue
            lim = gw.LIMITS[p]
            checks.append({"param": p, "label": lim["label"], "unit": lim["unit"], "value": v,
                           "acceptable": lim["acceptable"], "permissible": lim["permissible"],
                           "status": _status(p, v), "health": lim["health"], "ref": lim["ref"]})
        if turbidity is not None:
            checks.append({"param": "Turbidity", "label": "Turbidity", "unit": "NTU", "value": round(turbidity, 1),
                           "acceptable": 1, "permissible": 5, "status": _status("Turbidity", turbidity),
                           "health": gw.LIMITS["Turbidity"]["health"], "ref": gw.LIMITS["Turbidity"]["ref"]})
        if not np.isnan(row["EC"]):
            tds = row["EC"] * 0.64
            checks.append({"param": "TDS", "label": "TDS (from EC x 0.64)", "unit": "mg/L", "value": round(tds),
                           "acceptable": 500, "permissible": 2000, "status": _status("TDS", tds),
                           "health": gw.LIMITS["TDS"]["health"], "ref": gw.LIMITS["TDS"]["ref"]})
        direct = [c for c in checks if c["status"] == "Unsafe"]
        thr = m["threshold"]
        if direct:
            verdict, colour = "Unsafe to drink", "bad"
        elif p_hidden >= thr:
            verdict, colour = "Probably unsafe - get a lab test", "warn"
        else:
            verdict, colour = "Likely safe on these tests", "good"
        concerns = sorted({gw.FAMILY[c["param"]] for c in direct})
        if not direct and p_hidden >= thr:
            concerns = ["Hidden: " + h for h in self._hidden_guess(X)]
        return {"verdict": verdict, "colour": colour, "p_hidden": round(p_hidden, 3), "threshold": thr,
                "wqi_class": wqi_cls, "wqi_probs": {c: round(float(p), 3) for c, p in zip(classes, probs)},
                "checks": checks, "concerns": concerns, "variant": variant,
                "prior_hidden": round(float(X.prior_hidden.iloc[0]), 3),
                "prior_unsafe": round(float(X.prior_unsafe.iloc[0]), 3), "prior_n": int(X.prior_n.iloc[0])}

    def _hidden_guess(self, X) -> list:
        out = []
        r = X.iloc[0]
        if (r.get("Cl", 0) or 0) > 250 or (r.get("EC", 0) or 0) > 1500:
            out.append("salinity (TDS / sulphate)")
        if (r.get("TH", 0) or 0) > 300:
            out.append("calcium / magnesium")
        if not out:
            out.append("arsenic / uranium / sulphate (lab only)")
        return out


def _status(p: str, v: float) -> str:
    lim = gw.LIMITS[p]
    acc, per = lim["acceptable"], lim["permissible"]
    if isinstance(per, tuple):
        return "OK" if per[0] <= v <= per[1] else "Unsafe"
    if v > per:
        return "Unsafe"
    if v > acc:
        return "Above acceptable"
    return "OK"
