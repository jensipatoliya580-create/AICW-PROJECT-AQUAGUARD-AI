"""
Aquagar-AI - train every model and measure its accuracy.

    python train.py            (about 3-6 minutes on a laptop)
    python train.py --quick    (smaller photo tests, about 1-2 minutes)

Writes models/*.joblib, models/district_priors.csv, instance/metrics.json,
reports/accuracy.txt, powerbi/sample-data/*.csv and a few demo photos in demo/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, precision_score, recall_score, roc_auc_score)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "demo"))
import aquagar as aq  # noqa: E402
import groundwater as gw  # noqa: E402
import synth  # noqa: E402
import vision  # noqa: E402

QUICK = "--quick" in sys.argv
N_STRIP_TEST = 150 if QUICK else 400
N_CUP_TRAIN = 300 if QUICK else 900
N_CUP_TEST = 150 if QUICK else 400
TRAIN_YEARS = [2019, 2020, 2021, 2022, 2023]
TEST_YEAR = 2024
SEED = 42

for d in ("models", "instance", "reports", os.path.join("powerbi", "sample-data")):
    os.makedirs(os.path.join(BASE_DIR, d), exist_ok=True)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gbc(seed=SEED, **kw):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=seed, **kw)


# ---------------------------------------------------------------------------
# photo workers (run in parallel)
# ---------------------------------------------------------------------------
def _strip_job(args):
    i, vals = args
    rng = np.random.default_rng(10_000 + i)
    img = synth.render_strip(vals, rng)
    r = vision.read_strip(img)
    return i, (r.readings if r.ok else None), (r.quality if r.ok else r.message)


def _cup_job(args):
    i, ntu, seed = args
    rng = np.random.default_rng(seed)
    img = synth.render_cup(ntu, rng)
    r = vision.cup_features(img)
    return i, ntu, (r.features if r.ok else None)


def clip_to_chart(vals: dict) -> dict:
    out = {}
    for pad in vision.CHART["pads"]:
        v = vals[pad["param"]]
        out[pad["param"]] = float(min(max(v, pad["levels"][0]), pad["levels"][-1]))
    return out


def main():
    t0 = time.time()
    log("Loading CGWB groundwater-quality data ...")
    df = gw.dataset()
    df["hidden"] = aq.hidden_target(df)
    df["direct"] = aq.direct_exceed(df)
    log(f"{len(df):,} samples, {df.state.nunique()} states, {df.district.nunique()} districts, years "
        f"{df.year.min()}-{df.year.max()}")

    train = df[df.year.isin(TRAIN_YEARS)].copy()
    test = df[df.year == TEST_YEAR].copy()

    # ------------------------------------------------------------------ hidden-risk + WQI models
    log("Training the hidden-risk and WQI models (train 2019-2023, test 2024) ...")
    Xtr = aq.leave_year_out_features(train)
    stats_all_train = aq.district_stats(train)
    Xte = aq.add_location_features(test, stats_all_train)
    # threshold chosen on 2023 with a model trained on 2019-2022 (the test year is never used for choices)
    sub = train[train.year < 2023]
    Xsub = aq.leave_year_out_features(sub)
    Xval = aq.add_location_features(train[train.year == 2023], aq.district_stats(sub))

    pot, wqi_models, metrics = {}, {}, {"models": {}}
    for variant, feats in aq.FEATURES.items():
        m0 = gbc().fit(Xsub[feats], Xsub["hidden"])
        pv = m0.predict_proba(Xval[feats])[:, 1]
        # verdict on validation = direct strip exceedance OR p >= thr; choose thr for best balanced accuracy
        best = max(np.arange(0.10, 0.71, 0.02), key=lambda t: balanced_accuracy_score(
            Xval["unsafe"], ((Xval["direct"] == 1) | (pv >= t)).astype(int)))
        model = gbc().fit(Xtr[feats], Xtr["hidden"])
        pot[variant] = {"model": model, "threshold": round(float(best), 2), "features": feats}
        wm = gbc(class_weight=None).fit(Xtr[feats], Xtr["WQI_class"])
        wqi_models[variant] = {"model": wm, "features": feats}
        log(f"  {variant}: threshold {best:.2f}")
    joblib.dump(pot, os.path.join(BASE_DIR, "models", "potability.joblib"))
    joblib.dump(wqi_models, os.path.join(BASE_DIR, "models", "wqi.joblib"))
    stats_all = aq.district_stats(df)   # the app uses every year as its location prior
    stats_all.to_csv(os.path.join(BASE_DIR, "models", "district_priors.csv"), index=False)

    # ------------------------------------------------------------------ evaluate on 2024 (real lab values)
    y = Xte["unsafe"].to_numpy()
    yh = Xte["hidden"].to_numpy()
    rows = []

    def add_row(name, pred, prob=None, group="verdict"):
        r = {"model": name, "group": group, "n": int(len(pred)),
             "accuracy": accuracy_score(y if group == "verdict" else yh, pred),
             "balanced_accuracy": balanced_accuracy_score(y if group == "verdict" else yh, pred),
             "recall_unsafe": recall_score(y if group == "verdict" else yh, pred, zero_division=0),
             "precision_unsafe": precision_score(y if group == "verdict" else yh, pred, zero_division=0),
             "f1_unsafe": f1_score(y if group == "verdict" else yh, pred, zero_division=0)}
        if prob is not None:
            r["roc_auc"] = roc_auc_score(y if group == "verdict" else yh, prob)
        rows.append(r)
        return r

    preds = {}
    for variant in ("strip", "strip_ec"):
        m = pot[variant]
        p = m["model"].predict_proba(Xte[m["features"]])[:, 1]
        preds[variant] = p
        verdict = ((Xte["direct"] == 1) | (p >= m["threshold"])).astype(int)
        name = "AI: strip photo + location" if variant == "strip" else "AI: strip photo + location + TDS pen (EC)"
        add_row(name, verdict, np.maximum(p, Xte["direct"]))
        add_row(name.replace("AI:", "Hidden-risk model:"), (p >= m["threshold"]).astype(int), p, group="hidden")
        Xte[f"p_hidden_{variant}"] = p
        Xte[f"verdict_{variant}"] = verdict
    add_row("Baseline: strip limits only (no AI)", Xte["direct"].to_numpy())
    ec_rule = ((Xte["direct"] == 1) | (Xte["EC"] * 0.64 > 2000)).astype(int)
    add_row("Baseline: strip + EC limits only (no AI)", ec_rule.to_numpy())
    add_row("Baseline: district history only", (Xte["prior_unsafe"] >= 0.5).astype(int).to_numpy(),
            Xte["prior_unsafe"].to_numpy())
    add_row("Baseline: always 'unsafe'", np.ones(len(y), int))
    metrics["verdict_table"] = rows
    # where the AI matters: wells that pass every strip check
    clean = (Xte["direct"] == 0).to_numpy()
    cr = []
    for variant in ("strip", "strip_ec"):
        p = preds[variant][clean]
        flag = p >= pot[variant]["threshold"]
        yt_c = y[clean]
        cr.append({"model": "AI" + (" + EC" if variant == "strip_ec" else ""), "n_clean": int(clean.sum()),
                   "unsafe_in_clean": int(yt_c.sum()), "flagged": int(flag.sum()),
                   "caught": int((flag & (yt_c == 1)).sum()),
                   "recall": float((flag & (yt_c == 1)).sum() / max(yt_c.sum(), 1)),
                   "precision": float((flag & (yt_c == 1)).sum() / max(flag.sum(), 1)),
                   "auc": float(roc_auc_score(yt_c, p)) if 0 < yt_c.sum() < len(yt_c) else None})
    metrics["strip_clean"] = cr

    # WQI
    wqi_rows = []
    order = gw.WQI_ORDER
    idx = {c: i for i, c in enumerate(order)}
    yt = Xte["WQI_class"].map(idx).to_numpy()
    for variant in ("strip", "strip_ec"):
        wm = wqi_models[variant]["model"]
        pr = pd.Series(wm.predict(Xte[aq.FEATURES[variant]])).map(idx).to_numpy()
        wqi_rows.append({"model": "AI: strip + location" + (" + EC" if variant == "strip_ec" else ""),
                         "accuracy": float((pr == yt).mean()), "within_one": float((abs(pr - yt) <= 1).mean()),
                         "macro_f1": f1_score(yt, pr, average="macro")})
        if variant == "strip_ec":
            cm = confusion_matrix(yt, pr, labels=list(range(len(order))))
            metrics["wqi_confusion"] = {"labels": order, "matrix": cm.tolist()}
            Xte["wqi_pred"] = [order[i] for i in pr]
    for use_ec in (False, True):  # partial WQI from what the strip (+EC) measures
        part = Xte[["pH", "TH", "Cl", "F", "NO3"]].copy()
        for c in ("TDS", "SO4", "Ca", "Mg"):
            part[c] = np.nan
        if use_ec:
            part["TDS"] = Xte["EC"] * 0.64
        tmp = gw.label(part.assign(Fe=np.nan, As=np.nan, U=np.nan))
        pr = tmp["WQI_class"].map(idx).to_numpy()
        wqi_rows.append({"model": "Baseline: WQI from strip values only" + (" + EC" if use_ec else ""),
                         "accuracy": float((pr == yt).mean()), "within_one": float((abs(pr - yt) <= 1).mean()),
                         "macro_f1": f1_score(yt, pr, average="macro")})
    metrics["wqi_table"] = wqi_rows

    # feature importance (permutation, on a sample of the test year)
    from sklearn.inspection import permutation_importance
    samp = Xte.sample(min(3000, len(Xte)), random_state=SEED)
    m = pot["strip_ec"]
    pi = permutation_importance(m["model"], samp[m["features"]], samp["hidden"], scoring="roc_auc",
                                n_repeats=5, random_state=SEED)
    metrics["feature_importance"] = sorted(
        [{"feature": f, "importance": float(v)} for f, v in zip(m["features"], pi.importances_mean)],
        key=lambda r: -r["importance"])

    # ------------------------------------------------------------------ turbidity model (synthetic photos)
    log(f"Rendering {N_CUP_TRAIN + N_CUP_TEST} turbidity-cup photos ...")
    rng = np.random.default_rng(SEED)
    jobs = [(i, synth.sample_ntu(rng), 50_000 + i) for i in range(N_CUP_TRAIN + N_CUP_TEST)]
    with Pool(max(1, (os.cpu_count() or 2) - 0)) as pool:
        cups = pool.map(_cup_job, jobs, chunksize=8)
    cup_ok = [(i, n, f) for i, n, f in cups if f is not None]
    cup_fail = len(cups) - len(cup_ok)
    Xc = np.array([[f[k] for k in vision.FEATURE_ORDER] for _, _, f in cup_ok])
    yc = np.log10([n for _, n, _ in cup_ok])
    is_test = np.array([i >= N_CUP_TRAIN for i, _, _ in cup_ok])
    turb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=10, random_state=SEED)
    turb.fit(Xc[~is_test], yc[~is_test])
    pred = 10 ** turb.predict(Xc[is_test])
    true = 10 ** yc[is_test]

    def band(v):
        return np.digitize(v, [1, 5, 25])  # <=1 | 1-5 | 5-25 | >25 NTU
    joblib.dump({"model": turb, "features": vision.FEATURE_ORDER},
                os.path.join(BASE_DIR, "models", "turbidity.joblib"))
    ratio = np.maximum(pred / true, true / pred)
    metrics["turbidity"] = {
        "n_train": int((~is_test).sum()), "n_test": int(is_test.sum()), "not_found": cup_fail,
        "mae_ntu_upto25": float(mean_absolute_error(true[true <= 25], pred[true <= 25])),
        "median_rel_error_pct": float(np.median(np.abs(pred - true) / true) * 100),
        "within_factor_1_5": float((ratio <= 1.5).mean()),
        "band_accuracy": float((band(pred) == band(true)).mean()),
        "is10500_verdict_accuracy": float(((pred > 5) == (true > 5)).mean()),
        "band_confusion": confusion_matrix(band(true), band(pred), labels=[0, 1, 2, 3]).tolist(),
    }
    log(f"  turbidity: band accuracy {metrics['turbidity']['band_accuracy']:.1%}")

    # ------------------------------------------------------------------ strip reader + end-to-end on 2024 samples
    log(f"Rendering {N_STRIP_TEST} test-strip photos from real 2024 lab results and reading them back ...")
    pool_rows = Xte[Xte[aq.STRIP].notna().all(axis=1)]
    e2e = pool_rows.sample(min(N_STRIP_TEST, len(pool_rows)), random_state=SEED).copy()
    jobs = [(i, clip_to_chart({p: float(e2e.iloc[i][p]) for p in aq.STRIP})) for i in range(len(e2e))]
    with Pool(max(1, os.cpu_count() or 2)) as pool:
        out = pool.map(_strip_job, jobs, chunksize=4)
    out.sort()
    found = [o for o in out if o[1] is not None]
    metrics["strip_found"] = {"n": len(out), "found": len(found)}
    pads = {p["param"]: p for p in vision.CHART["pads"]}
    pad_rows = []
    read = pd.DataFrame([o[1] if o[1] else {p: np.nan for p in aq.STRIP} for o in out], index=e2e.index)
    for p in aq.STRIP:
        ok = read[p].notna()
        tv = e2e.loc[ok, p].clip(pads[p]["levels"][0], pads[p]["levels"][-1])
        rv = read.loc[ok, p]
        tb = tv.map(lambda v: vision.chart_block(v, pads[p]))
        rb = rv.map(lambda v: vision.chart_block(v, pads[p]))
        te = e2e.loc[ok, p].map(lambda v: aq._status(p, v) == "Unsafe")
        re_ = rv.map(lambda v: aq._status(p, v) == "Unsafe")
        pad_rows.append({"param": p, "label": gw.LIMITS[p]["label"], "n": int(ok.sum()),
                         "block_accuracy": float((tb == rb).mean()), "within_one_block": float(((tb - rb).abs() <= 1).mean()),
                         "mae": float((tv - rv).abs().mean()), "median_true": float(tv.median()),
                         "limit_agreement": float((te == re_).mean()),
                         "unsafe_true": int(te.sum()), "unsafe_caught": int((te & re_).sum())})
    metrics["strip_pads"] = pad_rows
    # end-to-end: photo readings -> AI verdict, compared with the real lab verdict
    okrows = read.notna().all(axis=1)
    Xe = e2e.loc[okrows].copy()
    for p in aq.STRIP:
        Xe[p] = read.loc[okrows, p]
    Xe = aq.add_location_features(Xe.drop(columns=aq.LOC), stats_all_train)
    e2e_rows = []
    for variant in ("strip", "strip_ec"):
        m = pot[variant]
        p = m["model"].predict_proba(Xe[m["features"]])[:, 1]
        direct = np.zeros(len(Xe), bool)
        for prm in aq.STRIP:
            direct |= Xe[prm].map(lambda v, prm=prm: aq._status(prm, v) == "Unsafe").to_numpy()
        v = (direct | (p >= m["threshold"])).astype(int)
        yt_ = Xe["unsafe"].to_numpy()
        lab_v = e2e.loc[okrows, f"verdict_{variant}"].to_numpy()
        e2e_rows.append({"model": "Photo -> AI" + (" (+ EC pen)" if variant == "strip_ec" else ""), "n": int(len(v)),
                         "accuracy": accuracy_score(yt_, v), "recall_unsafe": recall_score(yt_, v),
                         "precision_unsafe": precision_score(yt_, v), "balanced_accuracy": balanced_accuracy_score(yt_, v),
                         "agrees_with_lab_value_AI": float((v == lab_v).mean())})
        rule = direct.astype(int)
    e2e_rows.append({"model": "Photo -> strip limits only (no AI)", "n": int(len(rule)),
                     "accuracy": accuracy_score(Xe["unsafe"], rule), "recall_unsafe": recall_score(Xe["unsafe"], rule),
                     "precision_unsafe": precision_score(Xe["unsafe"], rule),
                     "balanced_accuracy": balanced_accuracy_score(Xe["unsafe"], rule), "agrees_with_lab_value_AI": None})
    metrics["end_to_end"] = e2e_rows

    # ------------------------------------------------------------------ summary numbers for the app
    metrics.update({
        "data": {"samples": int(len(df)), "states": int(df.state.nunique()), "districts": int(df.district.nunique()),
                 "years": [int(df.year.min()), int(df.year.max())], "train_samples": int(len(train)),
                 "test_samples": int(len(test)), "test_unsafe_rate": float(y.mean())},
        "thresholds": {k: v["threshold"] for k, v in pot.items()},
        "created": time.strftime("%Y-%m-%d %H:%M"), "quick": QUICK,
    })
    import sklearn
    metrics["versions"] = {"sklearn": sklearn.__version__, "opencv": cv2.__version__, "numpy": np.__version__}
    with open(os.path.join(BASE_DIR, "instance", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, default=float)

    # backtest table for Power BI / the accuracy page
    bt = Xte[["sample_id", "state", "district", "location", "lat", "lon", "unsafe", "hidden", "direct",
              "p_hidden_strip", "verdict_strip", "p_hidden_strip_ec", "verdict_strip_ec", "WQI", "WQI_class",
              "wqi_pred", "main_concern"]].copy()
    bt.to_csv(os.path.join(BASE_DIR, "instance", "backtest.csv"), index=False)

    write_report(metrics)
    make_demo_photos(test)
    import export
    export.write_sample_data(os.path.join(BASE_DIR, "powerbi", "sample-data"))
    log(f"Done in {time.time() - t0:.0f} s. Report: reports/accuracy.txt")


def write_report(m):
    L = []
    d = m["data"]
    L.append("Aquagar-AI - groundwater pollution detection - model accuracy report")
    L.append("=" * 74)
    L.append(f"Data : Central Ground Water Board (CGWB) groundwater-quality monitoring, India, {d['years'][0]}-{d['years'][1]}")
    L.append(f"       {d['samples']:,} lab-analysed well samples, {d['states']} states/UTs, {d['districts']} districts")
    L.append(f"Train: {d['train_samples']:,} samples from 2019-2023      Test: {d['test_samples']:,} samples from 2024 "
             f"(never seen in training; {d['test_unsafe_rate']:.1%} unsafe)")
    L.append("Label: 'unsafe' = at least one measured parameter above its IS 10500:2012 permissible limit")
    L.append("")
    L.append("1) DRINKING-WATER VERDICT on real 2024 lab results (strip parameters taken from the lab values)")
    L.append(f"{'Model':52s} {'Acc%':>6s} {'BalAcc':>7s} {'Recall':>7s} {'Prec':>6s} {'F1':>6s} {'AUC':>6s}")
    for r in m["verdict_table"]:
        if r["group"] != "verdict":
            continue
        auc = f"{r['roc_auc']:.3f}" if "roc_auc" in r else "  -  "
        L.append(f"{r['model'][:52]:52s} {r['accuracy']*100:6.1f} {r['balanced_accuracy']*100:7.1f} "
                 f"{r['recall_unsafe']*100:7.1f} {r['precision_unsafe']*100:6.1f} {r['f1_unsafe']*100:6.1f} {auc:>6s}")
    L.append("   Recall = share of truly unsafe wells the method flags; Prec = share of flagged wells that are truly unsafe")
    L.append("")
    L.append("   Hidden-risk model alone (parameters a strip cannot see: TDS, SO4, Ca, Mg, As, U):")
    for r in m["verdict_table"]:
        if r["group"] == "hidden":
            L.append(f"   {r['model'][:58]:58s} AUC {r['roc_auc']:.3f}  recall {r['recall_unsafe']*100:5.1f}%  "
                     f"precision {r['precision_unsafe']*100:5.1f}%")
    L.append("")
    c0 = m["strip_clean"][0]
    L.append(f"   Where the AI matters - wells that PASS every strip check: {c0['n_clean']:,}, of which "
             f"{c0['unsafe_in_clean']:,} ({c0['unsafe_in_clean'] / max(c0['n_clean'], 1):.1%}) are unsafe in the lab")
    L.append("   (hidden salinity, sulphate, arsenic or uranium). Without AI none of them is flagged.")
    for r in m["strip_clean"]:
        L.append(f"   {r['model']:8s} flags {r['flagged']:4d} wells, {r['caught']:4d} truly unsafe  -> catches "
                 f"{r['recall']*100:5.1f}% of the hidden cases, {r['precision']*100:5.1f}% of its flags are right, AUC {r['auc']:.3f}")
    L.append("")
    L.append("2) WATER QUALITY INDEX CLASS (Excellent / Good / Poor / Very poor / Unsuitable), 2024 test")
    for r in m["wqi_table"]:
        L.append(f"   {r['model'][:52]:52s} exact {r['accuracy']*100:5.1f}%   within one class {r['within_one']*100:5.1f}%"
                 f"   macro-F1 {r['macro_f1']:.3f}")
    L.append("")
    sf = m["strip_found"]
    L.append(f"3) TEST-STRIP PHOTO READER - {sf['n']} simulated phone photos of strips dipped in real 2024 samples")
    L.append(f"   strip found in {sf['found']} of {sf['n']} photos")
    L.append(f"   {'Pad':26s} {'Exact block':>11s} {'+-1 block':>10s} {'Limit verdict':>14s} {'Unsafe caught':>14s}")
    for r in m["strip_pads"]:
        L.append(f"   {r['label'][:26]:26s} {r['block_accuracy']*100:10.1f}% {r['within_one_block']*100:9.1f}% "
                 f"{r['limit_agreement']*100:13.1f}% {r['unsafe_caught']:>7d} / {r['unsafe_true']:<5d}")
    L.append("")
    t = m["turbidity"]
    L.append(f"4) TURBIDITY CUP READER - learned calibration, {t['n_train']} training / {t['n_test']} test simulated photos")
    L.append(f"   band (<=1 | 1-5 | 5-25 | >25 NTU) correct {t['band_accuracy']*100:.1f}%   IS 10500 verdict (>5 NTU) correct "
             f"{t['is10500_verdict_accuracy']*100:.1f}%")
    L.append(f"   median error {t['median_rel_error_pct']:.0f}% of the true value; within a factor 1.5: {t['within_factor_1_5']*100:.1f}%;"
             f" MAE up to 25 NTU {t['mae_ntu_upto25']:.2f} NTU")
    L.append("")
    L.append("5) END TO END - strip photo -> image processing -> AI verdict, vs the real 2024 lab verdict")
    for r in m["end_to_end"]:
        L.append(f"   {r['model']:38s} n={r['n']:4d}  accuracy {r['accuracy']*100:5.1f}%  recall {r['recall_unsafe']*100:5.1f}%  "
                 f"precision {r['precision_unsafe']*100:5.1f}%  balanced {r['balanced_accuracy']*100:5.1f}%")
    L.append("")
    L.append("HONEST LIMITS")
    L.append(" * Sections 1-2 use real lab measurements only. Sections 3-5 use SIMULATED photos (no open, labelled")
    L.append("   dataset of strip photos exists); real phone photos and real strips will be less accurate.")
    L.append("   The strip colour chart in vision.py is illustrative: replace it with your kit's printed chart.")
    L.append(" * A strip cannot measure arsenic, uranium, sulphate or bacteria. The AI only estimates the chance that")
    L.append("   such a hidden parameter is high, from the strip values and the district's history. It is a screening")
    L.append("   tool, not a substitute for an NABL-accredited laboratory test.")
    L.append(" * Iron, arsenic and uranium were tested only in some years, so 'unsafe' rates differ between years.")
    v = m["versions"]
    L.append(f"\nscikit-learn {v['sklearn']}, OpenCV {v['opencv']}, NumPy {v['numpy']}. Created {m['created']}."
             + (" (--quick run)" if m["quick"] else ""))
    with open(os.path.join(BASE_DIR, "reports", "accuracy.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def make_demo_photos(test: pd.DataFrame):
    """A few photos for trying the app, from real 2024 samples with very different water."""
    demo = os.path.join(BASE_DIR, "demo", "photos")
    os.makedirs(demo, exist_ok=True)
    full = test[test[aq.STRIP].notna().all(axis=1)]
    picks = []
    for name, q in [("safe", (full.unsafe == 0) & (full.F < 0.8) & (full.NO3 < 20)),
                    ("high-fluoride", (full.F > 2.0) & (full.NO3 < 45)),
                    ("high-nitrate", (full.NO3 > 80) & (full.F < 1.0)),
                    ("saline", (full.Cl > 700) & (full.TH > 500)),
                    ("iron", (full.Fe > 1.5) & (full.F < 1.0) & (full.NO3 < 45))]:
        c = full[q]
        if len(c):
            picks.append((name, c.sample(1, random_state=7).iloc[0]))
    lines = ["file,state,district,location,pH,TH,NO3,Cl,F,Fe,EC,lab_verdict"]
    for k, (name, r) in enumerate(picks):
        rng = np.random.default_rng(900 + k)
        img = synth.render_strip(clip_to_chart({p: float(r[p]) for p in aq.STRIP}), rng)
        fn = f"strip-{k + 1}-{name}.jpg"
        cv2.imwrite(os.path.join(demo, fn), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines.append(f"{fn},{r.state},{r.district},{str(r.location).replace(',', ' ')},{r.pH},{r.TH},{r.NO3},{r.Cl},"
                     f"{r.F},{r.Fe},{r.EC},{'unsafe' if r.unsafe else 'safe'}")
    for k, ntu in enumerate([0.5, 3.0, 12.0, 40.0]):
        img = synth.render_cup(ntu, np.random.default_rng(700 + k), tint=0.0 if ntu < 10 else 0.15)
        cv2.imwrite(os.path.join(demo, f"cup-{k + 1}-{ntu:g}NTU.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(demo, "truth.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
