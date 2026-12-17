"""
Aquagar-AI - groundwater pollution detection with image processing + AI.
Flask web app.   python app.py   ->   http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import time
import zipfile
from functools import wraps

import numpy as np
import pandas as pd
from flask import (Flask, Response, abort, flash, g, jsonify, redirect, render_template, request, send_file,
                   send_from_directory, url_for)
from markupsafe import Markup

import aquagar as aq
import charts
import export
import groundwater as gw
import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSTANCE = os.path.join(BASE_DIR, "instance")
UPLOADS = os.path.join(INSTANCE, "uploads")
DEMO_DIR = os.path.join(BASE_DIR, "demo", "photos")
DB = export.DB
os.makedirs(UPLOADS, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("AQ_SECRET_KEY", "aquagar-dev-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
API_KEY = os.environ.get("AQ_API_KEY", "")
ENGINE = aq.Engine()

ADVICE = {
    "Salinity": "Salty water: reverse-osmosis (RO) treatment removes dissolved salts. Do not use for infants' food. Boiling does not help.",
    "Fluoride (geogenic)": "High fluoride: use an activated-alumina or RO filter, or a tested alternative source, especially for children. Boiling concentrates fluoride.",
    "Nitrate (fertiliser / sewage)": "High nitrate: never give to infants under 6 months. RO or ion exchange removes it. Check for nearby latrines, cattle sheds or fertiliser use.",
    "Hardness": "Hard water: safe at moderate levels, but causes scale. Water softeners or RO reduce it.",
    "pH imbalance": "pH out of range: corrodes pipes and can release metals. Get the source checked; neutralising filters can help.",
    "Heavy metals / radionuclides": "Iron / metals: aeration and sand filtration remove iron. Arsenic and uranium need a laboratory test and special filters.",
    "Turbidity": "Cloudy water: let it settle, filter through cloth and a candle filter, then disinfect (boil 1 minute or chlorinate).",
}


# ---------------------------------------------------------------------------
# database
# ---------------------------------------------------------------------------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def _close(_):
    d = g.pop("db", None)
    if d is not None:
        d.close()


def init_db():
    with sqlite3.connect(DB) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS tests(
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, label TEXT, state TEXT, district TEXT,
            verdict TEXT, colour TEXT, p_hidden REAL, wqi_class TEXT, pH REAL, TH REAL, NO3 REAL, Cl REAL, F REAL,
            Fe REAL, EC REAL, turbidity REAL, tint TEXT, concerns TEXT, quality TEXT, result_json TEXT,
            has_strip INTEGER, has_cup INTEGER, demo INTEGER DEFAULT 0)""")


init_db()


def require_key(f):
    @wraps(f)
    def w(*a, **k):
        if API_KEY and request.args.get("key") != API_KEY and request.headers.get("X-API-Key") != API_KEY:
            abort(401)
        return f(*a, **k)
    return w


# ---------------------------------------------------------------------------
# cached views of the data
# ---------------------------------------------------------------------------
_C: dict = {}


def data() -> pd.DataFrame:
    if "df" not in _C:
        _C["df"] = gw.dataset()
    return _C["df"]


def district_options() -> dict:
    if "opts" not in _C:
        d = data()
        _C["opts"] = {s: sorted(g.district.unique().tolist()) for s, g in d.groupby("state")}
    return _C["opts"]


@app.context_processor
def _ctx():
    return {"svg": Markup, "model_badge": "AI ready" if ENGINE.ok else "Models not trained",
            "wqcol": gw.WQI_COLOURS, "fmt": lambda v, d=1: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{d}f}"}


def pct(v):
    return f"{v * 100:.1f}%"


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
@app.route("/")
def dashboard():
    d = data()
    year = request.args.get("year", type=int)
    v = d[d.year == year] if year else d
    exc = [(gw.LIMITS[p]["label"], float(v[f"exceeds_{p}"].mean() * 100)) for p in gw.LAB_PARAMS
           if v[f"exceeds_{p}"].notna().any()]
    exc.sort(key=lambda x: -x[1])
    exc_chart = charts.bar_chart([a for a, _ in exc], [b for _, b in exc], horizontal=True, left=190,
                                 fmt=lambda x: f"{x:.1f}%", colours=["#0b6e99"] * len(exc))
    years = sorted(d.year.unique())
    trend = charts.line_chart(years, [
        ("Nitrate > 45 mg/L", [float(d[d.year == y].exceeds_NO3.mean() * 100) for y in years]),
        ("Fluoride > 1.5 mg/L", [float(d[d.year == y].exceeds_F.mean() * 100) for y in years]),
        ("TDS > 2000 mg/L", [float(d[d.year == y].exceeds_TDS.mean() * 100) for y in years]),
        ("Hardness > 600 mg/L", [float(d[d.year == y].exceeds_TH.mean() * 100) for y in years]),
    ], height=230)
    st = v.groupby("state").agg(n=("sample_id", "size"), unsafe=("unsafe", "mean"), F=("exceeds_F", "mean"),
                                NO3=("exceeds_NO3", "mean"), TDS=("exceeds_TDS", "mean"), WQI=("WQI", "median"))
    st = st[st.n >= 50].sort_values("unsafe", ascending=False)
    wqi_counts = v.WQI_class.value_counts()
    wqi_chart = charts.bar_chart(gw.WQI_ORDER, [int(wqi_counts.get(c, 0)) for c in gw.WQI_ORDER],
                                 colours=[gw.WQI_COLOURS[c] for c in gw.WQI_ORDER], height=210)
    pts = v.dropna(subset=["lat", "lon"])
    pts = pts.sample(min(9000, len(pts)), random_state=1)
    col = {0: "#1f9d6b", 1: "#d64545"}
    dmap = charts.dot_map([(r.lon, r.lat, col[r.unsafe], "") for r in pts.itertuples()],
                          legend=[("Within IS 10500 limits", "#1f9d6b"), ("Breaks at least one limit", "#d64545")])
    conc = v[v.main_concern != "None"].main_concern.value_counts()
    kpi = {"samples": len(v), "unsafe": v.unsafe.mean(), "states": v.state.nunique(), "districts": v.district.nunique(),
           "F": v.exceeds_F.mean(), "NO3": v.exceeds_NO3.mean(), "tests": db().execute("SELECT COUNT(*) FROM tests").fetchone()[0]}
    return render_template("dashboard.html", kpi=kpi, exc_chart=exc_chart, trend=trend, states=st.head(15),
                           wqi_chart=wqi_chart, dmap=dmap, conc=conc, years=years, year=year, pct=pct)


def _demo_files():
    if not os.path.isdir(DEMO_DIR):
        return [], []
    f = sorted(os.listdir(DEMO_DIR))
    return [x for x in f if x.startswith("strip")], [x for x in f if x.startswith("cup")]


def _demo_truth() -> dict:
    p = os.path.join(DEMO_DIR, "truth.csv")
    if not os.path.exists(p):
        return {}
    t = pd.read_csv(p)
    return {r.file: r._asdict() for r in t.itertuples(index=False)}


@app.route("/test", methods=["GET", "POST"])
def test_water():
    strips, cups = _demo_files()
    truth = _demo_truth()
    if request.method == "GET":
        return render_template("test.html", opts=json.dumps(district_options()), strips=strips, cups=cups,
                               truth=truth, engine=ENGINE)
    if not ENGINE.ok:
        flash("The AI models are not trained yet. Run  python train.py  and restart the app.")
        return redirect(url_for("test_water"))
    strip_bytes = cup_bytes = None
    f = request.files.get("strip")
    if f and f.filename:
        strip_bytes = f.read()
    elif request.form.get("demo_strip") in strips:
        with open(os.path.join(DEMO_DIR, request.form["demo_strip"]), "rb") as fh:
            strip_bytes = fh.read()
    f = request.files.get("cup")
    if f and f.filename:
        cup_bytes = f.read()
    elif request.form.get("demo_cup") in cups:
        with open(os.path.join(DEMO_DIR, request.form["demo_cup"]), "rb") as fh:
            cup_bytes = fh.read()
    manual = {p: request.form.get(f"m_{p}", type=float) for p in aq.STRIP}
    if not strip_bytes and not any(v is not None for v in manual.values()):
        flash("Add a test-strip photo (or pick a demo photo, or type the values).")
        return redirect(url_for("test_water"))
    try:
        res = analyse(strip_bytes, cup_bytes, request.form.get("state"), request.form.get("district"),
                      request.form.get("ec", type=float), manual, request.form.get("label", "")[:80],
                      demo=int(bool(request.form.get("demo_strip"))))
    except ValueError as e:
        flash(str(e))
        return redirect(url_for("test_water"))
    if "error" in res:
        flash(res["error"])
        return redirect(url_for("test_water"))
    return redirect(url_for("test_result", tid=res["id"]))


def analyse(strip_bytes, cup_bytes, state, district, ec, manual=None, label="", demo=0) -> dict:
    readings, quality, strip_info = {}, "", {}
    tid = (db().execute("SELECT COALESCE(MAX(id),0)+1 FROM tests").fetchone()[0])
    if strip_bytes:
        r = vision.read_strip(vision.read_image(strip_bytes))
        if not r.ok:
            return {"error": r.message}
        readings, quality = dict(r.readings), r.quality
        strip_info = {"pad_rgb": r.pad_rgb, "distances": r.distances, "white_gain": r.white_gain}
        with open(os.path.join(UPLOADS, f"{tid}_strip.jpg"), "wb") as fh:
            fh.write(vision.encode_jpg(r.annotated))
    for p, v in (manual or {}).items():
        if v is not None:
            readings[p] = v
    ntu, tint = None, ""
    if cup_bytes:
        c = vision.cup_features(vision.read_image(cup_bytes))
        if not c.ok:
            return {"error": c.message}
        ntu, tint = round(ENGINE.turbidity(c.features), 2), c.tint
        with open(os.path.join(UPLOADS, f"{tid}_cup.jpg"), "wb") as fh:
            fh.write(vision.encode_jpg(c.annotated))
    res = ENGINE.assess(readings, state, district, ec, ntu)
    res.update({"readings": readings, "quality": quality, "strip": strip_info, "turbidity": ntu, "tint": tint})
    db().execute("""INSERT INTO tests(id, created, label, state, district, verdict, colour, p_hidden, wqi_class, pH, TH,
                    NO3, Cl, F, Fe, EC, turbidity, tint, concerns, quality, result_json, has_strip, has_cup, demo)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (tid, time.strftime("%Y-%m-%d %H:%M:%S"), label, state or "", district or "", res["verdict"],
                  res["colour"], res["p_hidden"], res["wqi_class"], *[readings.get(p) for p in aq.STRIP], ec,
                  ntu, tint, "; ".join(res["concerns"]), quality, json.dumps(res, default=float),
                  int(bool(strip_bytes)), int(bool(cup_bytes)), demo))
    db().commit()
    res["id"] = tid
    return res


@app.route("/test/<int:tid>")
def test_result(tid):
    row = db().execute("SELECT * FROM tests WHERE id=?", (tid,)).fetchone()
    if not row:
        abort(404)
    res = json.loads(row["result_json"])
    hist = None
    if row["state"] and row["district"]:
        d = data()
        h = d[(d.state == row["state"]) & (d.district == row["district"])]
        if len(h):
            hist = {"n": len(h), "unsafe": h.unsafe.mean(),
                    "top": [(gw.LIMITS[p]["label"], h[f"exceeds_{p}"].mean()) for p in gw.LAB_PARAMS
                            if h[f"exceeds_{p}"].notna().any() and h[f"exceeds_{p}"].mean() > 0.0],
                    "years": f"{h.year.min()}-{h.year.max()}"}
            hist["top"].sort(key=lambda x: -x[1])
    fam = set()
    for c in res["checks"]:
        if c["status"] != "OK":
            fam.add(gw.FAMILY[c["param"]])
    advice = [(k, ADVICE[k]) for k in ADVICE if k in fam]
    truth = None
    return render_template("result.html", t=row, r=res, hist=hist, advice=advice, pct=pct, truth=truth,
                           wq_order=gw.WQI_ORDER)


@app.route("/img/<int:tid>/<kind>")
def test_image(tid, kind):
    if kind not in ("strip", "cup"):
        abort(404)
    p = os.path.join(UPLOADS, f"{tid}_{kind}.jpg")
    if not os.path.exists(p):
        abort(404)
    return send_file(p, mimetype="image/jpeg")


@app.route("/demo/<path:name>")
def demo_photo(name):
    return send_from_directory(DEMO_DIR, name)


@app.route("/tests")
def tests_page():
    rows = db().execute("SELECT * FROM tests ORDER BY id DESC LIMIT 300").fetchall()
    return render_template("tests.html", rows=rows)


@app.post("/tests/<int:tid>/delete")
def delete_test(tid):
    db().execute("DELETE FROM tests WHERE id=?", (tid,))
    db().commit()
    for k in ("strip", "cup"):
        p = os.path.join(UPLOADS, f"{tid}_{k}.jpg")
        if os.path.exists(p):
            os.remove(p)
    flash(f"Test #{tid} deleted.")
    return redirect(url_for("tests_page"))


@app.route("/explore")
def explore():
    d = data()
    state = request.args.get("state") or "Rajasthan"
    district = request.args.get("district") or ""
    v = d[d.state == state]
    if district:
        v = v[v.district == district]
    if not len(v):
        v, district = d[d.state == state], ""
    years = sorted(v.year.unique())
    trend = charts.line_chart(years, [("% unsafe", [float(v[v.year == y].unsafe.mean() * 100) for y in years])],
                              height=200, ymax=100)
    params = []
    for p in ["pH", "TDS", "TH", "Cl", "F", "NO3", "SO4", "Fe", "As", "U"]:
        s = v[p].dropna()
        if not len(s):
            continue
        lim = gw.LIMITS[p]
        per = lim["permissible"]
        params.append({"p": p, "label": lim["label"], "unit": lim["unit"], "n": len(s), "median": s.median(),
                       "p90": s.quantile(0.9), "max": s.max(),
                       "limit": f"{per[0]}-{per[1]}" if isinstance(per, tuple) else per,
                       "exceed": v[f"exceeds_{p}"].mean()})
    pts = v.dropna(subset=["lat", "lon"])
    col = {0: "#1f9d6b", 1: "#d64545"}
    dmap = charts.dot_map([(r.lon, r.lat, col[r.unsafe], f"{r.location} ({r.year}) WQI {r.WQI:.0f}") for r in
                           pts.head(4000).itertuples()], r=3 if district else 2.4, fit=True,
                          legend=[("Within limits", "#1f9d6b"), ("Breaks a limit", "#d64545")])
    worst = v.sort_values("WQI", ascending=False).head(15)
    dist = d[d.state == state].groupby("district").agg(n=("sample_id", "size"), unsafe=("unsafe", "mean"),
                                                         F=("exceeds_F", "mean"), NO3=("exceeds_NO3", "mean"),
                                                         TDS=("exceeds_TDS", "mean")).sort_values("unsafe", ascending=False)
    return render_template("explore.html", opts=json.dumps(district_options()), state=state, district=district,
                           v=v, trend=trend, params=params, dmap=dmap, worst=worst, dist=dist, pct=pct)


@app.route("/accuracy")
def accuracy():
    if not ENGINE.ok:
        return render_template("message.html", title="Model accuracy", text=ENGINE.error)
    m = ENGINE.metrics
    imp = m["feature_importance"][:12]
    names = {"prior_hidden": "district history: hidden exceedance rate", "prior_unsafe": "district history: unsafe rate",
             "prior_n": "district: number of past samples", "lat": "latitude", "lon": "longitude", "EC": "EC (TDS pen)"}
    imp_chart = charts.bar_chart([names.get(r["feature"], gw.LIMITS.get(r["feature"], {}).get("label", r["feature"]))
                                  for r in imp], [max(0, r["importance"]) for r in imp], horizontal=True, left=250,
                                 fmt=lambda x: f"{x:.3f}")
    report = open(os.path.join(BASE_DIR, "reports", "accuracy.txt"), encoding="utf-8").read() \
        if os.path.exists(os.path.join(BASE_DIR, "reports", "accuracy.txt")) else ""
    return render_template("accuracy.html", m=m, imp_chart=imp_chart, report=report)


@app.route("/data")
def data_page():
    d = data()
    q = request.args.get("q", "").strip().lower()
    v = d
    if q:
        v = d[d.state.str.lower().str.contains(q) | d.district.str.lower().str.contains(q) |
              d.location.str.lower().str.contains(q)]
    files = []
    for fn in sorted(os.listdir(gw.DATA_DIR)):
        if fn.endswith(".csv"):
            files.append((fn, os.path.getsize(os.path.join(gw.DATA_DIR, fn))))
    return render_template("data.html", rows=v.head(200), total=len(v), q=q, files=files, n=len(d))


@app.route("/data/cleaned.csv")
def data_csv():
    buf = io.StringIO()
    export.samples().to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=aquagar_cgwb_cleaned.csv"})


@app.route("/powerbi")
def powerbi_page():
    sizes = {}
    for t in export.TABLES:
        try:
            sizes[t] = len(export.table(t))
        except Exception:  # noqa: BLE001
            sizes[t] = 0
    return render_template("powerbi.html", tables=export.TABLES, sizes=sizes, key=bool(API_KEY))


@app.route("/api/powerbi/<name>.csv")
@require_key
def powerbi_csv(name):
    if name not in export.TABLES:
        abort(404)
    buf = io.StringIO()
    export.table(name).to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv")


@app.route("/api/powerbi/export.zip")
@require_key
def powerbi_zip():
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for t in export.TABLES:
            z.writestr(f"{t}.csv", export.table(t).to_csv(index=False))
    mem.seek(0)
    return send_file(mem, mimetype="application/zip", as_attachment=True, download_name="aquagar_powerbi.zip")


@app.route("/about")
def about():
    return render_template("about.html", m=ENGINE.metrics if ENGINE.ok else None)


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@app.post("/api/analyze")
@require_key
def api_analyze():
    if not ENGINE.ok:
        return jsonify({"error": ENGINE.error}), 503
    s = request.files.get("strip")
    c = request.files.get("cup")
    try:
        res = analyse(s.read() if s else None, c.read() if c else None, request.form.get("state"),
                      request.form.get("district"), request.form.get("ec", type=float),
                      label=request.form.get("label", "")[:80])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if "error" in res:
        return jsonify(res), 422
    return jsonify(res)


@app.route("/api/districts")
def api_districts():
    return jsonify(district_options())


@app.route("/api/district")
@require_key
def api_district():
    d = data()
    v = d[(d.state == request.args.get("state")) & (d.district == request.args.get("district"))]
    if not len(v):
        return jsonify({"error": "unknown state/district"}), 404
    return jsonify({"samples": len(v), "unsafe_rate": round(float(v.unsafe.mean()), 3),
                    "exceed_rates": {p: round(float(v[f"exceeds_{p}"].mean()), 3) for p in gw.LAB_PARAMS
                                     if v[f"exceeds_{p}"].notna().any()},
                    "median_WQI": round(float(v.WQI.median()), 1), "years": sorted(map(int, v.year.unique()))})


if __name__ == "__main__":
    host = os.environ.get("AQ_HOST", "127.0.0.1")
    port = int(os.environ.get("AQ_PORT", "5000"))
    if not ENGINE.ok:
        print("WARNING:", ENGINE.error)
    print(f"Aquagar-AI running on http://{host}:{port}")
    data()
    app.run(host=host, port=port, debug=False)
