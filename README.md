# Aquagar-AI: groundwater pollution detection with image processing and AI

A Flask web app that **reads a water test strip and a turbidity cup from phone photos** (OpenCV image processing),
checks every value against the Indian drinking-water standard **IS 10500:2012**, and uses **AI trained on 72,279 real
lab analyses of groundwater from the Central Ground Water Board (CGWB), 2019–2024** to estimate the pollution a strip
cannot see (arsenic, uranium, sulphate, salinity). Results feed **Power BI Desktop**.
SDG 6 · Clean Water and Sanitation (6.1, 6.3) · SDG 3.9.

> **Screening tool.** A strip and a photo cannot replace a laboratory. Confirm any "unsafe" or "uncertain" result at an
> NABL-accredited lab or the district PHED water-testing lab.

![dashboard](screenshots/dashboard.png)

## What it does
| Page | Purpose |
|---|---|
| **Dashboard** | 72,279 real CGWB wells on a map of India (safe / unsafe), share above each limit, WQI classes, trend 2019–2024, worst states |
| **Test water** | Upload a strip photo (and optionally a turbidity-cup photo, an EC/TDS-pen value and the district). Five demo photos and four cup photos are included |
| **Result** | Verdict, each reading vs IS 10500 (acceptable / permissible), AI chance of a hidden exceedance, predicted WQI class, district history, what to do, and the annotated photos showing what the image processing found |
| **My tests** | History of tests (stored only in `instance/aquagar.db`) |
| **District explorer** | Any state or district: wells map, medians, 90th percentiles, % above limit, trend, worst wells |
| **Model accuracy** | Every accuracy number below, confusion matrix, feature importance, full report |
| **Data** | Browse/search the cleaned CGWB data, download it, source and licence |
| **Power BI** | Live CSV feeds + ZIP export |
| `/api/analyze` | POST multipart (`strip`, `cup`, `state`, `district`, `ec`) → JSON verdict |

![result](screenshots/result-fluoride.png)

## Image processing (`vision.py`, OpenCV + NumPy)
**Test strip** (6 pads: pH, total hardness, nitrate, chloride, fluoride, iron), photographed on a dark plain surface:
1. Foreground mask: CIELAB distance from the background colour sampled at the photo's border.
2. Contours → the largest elongated blob → pieces of the strip split by a dark pad are joined along its axis (`fitLine`).
3. `minAreaRect` → affine warp to a flat, horizontal strip.
4. Pad end from the colour profile; **pad pitch from autocorrelation** (blur makes the strip look wider, so its width is not a good ruler); a pad cut off at the tip is recovered from the strip's known length.
5. White balance from the bare strip between the pads (removes the colour of the light).
6. Median colour of the centre of each pad → CIELAB → projection onto the chart's piecewise-linear colour path → concentration (log-interpolated between chart blocks), plus the ΔE distance as a photo-quality check.

**Turbidity cup** ("mini Secchi disk": a white cup with black/white quadrants on the bottom), photographed from above:
cup = largest round blob → white reference from the rim → 36-bin angular brightness profile → Fourier amplitude at 2 cycles per turn (pattern contrast), brightness, spread, tint (a*, b*), sharpness → gradient-boosted regression → NTU.

## AI (`aquagar.py`, `train.py`, scikit-learn)
* **Hidden-risk model**: gradient-boosted trees (`HistGradientBoostingClassifier`). Inputs: the 6 strip values, optional EC,
  the district's location and its lab history (leave-year-out, so no leakage). Output: probability that TDS, sulphate, calcium,
  magnesium, arsenic or uranium breaks its IS 10500 limit. The flag threshold is chosen on 2023, never on the test year.
* **WQI class model**: same family → Excellent / Good / Poor / Very poor / Unsuitable (weighted-arithmetic WQI of the full lab panel).
* **Turbidity model**: gradient-boosted regression from the cup features.
* **Verdict** = any strip value above its permissible limit → *Unsafe*; else AI hidden risk ≥ threshold → *Probably unsafe – get a lab test*; else *Likely safe on these tests*.

## Accuracy (`reports/accuracy.txt`)
Trained on 58,151 CGWB samples from 2019–2023; **tested on 14,128 samples from 2024 that the models never saw** (54.3 % unsafe).

**1. Drinking-water verdict on real 2024 lab results** (strip parameters taken from the lab values)

| Method | Accuracy | Unsafe wells caught | Flags that are right | ROC AUC |
|---|---|---|---|---|
| **AI: strip + location + EC pen** | **98.8 %** | **98.1 %** | **99.7 %** | **0.997** |
| **AI: strip + location** | **98.5 %** | **97.4 %** | **99.8 %** | **0.997** |
| Baseline: strip limits only (no AI) | 98.2 % | 96.7 % | 100.0 % | – |
| Baseline: strip + EC limits only | 98.5 % | 97.3 % | 99.9 % | – |
| Baseline: district history only | 56.0 % | 32.7 % | 70.3 % | 0.633 |
| Baseline: always "unsafe" | 54.3 % | 100.0 % | 54.3 % | – |

**Honest reading:** most unsafe wells already break a limit the strip measures itself (nitrate, iron, fluoride, hardness, pH),
so plain limit checks get most of the way and the AI's overall gain is small. The AI's real job is the rest: of the 6,708
test wells that pass every strip check, 250 (3.7 %) are unsafe in the lab because of something a strip cannot see.
Without AI none of them is flagged; the AI catches **21 %** of them (42 % with an EC pen) with 76–85 % of its flags right
(AUC 0.90). That is useful for deciding which wells to send to a lab, not a replacement for the lab.

**2. WQI class** (2024): AI 98.3 % exact, 100 % within one class (baseline from strip values alone: 95.0 %).

**3. Strip photo reader**, 400 simulated photos of strips dipped in real 2024 samples: strip found in 400/400; exact chart
block 86–94 % per pad, within one block 100 %, limit verdict right 97–100 %.

**4. Turbidity cup reader**, 400 simulated test photos: band (≤1 · 1–5 · 5–25 · >25 NTU) right 97.5 %; > 5 NTU verdict right 99.2 %; median error 5 %.

**5. End to end** (photo → image processing → AI verdict vs the real lab verdict), 400 photos: accuracy 94.2 %, unsafe wells caught 96.2 %, precision 93.1 %. On these 400, the AI flagged no extra wells beyond the strip's own limit checks.

**What is simulated, and why.** Sections 1–2 use only real lab data. There is no open, labelled dataset of photos of
water test strips, so sections 3–5 use photos rendered by `demo/synth.py` with the true values of real 2024 samples and
realistic nuisances: colour of the light, exposure, uneven light, rotation, position, blur, sensor noise, JPEG, and
strip-to-strip chemistry variation. The reader never sees the true values. **Real photos and real strips will be less
accurate.** The strip colour chart in `vision.py` is illustrative: copy `models/strip_chart.example.json` to
`models/strip_chart.json` and enter the colours printed on your kit's bottle (measure them from a photo of the chart).
Training takes about 3–6 minutes (`python train.py --quick` about 1–2 minutes); numbers can differ slightly with other library versions.

## Run it
```bash
# Windows: double-click run.bat (full Command Prompt guide: SETUP-WINDOWS-CMD.md)   macOS/Linux: ./run.sh
pip install -r requirements.txt
python train.py      # trains the models, writes reports/accuracy.txt and the demo photos
python app.py        # open http://127.0.0.1:5000
```
Environment variables: `AQ_API_KEY` (protects /api/*), `AQ_SECRET_KEY`, `AQ_HOST`, `AQ_PORT`.

## Power BI Desktop
1. Use `powerbi/sample-data/` (ready copy of every table) or keep the app running for live feeds.
2. Paste the queries from `powerbi/power-query.m` (Transform data › Blank Query › Advanced Editor).
3. Add the Years table, relationships and measures from `powerbi/dax-measures.dax`.
4. Build the pages in `powerbi/dashboard-layout.md` (National overview, Pollution map, District drill-down, AI model accuracy, Field tests).

Feeds: `/api/powerbi/Samples.csv`, `DistrictYear.csv`, `ParamLimits.csv`, `Backtest.csv`, `ModelMetrics.csv`,
`StripAccuracy.csv`, `FeatureImportance.csv`, `Tests.csv`, `export.zip`. Tests.csv in sample-data holds 5 demo tests made from the demo photos.

## Data source and licence
**Central Ground Water Board (CGWB)**, Ministry of Jal Shakti, Government of India: groundwater-quality results of its monitoring
wells, 2019–2024 (https://cgwb.gov.in/en/node/1852). Public Government of India data under the National Data Sharing and
Accessibility Policy (NDSAP); cite CGWB when reusing it. The six tables were taken unmodified from the open project
*India Groundwater Quality & Monitoring Map* (https://github.com/AveerSingh/groundwater-india; code MIT, derived data CC BY 4.0),
with SHA-256 checksums. Limits: Bureau of Indian Standards, IS 10500:2012 *Drinking Water – Specification* (with amendments).
WQI method: Brown et al. (1972), Tiwari & Mishra (1985). See `data/README.md`.

## Project layout
```
app.py            Flask web app (pages, JSON API, Power BI feeds)
vision.py         image processing: test strip + turbidity cup
aquagar.py        AI models: features, hidden-risk, WQI, verdict
groundwater.py    loads and cleans the CGWB data, IS 10500 limits, WQI
train.py          trains everything and measures accuracy -> reports/accuracy.txt
export.py         tables for Power BI
charts.py         small server-side SVG charts (no internet needed)
demo/synth.py     photo simulator used for the accuracy test; demo/photos = sample photos
data/cgwb/        the six CGWB CSV files + SHA256SUMS
powerbi/          power-query.m, dax-measures.dax, dashboard-layout.md, sample-data/
screenshots/      screenshots of every page
```

## Privacy
Photos and test results stay in `instance/` on your computer. Delete that folder to wipe them. Nothing is sent anywhere.
