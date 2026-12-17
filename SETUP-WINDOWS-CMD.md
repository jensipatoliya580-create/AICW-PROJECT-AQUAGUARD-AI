# Aquagar-AI: step-by-step setup in the Windows Command Prompt

This guide is for Windows 10 or 11. Type each command in **Command Prompt** (press Win+R, type `cmd`, press Enter).
Lines that start with `REM` are comments, so you don't need to type them.

> **Screening tool:** Aquagar-AI reads test strips and estimates risk. It does not replace a water-testing laboratory.

---

## Step 1: Install Python (one time only)

1. Download **Python 3.11 or 3.12** (64-bit) from https://www.python.org/downloads/windows/
2. On the first installer screen, tick **"Add python.exe to PATH"**, then click Install Now.
3. Check that it worked:

```cmd
python --version
pip --version
```

You should see `Python 3.11.x` or `3.12.x`. If you get *"python is not recognized"*, reinstall Python with the PATH box ticked.

---

## Step 2: Unzip the project

Put `Aquagar-AI.zip` in your Downloads folder, then run:

```cmd
mkdir C:\AquagarAI
cd /d C:\AquagarAI
tar -xf "%USERPROFILE%\Downloads\Aquagar-AI.zip"
cd Aquagar-AI
dir
```

`dir` should list `app.py`, `vision.py`, `aquagar.py`, `groundwater.py`, `train.py`, `export.py`, `charts.py`,
`requirements.txt`, `run.bat` and the folders `data`, `demo`, `models`, `templates`, `static`, `powerbi`, `reports`, `screenshots`.

---

## Step 3: Create a virtual environment and install the libraries

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The start of each line should now show `(.venv)`. **Every time you open a new Command Prompt**, run these two lines first:

```cmd
cd /d C:\AquagarAI\Aquagar-AI
.venv\Scripts\activate
```

Check that the libraries loaded (OpenCV is the image-processing library):

```cmd
python -c "import cv2, flask, pandas, sklearn; print('OpenCV', cv2.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__)"
```

---

## Step 4: Look at the real groundwater data (optional)

The Central Ground Water Board's lab results for 2019–2024 are already included in `data\cgwb\`.

```cmd
type data\README.md
python -c "import groundwater as g; d=g.dataset(); print(d.shape); print(d.groupby('year').unsafe.mean().round(3))"
```

You should see `(72279, ...)` and the share of unsafe wells per year (about 0.33 in 2019 to 0.54 in 2024; iron and
arsenic were only tested from 2023, which is why the later years look worse).

Check that the data files are the original ones (compare with `data\cgwb\SHA256SUMS`):

```cmd
certutil -hashfile data\cgwb\all_india_long_2024_coords_fixed.csv SHA256
```

---

## Step 5: Train the AI models and see how accurate they are

```cmd
python train.py
```

This takes about **3 to 6 minutes** (`python train.py --quick` takes 1 to 2 minutes with smaller photo tests). It:

1. cleans the 72,279 CGWB samples,
2. trains the hidden-risk and WQI models on 2019–2023 and tests them on 2024,
3. renders 1,300 turbidity-cup photos and learns the NTU calibration,
4. renders 400 strip photos from real 2024 samples and reads them back,
5. writes `reports\accuracy.txt`, the demo photos in `demo\photos\` and the Power BI tables.

It ends with a table like this:

```
Model                                                  Acc%  BalAcc  Recall   Prec     F1    AUC
AI: strip photo + location                             98.5    98.6    97.4   99.8   98.6  0.997
AI: strip photo + location + TDS pen (EC)              98.8    98.9    98.1   99.7   98.9  0.997
Baseline: strip limits only (no AI)                    98.2    98.4    96.7  100.0   98.3    -
```

Read the saved report again at any time:

```cmd
type reports\accuracy.txt
```

To retrain, just run `python train.py` again (it overwrites the models and the report).

---

## Step 6: Run the Flask app

```cmd
python app.py
```

You should see `Aquagar-AI running on http://127.0.0.1:5000`. Open that address in Chrome or Edge.
**Keep this window open** while you use the app, and press **Ctrl+C** to stop it.

To protect the API and Power BI feeds with a key, stop the app with Ctrl+C and start it like this:

```cmd
set AQ_API_KEY=MyWaterKey2026
set AQ_SECRET_KEY=any-long-random-text
python app.py
```

`set` only lasts for that Command Prompt window, so repeat it each time (or add the two lines to `run.bat` before `python app.py`).

---

## Step 7: Use the app

| Page | Try this |
|---|---|
| **Dashboard** | Click the year chips (2019 … 2024) and watch the map and the shares change |
| **Test water** | Pick the demo strip **high fluoride** (the state and district fill in by themselves), pick the cup **3NTU**, click **Analyse sample**. Then try **saline** with EC `7200`, and **safe** |
| **Result** | Look at the annotated photo: the yellow box is the strip the image processing found; the boxes below are the 6 pads it read. Compare the readings with `demo\photos\truth.csv` (the real lab values) |
| **My tests** | All your tests; delete the demo ones here |
| **District explorer** | Choose *Rajasthan* › *Barmer*, then *Punjab* › *Bathinda*, then *West Bengal* |
| **Model accuracy** | All accuracy numbers, confusion matrix, what drives the AI |

### Test a real strip

1. Buy a multi-parameter drinking-water test strip kit with pH, hardness, nitrate, chloride, fluoride and iron pads.
2. Copy the chart file and enter your kit's colours (pad order from the tip, levels, and the RGB colour of each chart block):

   ```cmd
   copy models\strip_chart.example.json models\strip_chart.json
   notepad models\strip_chart.json
   ```

   Restart `python app.py` after saving.
3. Dip the strip, wait the time on the bottle, lay it on **black paper or a dark table**, and photograph it from above in daylight (no flash, no shadow across the pads, strip filling at least half the photo width).
4. For turbidity: draw or print a black-and-white quadrant pattern (like a Secchi disk) on the bottom of a white cup, fill it to the same height each time, and photograph it from straight above.

Try the JSON API from a **second** Command Prompt (the app keeps running in the first one):

```cmd
cd /d C:\AquagarAI\Aquagar-AI
curl -F "strip=@demo\photos\strip-2-high-fluoride.jpg" -F "cup=@demo\photos\cup-2-3NTU.jpg" -F "state=Haryana" -F "district=Rohtak" http://127.0.0.1:5000/api/analyze
curl "http://127.0.0.1:5000/api/district?state=Rajasthan&district=Barmer"
```

If you set a key, add `-H "X-API-Key: MyWaterKey2026"` to the first command and `&key=MyWaterKey2026` to the second address.

---

## Step 8: Connect Power BI Desktop

1. Check that the feeds work (in a browser or CMD):

   ```cmd
   curl http://127.0.0.1:5000/api/powerbi/ModelMetrics.csv
   ```

2. *(Optional, for offline use)* The ready copy of every table is in `powerbi\sample-data\`. Or download the current tables:

   ```cmd
   mkdir C:\AquagarAI\powerbi-export
   curl -o C:\AquagarAI\powerbi-export\export.zip http://127.0.0.1:5000/api/powerbi/export.zip
   tar -xf C:\AquagarAI\powerbi-export\export.zip -C C:\AquagarAI\powerbi-export
   ```

3. Open the queries file to copy from:

   ```cmd
   notepad powerbi\power-query.m
   ```

4. In **Power BI Desktop**, go to **Home > Transform data**. For **each block** in the file: **New Source > Blank Query**, then **Advanced Editor**, paste the block, click Done, and rename the query to the name in the block's header. Do them in this order: `UseCsvFolder`, `ServerUrl`, `ApiKey`, `CsvFolder`, `fnGetTable`, `Samples`, `DistrictYear`, `ParamLimits`, `Backtest`, `ModelMetrics`, `StripAccuracy`, `FeatureImportance`, `Tests`.
   * Offline (the default in the file): `UseCsvFolder = true`, `CsvFolder = C:\AquagarAI\Aquagar-AI\powerbi\sample-data` (or `C:\AquagarAI\powerbi-export`).
   * Live: `UseCsvFolder = false`, `ServerUrl = http://127.0.0.1:5000`, and `ApiKey` = your key (or blank).
   * If Power BI asks about privacy levels, choose **Ignore privacy levels** (the data is local) or set the sources to *Organizational*. Then click **Close & Apply**.

5. Open the DAX file and add each item. Make `Years` with **Modeling > New table**, and the rest with **New measure** (put them in a `_Measures` table made with **Home > Enter data**):

   ```cmd
   notepad powerbi\dax-measures.dax
   ```

6. In **Model view**, add these relationships: `Samples[year] > Years[Year]` and `DistrictYear[year] > Years[Year]`.

7. Build the report pages from:

   ```cmd
   notepad powerbi\dashboard-layout.md
   ```

8. After new tests or retraining, click **Home > Refresh** in Power BI.

---

## Step 9 (optional): Use it from a phone on your Wi-Fi

So that field workers can photograph strips with their phone:

```cmd
set AQ_HOST=0.0.0.0
set AQ_API_KEY=MyWaterKey2026
python app.py
ipconfig
```

Phones then open `http://<your IPv4 address>:5000/test`, and the **Upload or take a photo** button opens the camera.
Allow Python through Windows Firewall when it asks. Keep it on a private network.

---

## One-click start after setup

`run.bat` does Steps 3, 5 and 6 for you (it trains only if `models\potability.joblib` doesn't exist yet). Next time you only need:

```cmd
cd /d C:\AquagarAI\Aquagar-AI
run.bat
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `python is not recognized` | Reinstall Python with "Add python.exe to PATH" ticked, then open a new CMD |
| `'activate' is not recognized` | You're not in the project folder: `cd /d C:\AquagarAI\Aquagar-AI` |
| `pip install` fails on OpenCV, scikit-learn or pandas | Use Python 3.11 or 3.12 (64-bit), then `python -m pip install --upgrade pip` and try again |
| `ImportError: DLL load failed` for cv2 | Install the Microsoft Visual C++ Redistributable (x64) from Microsoft, then reopen CMD |
| "Models not trained" at the top right | Run `python train.py`, then restart `python app.py` |
| Pages fail after upgrading scikit-learn | Run `python train.py` again (the saved models belong to the old version) |
| "No test strip found" | Use a dark, plain background, keep the whole strip in the photo, avoid glare and shadows |
| "No cup found" | Photograph from straight above with the whole cup in the frame, on a dark surface |
| Readings look wrong for your kit | Put your kit's chart colours in `models\strip_chart.json` (Step 7) |
| `Address already in use` / port 5000 busy | `set AQ_PORT=5050` then `python app.py`, and update `ServerUrl` in Power BI |
| Power BI says "access denied" or 401 | The `ApiKey` parameter must match `AQ_API_KEY` |
| Power BI map is empty | File › Options › Security › tick "Use Map and Filled Map visuals", then refresh |
| Training is slow | Use `python train.py --quick`, or close other programs (it uses every CPU core) |
