# Real Estate Valuation from Photos

**Take a photo of a building → find the visible wear and tear → estimate what it's worth.**

This project is a computer-vision pipeline that looks at a photo of a property,
spots physical defects like cracks, mold, peeling paint, and water damage, and
uses how worn-down the building looks to adjust an estimate of its market value.

The idea: a property's condition affects its price, but judging condition
usually means hiring an inspector. This automates that "how run-down is it?"
judgment so anyone could get a condition-aware value estimate from a few photos.

> **Status: working prototype.** This is my first independent ML project. The
> full pipeline runs end to end, but the models are early versions — see
> [Limitations](#limitations) below.

---

## How it works

The system has two halves that do very different jobs, joined at the end:

```
   PHOTO ─────►  1. Detector  ─────►  2. Condition score
                 (finds defects)      (how bad is it, 0–1)
                                              │
                                              ▼
   PROPERTY  ──►  3. Valuation model  ──►  4. Adjusted value
   DETAILS        (baseline price)         (price minus condition discount)
```

1. **Detector** – a YOLO model (fine-tuned on ~2,500 labeled photos) draws boxes
   around visible defects: `crack`, `mold`, `peeling_paint`, `stairstep_crack`,
   `water_seepage`.
2. **Condition score** – those detections are boiled down to a single
   `damage_severity` number between 0 (pristine) and 1 (severely damaged).
3. **Valuation model** – a separate model predicts a baseline price from normal
   property details (size, bedrooms, bathrooms, amenities, etc.).
4. **Adjusted value** – the severity score discounts that baseline. A worse-looking
   building gets a bigger markdown.

The key design idea is that these are **two different problems** — "seeing"
damage (computer vision) and "pricing" a property (tabular regression) — so they
use two different models rather than forcing one model to do both.

---

## Results

Trained and tested on my machine (Apple M4):

| Part | Metric | Result |
|------|--------|--------|
| Defect detector | mAP@50 | ~0.35 |
| Valuation model | R² | ~0.65 |
| Valuation model | avg. error (MAPE) | ~21% |

In plain terms: the detector reliably spots the more obvious defects (water
damage, mold) and is weaker on thin cracks; the valuation model explains about
two-thirds of price variation from property features alone. Both are honest
first-version numbers, not final ones.

---

## Try it

**1. Set up** (once):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get the data.** The defect photos and property spreadsheet aren't stored in
this repo (they're large). Download the defect dataset and place `housing.csv`
under `data/`:

```bash
# defect images (Roboflow "Building Defect", CC BY 4.0):
#   download from the dataset page and unzip into data/raw/building-defect/
# property data:
#   place housing.csv in data/
```

**3. Run each piece:**

```bash
# detect defects in a single photo (saves an annotated image to outputs/)
python -m src.detect data/raw/building-defect/test/images/<some_photo>.jpg

# turn a photo into a condition profile + severity score
python -m src.features data/raw/building-defect/test/images/<some_photo>.jpg

# the full pipeline: photo + a property → adjusted value
python -m src.pipeline --photo <some_photo>.jpg --row 0
```

**Retrain the models** (optional):

```bash
python -m src.train_detector --epochs 50     # fine-tune the defect detector
python -m src.train_valuation                # train the valuation model
```

---

## Project files

The main files, and what each one does:

- **config.yaml** – central settings: the defect classes, severity weights, and the discount knob.
- **requirements.txt** – the Python packages the project needs.
- **data/housing.csv** – property details and prices used to train the valuation model.
- **data/raw/building-defect/** – the defect photos (not included in the repo; downloaded separately).
- **src/detect.py** – runs the detector on a single photo and saves an annotated image.
- **src/features.py** – turns the detections into a condition score.
- **src/train_detector.py** – fine-tunes the YOLO detector on the defect dataset.
- **src/train_valuation.py** – trains the property price model.
- **src/pipeline.py** – the full pipeline: a photo plus property details in, an adjusted value out.
- **scripts/download_data.py** – downloads a dataset from Kaggle.
- **scripts/download_roboflow.py** – downloads a box-labeled dataset from Roboflow.

---

## Limitations

- **The detector is an early model** (mAP ~0.35), trained on a small validation
  set. It finds obvious defects but misses subtle ones.
- **The damage→price link is an assumption, not learned from data.** There's no
  public dataset that pairs building photos with actual sale prices, so the
  discount (up to 35% at max severity) is a reasonable hand-set rule, not a
  fact the model learned. Replacing it with a data-driven relationship is the
  biggest future improvement.
- The property and defect data come from different sources, so the two halves
  aren't yet trained on the *same* buildings.

---

## Where it's headed

- **Video input** – walk around a property, capture footage, and pool defect
  signals across every frame instead of relying on a few photos.
- **A better detector** – more labeled images and longer training.
- **Learned damage pricing** – once photo-and-price data is available, learn how
  much each defect actually affects value instead of assuming it.

---

## Credits

- Defect image dataset: **"Building Defect"** via Roboflow Universe (CC BY 4.0).
- Property dataset: **Housing Prices** dataset (Kaggle).
- Detection built on **Ultralytics YOLO**; valuation on **XGBoost**.
