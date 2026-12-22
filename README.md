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
3. **Valuation model** – a separate model predicts a baseline price from property
   details (size, bedrooms, age, etc.) and location. It is trained on about
   17,300 home sales in King County, WA (Seattle area) and tested on 4,300 more.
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
| Defect detector | mAP@50, all 5 classes | 0.355 |
| Defect detector | mAP@50, without `stairstep_crack` | ~0.19 |
| Defect detector | Recall, all 5 classes | 0.34 |
| Valuation model | R² | 0.879 |
| Valuation model | avg. error (MAPE) | 13.2% |

In plain terms: the detector picks up some defects but misses most of them. It
found about 18% of the labeled mold and water seepage in validation. The overall
detector score is also inflated by `stairstep_crack`, which had only one
validation example. The valuation model was
trained on older sales and tested on the most recent 20%, which it had not seen.

### Does location matter?

Yes. I trained the same model with and without location on the King County sales:

| Model | R² | avg. error (MAPE) |
|-------|----|-------------------|
| Home details only | 0.713 | 23.1% |
| With location (used in the pipeline) | 0.879 | 13.2% |
| Also with the county's condition rating | 0.881 | 12.9% |

"Location" means coordinates plus the typical home and lot size of the 15 nearest
neighbors. The county's condition rating added very little, so how much condition
really affects price is still an open question for this project.

My first valuation model used a small dataset with almost no location data and
reached an R² of about 0.65. An earlier test on California Housing data also
showed a gain from adding coordinates (R² 0.684 to 0.848). These scores come from
different datasets, so they can't be compared directly with the table above.

---

## Try it

**1. Set up** (once):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get the data.** Download the home sales from Kaggle (this needs a Kaggle API
token):

```bash
python -m scripts.download_data --slug harlfoxem/housesalesprediction --out "$PWD/data/raw/king-county"
```

For the defect photos, download version 3 of the
[Building Defect dataset](https://universe.roboflow.com/building-defect/building-defect-5yuza/dataset/3)
in YOLOv8 format and unzip it into `data/raw/building-defect/`.

**3. Train the models.** Trained weights aren't stored in this repo, so do this
before running the pipeline:

```bash
python -m src.train_detector --epochs 50     # took about 2.5 hours on an M4
python -m src.train_valuation_kc             # takes seconds
```

The detector defaults to Apple GPUs. Add `--device cpu` or `--device 0` (NVIDIA)
on other machines.

**4. Run each piece:**

```bash
# detect defects in a single photo (saves an annotated image to outputs/)
python -m src.detect data/raw/building-defect/test/images/<some_photo>.jpg

# turn a photo into a condition profile + severity score
python -m src.features data/raw/building-defect/test/images/<some_photo>.jpg

# the full pipeline: photo + a property → adjusted value
python -m src.pipeline --photo <some_photo>.jpg --row 0

# or describe your own home (King County, WA only)
python -m src.pipeline --photo <some_photo>.jpg --lat 47.61 --long -122.33 \
    --sqft_living 1800 --sqft_lot 5000 --bedrooms 3 --bathrooms 2 --yr_built 1975
```

**Run the earlier experiments** (optional):

```bash
python -m src.train_valuation        # first price model, on housing.csv
python -m src.train_valuation_geo    # California location test
```

---

## Project files

The main files, and what each one does:

- **config.yaml** – central settings: the defect classes, severity weights, and the discount knob.
- **requirements.txt** – the Python packages the project needs.
- **data/housing.csv** – property details and prices used by the first valuation model.
- **data/raw/building-defect/** – the defect photos (not included in the repo; downloaded separately).
- **src/detect.py** – runs the detector on a single photo and saves an annotated image.
- **src/features.py** – turns the detections into a condition score.
- **src/train_detector.py** – fine-tunes the YOLO detector on the defect dataset.
- **src/train_valuation_kc.py** – trains the price model used by the pipeline.
- **src/train_valuation.py** – the first price model, kept for reference.
- **src/train_valuation_geo.py** – the California location experiment.
- **src/pipeline.py** – the full pipeline: a photo plus property details in, an adjusted value out.
- **scripts/download_data.py** – downloads a dataset from Kaggle.
- **scripts/download_roboflow.py** – downloads a box-labeled dataset from Roboflow.

---

## Limitations

- **The detector is an early model.** It misses most labeled defects, and it was
  validated on only 29 images, so its scores are rough.
- **The damage→price link is an assumption, not learned from data.** The defect
  photos have no sale prices attached, so the discount (up to 35% at max
  severity) is a hand-set rule. Replacing it with a data-driven relationship is
  the biggest future improvement.
- **Prices are from 2014–2015 and cover King County, WA only.** The model can't
  value homes elsewhere or at today's prices.
- **It doesn't use comparable sales or market trends** the way an appraiser would.
- The property and defect data come from different sources, so the two halves
  aren't yet trained on the *same* buildings.

---

## Where it's headed

- **Current prices** – retrain on up-to-date sales records from the King County
  Assessor, and add comparable sales.
- **Video input** – walk around a property, capture footage, and pool defect
  signals across every frame instead of relying on a few photos.
- **A better detector** – more labeled images and longer training.
- **Learned damage pricing** – once photo-and-price data is available, learn how
  much each defect actually affects value instead of assuming it.

---

## Credits

- Defect image dataset: **"Building Defect"** via Roboflow Universe (CC BY 4.0).
- Home sales: **House Sales in King County, USA** (Kaggle).
- First price model: **Housing Prices** dataset (Kaggle).
- Location experiment: **California Housing** dataset (via scikit-learn).
- Detection built on **Ultralytics YOLO**; valuation on **XGBoost**.
