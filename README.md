# Skin-lesion classification: does class weighting help, and can the probabilities be trusted?

A ResNet-18 is trained from scratch on **DermaMNIST** (10,015 dermoscopy images,
7 diagnoses, 28×28 pixels) and evaluated the way a clinical tool should be:
not only "how often is it right" but "when it says 90 %, is it right 90 % of
the time", and "how many lesions that need referral does it miss".

One question is tested: the dataset is dominated by benign nevi (67 % of
images). **Does weighting the loss so that every class counts equally help the
rare, dangerous classes, and what does it cost?**

## Results

Held-out test split (n = 2,005), used once, after all choices were fixed on the
validation split. Values are the mean ± SD over 3 training seeds.
Full per-run numbers and bootstrap intervals: [`results/results.json`](results/results.json).

| | No weighting | Inverse-frequency weighting |
|---|---|---|
| Accuracy | **0.772 ± 0.004** | 0.653 ± 0.008 |
| Balanced accuracy (mean per-class sensitivity) | 0.522 ± 0.028 | **0.621 ± 0.001** |
| Macro AUC (one-vs-rest) | **0.936 ± 0.002** | 0.916 ± 0.003 |
| Calibration error (ECE), raw | **0.027 ± 0.004** | 0.099 ± 0.002 |
| Calibration error (ECE), after temperature scaling | **0.019 ± 0.006** | 0.047 ± 0.006 |
| Negative log-likelihood, after temperature scaling | **0.593 ± 0.005** | 0.846 ± 0.030 |

Test-set uncertainty for a single run (seed 0, no weighting, 95 % bootstrap
interval over test cases): accuracy 0.771 [0.754, 0.790], macro AUC 0.937 [0.928, 0.945].

Sensitivity per diagnosis (mean of 3 seeds):

| Diagnosis | Test cases | No weighting | Inverse-frequency weighting |
|---|---|---|---|
| Actinic keratoses / intraepithelial carcinoma | 66 | 0.43 | 0.59 |
| Basal cell carcinoma | 103 | 0.56 | 0.61 |
| Benign keratosis-like lesions | 220 | 0.46 | 0.53 |
| Dermatofibroma | 23 | 0.22 | 0.39 |
| **Melanoma** | 223 | 0.39 | **0.63** |
| Melanocytic nevi | 1,341 | 0.93 | 0.68 |
| Vascular lesions | 29 | 0.68 | 0.92 |

![Reliability diagram](results/reliability.png)

### What this shows

- **Weighting trades overall accuracy for rare-class sensitivity.** Melanoma
  sensitivity rises from 0.39 to 0.63, while accuracy falls from 0.77 to 0.65
  because many nevi are now called something else.
- **Weighting makes the probabilities less trustworthy.** The weighted model is
  clearly overconfident (points below the diagonal). Temperature scaling halves
  its calibration error but does not bring it to the level of the unweighted model.
- **Headline accuracy hides the clinical problem.** The unweighted model is the
  "better" model by accuracy and AUC, yet it misses about 6 in 10 melanomas at
  its default decision.
- Neither model is good enough for clinical use. At 28×28 pixels most
  dermoscopic detail is gone; this is a methods demonstration.

### Referral operating point (provisional)

The seven probabilities are collapsed to one decision, "refer or not", by
summing the probabilities of melanoma, basal cell carcinoma and actinic
keratosis / intraepithelial carcinoma.

| At a threshold of 0.5 | No weighting | Inverse-frequency weighting |
|---|---|---|
| Sensitivity for lesions needing referral (392 test cases) | 0.54 ± 0.07 | 0.72 ± 0.00 |
| Specificity | 0.94 ± 0.02 | 0.80 ± 0.01 |
| Share of all lesions referred | 0.16 | 0.30 |

**The 0.5 threshold is a placeholder, not a recommendation**, and the grouping
of classes is provisional. A screening threshold should be set from a target
sensitivity on the validation data (`skinlesion/clinical.py`); that rule has
not been written yet.

## Method

- **Data:** DermaMNIST from MedMNIST v2, official train/val/test split
  (7,007 / 1,003 / 2,005), file checksum verified on load.
- **Model:** ResNet-18, no pretrained weights, stem adapted to 28×28 input.
- **Training:** AdamW, cosine learning-rate decay, 30 epochs, random flips and
  90° rotations. The epoch with the best validation macro AUC is kept.
- **Experimental variable:** class weighting (`none` vs `inverse_frequency`),
  3 seeds each. Everything else is identical and comes from `config.toml`.
- **Calibration:** temperature scaling (Guo et al. 2017), fitted on validation data.
- **No test-set leakage in the analysis:** epoch selection, temperature and
  referral threshold are all fixed on validation data before the test split is read.

## Limitations

- **Possible lesion-level leakage in the benchmark split.** The source dataset
  (HAM10000) contains several images of the same lesion. Whether the official
  MedMNIST split keeps them in one partition was not verified here. No
  byte-identical image appears in more than one split, but near-duplicates of
  the same lesion could, which would make every number above optimistic.
- 28×28 images; a single dataset; no external validation.
- 3 seeds give only a rough idea of training variability.
- Results on Apple MPS are not guaranteed to be bit-identical between runs.
- Research and portfolio work. Not a medical device and not for clinical use.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p data
curl -L -o data/dermamnist.npz "https://zenodo.org/records/10519652/files/dermamnist.npz?download=1"

python -m unittest discover -s tests -v
python -m skinlesion.train --config config.toml --class-weighting none --seed 0 --out runs/none_s0
python -m skinlesion.train --config config.toml --class-weighting inverse_frequency --seed 0 --out runs/invfreq_s0
# ...seeds 1 and 2 likewise, then:
python -m skinlesion.evaluate --runs-root runs --out results
```

One run takes about 6 minutes on an Apple M4.

The 15 unit tests need no dataset and no downloaded weights. They run in GitHub Actions on every push and pull request (`.github/workflows/tests.yml`, Python 3.11, CPU builds of the pinned torch and torchvision).

The 15 unit tests need neither the dataset nor a GPU: they check the metrics,
temperature scaling, referral counts, preprocessing and model shape against
hand-computed values on synthetic arrays. They run on every push and pull
request (`.github/workflows/tests.yml`). They do not retrain or re-evaluate
anything, so they say nothing about the numbers in the results tables.

## Data and licence

The images are not included in this repository. DermaMNIST is distributed by
MedMNIST under **CC BY-NC 4.0** (non-commercial); it is derived from HAM10000.

- Yang et al. (2023). MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*.
- Tschandl, Rosendahl, Kittler (2018). The HAM10000 dataset. *Scientific Data*.
- Guo et al. (2017). On Calibration of Modern Neural Networks. *ICML*.
