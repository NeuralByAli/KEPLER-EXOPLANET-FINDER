# Exoplanet Finder | NeuralByAli

Can a small 1D CNN distinguish confirmed planetary transits from catalogue false positives in Kepler photometry? Open `dashboard/Mission-Control.html` in a browser to inspect the 59 test stars offline. Try **Next error**, then switch to **Full orbit** to look for a second dip.

![Mission control dashboard](assets/mission-control.png)

## Repository layout

| Directory | Contents |
|---|---|
| data/raw/ | NASA catalogue and filtered Kepler light curve archive |
| data/processed/ | Two-view CNN input arrays |
| src/ | Data collection, preprocessing, model training and dashboard generation |
| models/ | Trained PyTorch checkpoint |
| dashboard/ | Standalone interactive HTML and source template |
| results/ | Per-star predictions, splits and test metrics |
| tests/ | Reproducibility and checkpoint tests |
| assets/ | Dashboard screenshot |

## Mission control

Open `dashboard/Mission-Control.html` in a modern browser. All data and model weights are embedded. The 12-second scan is an accelerated display of a known signal. Use Play if reduced motion is enabled. Pause, drag the timeline, switch between the local and full orbit or choose Next error to jump to a catalogue disagreement.

- The dial shows timing in orbital cycles, with phase zero at conjunction. It makes no claim about the geometry of the system.
- The main chart shows the CNN inputs in parts per million before the asinh transform. Amber boundaries mark the catalogue duration. The cursor interpolates between bins.
- The separate rolling monitor replays good Q2 observations in order, normalised to the median. BKJD is the Kepler time coordinate in days. The two panels use different time axes. The moving trace scales vertically within its 180-point window.
- Javascript evaluates the saved weights on the full pair of curves when a target loads. The scan delays the alert for presentation. The heatmap shows first-layer ReLU outputs scaled to the peak for each star. These are filter responses, not feature importance.
- The match indicator compares a score cut at 0.5 with the archive disposition. A positive call alone does not establish a discovery.

## Pilot results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| CNN | 71.2% | 70.3% | 81.3% | .754 | .744 |
| Depth-only logistic regression | 69.5% | 67.5% | 84.4% | .750 | .631 |

The CNN recovered 26 of 32 planets and rejected 16 of 27 false positives at a fixed 0.5 threshold. It got one more star right than the baseline and missed one more planet. This small test set cannot establish a reliable advantage. Scores are uncalibrated. False positives include multiple causes. No separate eclipsing-binary performance claim is warranted.

## Reproduce locally

Use Python 3.12 in a fresh virtual environment. The cleaned observations are bundled. From this directory run

    python -m pip install -r requirements.txt
    python -m src.train
    python -m src.report
    python -m unittest discover -s tests

Training overwrites the model checkpoint in models/, predictions and metrics in results/, and the processed views in data/processed/. The report reads those predictions and arrays in matching row order. PyTorch CPU was used. Numerical results may vary by platform. For an optional fresh download, run python -m src.fetch in a copy of the folder before training. It replaces curves.npz and requires network access. Availability can change.

## Data and method

1. [NASA Exoplanet Archive cumulative KOI snapshot](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration,koi_fpflag_ss+from+cumulative&format=csv) saved as koi.csv. Filter to confirmed and false positive events with periods 1–15 days and durations 1–10 hours. Keep the first eligible KOI by name per star, sample 180 per class with seed 42.
2. [Kepler long-cadence photometry from MAST](https://archive.stsci.edu/kepler/publiclightcurves.html), Q2, file stamp 2009259160929. Of 360 requested stars, 292 had accessible observations with at least 2,500 finite, quality-zero samples. curves.npz maps KOI names to time in BKJD and PDCSAP flux. Credit NASA Kepler, MAST at STScI and the NASA Exoplanet Archive at Caltech/IPAC.
3. Divide flux by a 97-sample rolling median. Align repeated events using catalogue period and epoch. Compute 64 median bins per view, covering the full orbit and up to two event durations on each side. Interpolate gaps, extending edge values. Scale with asinh to compress large variations. The model sees two brightness channels. No disposition flags enter the features.
4. Stratify by class into 175 training, 58 validation and 59 test stars. Fit two convolution and pooling stages with a dense classifier using Adam. Choose the lowest validation loss over 60 epochs (epoch 9 here). Compare against logistic regression using the central eight local bins to estimate depth.
5. This is candidate vetting using known timing. Real surveys have different class proportions. Short-period selection, single-quarter noise and catalogue selection bias limit generalisation. A stronger follow-up would reserve an independent cohort, combine quarters and test a blind period search.

Related work: [Shallue & Vanderburg, 2018](https://arxiv.org/abs/1712.05044). This compact model uses a different architecture and sample.
