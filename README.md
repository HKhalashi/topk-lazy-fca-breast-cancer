# Top-k Lazy FCA with Interval Pattern Structures

This repository contains the implementation and experiments for a Top-k Lazy FCA classifier using numerical interval pattern structures on the Breast Cancer Wisconsin (Diagnostic) dataset.

## Dataset

The dataset is loaded through `scikit-learn`; no manual dataset download is required. It contains 569 observations and 30 numerical input features. Labels are encoded in this project as benign = 0 and malignant = 1.

## Repository contents

- `notebooks/TopK_Lazy_FCA.ipynb` — the project notebook with data inspection, method development, experiments, results and diagnostic analysis.
- `src/lazy_fca.py` — reusable implementation of interval operations, candidate scoring, Top-k prediction and cross-validation evaluation.
- `run_experiments.py` — command-line entry point for the vanilla-style and modified Lazy FCA cross-validation experiments.
- `tests/test_lazy_fca.py` — basic tests for interval operations, coverage, candidate metrics and prediction.
- `requirements.txt` — Python package dependencies.
- `reports/` — final report and presentation files.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter notebook
```

Open `notebooks/TopK_Lazy_FCA.ipynb` and run the cells from top to bottom.

## Run the main Lazy FCA experiments from Python

From the repository root:

```bash
python run_experiments.py
```

The script writes fold-level and summary CSV files to `results/`. It evaluates the vanilla-style numerical adaptation and the modified Lazy FCA method for k = 1, 3, 5 and 10. The notebook contains the additional conventional-model comparisons, parameter tuning, runtime analysis and interpretability experiments.

Run the basic tests with:

```bash
python -m unittest discover -s tests
```

## Method outline

1. Represent each numerical object by its feature values.
2. Form interval patterns using coordinate-wise lower and upper bounds.
3. For each training observation, find its nearest same-class group after standardization and construct an interval candidate that also contains the query.
4. Count covered same-class observations (supporters) and opposite-class observations (opposers).
5. Rank candidates using precision multiplied by locality, where locality penalizes wide intervals relative to the training-fold feature ranges.
6. Sum the scores of the top-k candidates separately for each class and predict the class with the larger total.

All scaling and feature-range calculations used by the classifier are fitted or computed from the relevant training fold only.

## Experimental notes

The vanilla implementation is a numerical adaptation of the reference method for this all-numerical dataset. In the reported main comparison, conventional baseline hyperparameters were selected using nested cross-validation, whereas Lazy FCA used fixed settings selected in earlier exploratory validation. The two tuning procedures are therefore not fully matched.
