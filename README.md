# Network model reduction and identifiability workflow for chronic colitis

Code and results for a six-state ordinary differential equation model of mucosal injury, inflammation, damage and repair, fitted to public transcriptomic data from a mouse model of chronic dextran sulfate sodium (DSS) colitis. The workflow combines likelihood-ratio model reduction, profile-likelihood identifiability analysis, global sensitivity analysis with an analytical elasticity check, a held-out validation signature, and a single-profile analogue of the derived resolution index in a human infliximab cohort.

## Data

Public Gene Expression Omnibus series, not redistributed here (the download script fetches them):

- GSE42768: mouse colon, acute and chronic DSS colitis (fitting and held-out validation)
- GSE16879: human mucosal biopsies before infliximab (clinical check)

Processed signature scores used for fitting are in `data/processed/`.

## Setup

Python 3.14.3 with the pinned packages:

```
pip install -r requirements.txt
```

## Run order

Run from the repository root. Outputs are written to `results_v2/` (and `results/` for the clinical check). The fit, reduction and profile steps are computationally heavy and use all but half of the available cores by default (`--jobs` changes this).

```
python -m src.data.download
python -m src.data.preprocess
python -m src.model.reduce_dss
python -m src.analysis.profile_dss --model both --points 10
python -m src.analysis.sensitivity_dss --model both
python -m src.analysis.elasticity_dss
python -m src.analysis.holdout_dss
python clinical_rri.py
python -m src.figures_nm.fig_model
python -m src.figures_nm.fig_results
```

`src.model.reduce_dss` fits the full model and then performs the backward-elimination reduction. `src.model.fit_dss` is the stand-alone fit of the full model.

## Reported numbers

`src/summary/collect.py` reads the result files and returns every number reported in the article:

```python
from src.summary.collect import collect
N = collect()
```

## Layout

- `src/model/`: ODE system, fitting, model reduction
- `src/analysis/`: profile likelihood, sensitivity analysis, elasticities, held-out validation, resolution capacity index
- `src/data/`: download and signature preprocessing
- `src/figures_nm/`: figure scripts
- `results_v2/`: fits, reduction path, profiles, sensitivity indices, held-out and theory results, figures
- `results/`: clinical cohort results
- `tests/`: signature preprocessing tests
