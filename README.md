# Disease-Prediction-

This repository contains a small end-to-end project for training and serving classifiers that predict
Heart Disease, Diabetes, and Breast Cancer from structured medical datasets. The code trains multiple
classifiers, saves the best models and scalers, and includes a minimal Flask web app to make live predictions.

**What it includes**
- **Datasets**: CSVs in the `Datasets/` folder (heart, diabetes, breast cancer).
- **Training pipeline**: `train.py` trains models, saves them to `saved_models/`, and writes a results CSV to `results/`.
- **Model utilities**: `model.py` and `dataset.py` contain training and data-loading helpers.
- **Web apps**: `app.py` and `app_flask.py` are two slightly different Flask frontends for making predictions using saved models.

**Requirements**
- Python 3.8+ recommended.
- Install dependencies using the provided requirements file:

	PowerShell
	```powershell
	python -m venv venv
	.\\venv\\Scripts\\Activate.ps1
	pip install -r "Requirements · TXT"
	```

**Datasets**
- Place or verify datasets in the `Datasets/` folder. This repo includes:
	- `breast-cancer-wisconsin-data_data.csv`
	- `diabetes.csv`
	- `heart.csv`

**Quick start**
- Train models and produce results summary:

	```powershell
	python train.py
	```

- Start the Flask web app (example):

	```powershell
	python app_flask.py
	# or
	python app.py
	```

	Then open `http://localhost:5000` in your browser.

**Where outputs go**
- Saved models and scalers: `saved_models/` (created by `train.py`).
- Results summary CSV: `results/results_summary.csv`.

**Key scripts**
- `train.py`: Full training pipeline — loads datasets, trains several classifiers, saves models/scalers, and writes a results CSV.
- `dataset.py`: Dataset loading and preprocessing utilities.
- `model.py`: Model definitions, training helpers, evaluation and selection logic.
- `app.py`, `app_flask.py`: Flask-based web UIs that load pickled models from `saved_models/` and expose a prediction form.
- `main.py` / `app_flask.py`: Small helpers / alternate app entry points (see file headers for details).

**Notes & next steps**
- If a model is not found when using the web app, run `python train.py` first to produce the `saved_models/` files.
- Consider standardizing the requirements filename to `requirements.txt` if you plan to share or deploy this project.
- Optional: add a small `visualization.py` to plot metrics from `results/results_summary.csv` (the training output mentions this helper).

If you want, I can also:
- Create a normalized `requirements.txt` from the environment.
- Add a short example of how to call the saved models from a script or a curl command to the README.
