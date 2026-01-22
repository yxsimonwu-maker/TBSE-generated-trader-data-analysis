TBSE-Generated Trader Data Analysis (Trader-Type Classification)

This repository contains the Threaded Bristol Stock Exchange (TBSE) simulator plus my additions for:
	1.	generating labeled experimental trade logs in batch, and
	2.	building baseline ML models to classify trader types from behavior (per-trader features) using XGBoost.

Upstream: TBSE by MichaelRol (MIT), an extension of Dave Cliff’s Bristol Stock Exchange (BSE).
My work: run_batch.py + classification scripts in batch_outputs/.

⸻

What’s included

TBSE (Upstream)
TBSE simulates a continuous double auction (CDA) market where different automated trading algorithms can be compared under a variety of market conditions. TBSE uses Python multi-threading so traders operate asynchronously, making execution-time effects matter.

Supported trader types in TBSE:
	•	ZIC, ZIP, GDX, AA, Giveaway (GVWY), Shaver (SHVR)

My additions (This project)
Goal: infer trader strategy type from transaction logs (trade tapes) using unleaky behavioral features.

Added files:
	•	run_batch.py — batch runner that:
	•	runs multiple trials per configuration
	•	sets a unique random seed each run
	•	saves output to clearly named CSVs in batch_outputs/
	•	batch_outputs/baseline_typeB.py — 3-class classifier (ZIC / GDX / AA)
	•	batch_outputs/baseline_typeA.py — binary classifier (AA vs GVWY)
	•	includes class imbalance handling (scale_pos_weight) and threshold tuning

⸻

Output data format
Each trades_*.csv contains one row per executed trade (example columns):
	•	t, price, qty
	•	aggressor, passive (trader IDs)
	•	aggressor_type, passive_type (labels from the simulator)
	•	microstructure context features (rolling stats, VWAP, imbalance, etc.)

For modeling, I convert trade-level logs into per-trader samples by aggregating a trader’s event history into a feature vector.

⸻

Features (unleaky)
All features are derived from observed logs only (no access to internal strategy parameters), e.g.:
	•	aggressiveness: aggressor ratio, buy/sell ratio
	•	timing: mean/std inter-arrival time, burstiness, trade rate
	•	order flow: net flow, flow imbalance, per-event normalized flow
	•	price behavior: mean/std/iqr/min/max, price entropy
	•	market context sensitivity: deviation from VWAP / rolling mean, volatility & imbalance summaries

⸻

Quick start

Requirements
python3 -m pip install -U pandas numpy scikit-learn xgboost

Run TBSE (Upstream usage)
TBSE can be run in three ways (schedule = number of each trader type; buyers=sellers):
	1.	From config.py
python3 tbse.py
	2.	From command line (6 integers)
python3 tbse.py [zic] [zip] [gdx] [aa] [gvwy] [shvr]
Example:
python3 tbse.py 0 0 5 5 0 0
	3.	From a CSV schedule file
python3 tbse.py filename.csv

⸻

Generate datasets (my pipeline)
Run 5 trials per configuration; outputs go to batch_outputs/:
python3 run_batch.py

Example output filename:
trades_B_mixed_sched_6-0-6-6-0-0__run01__seed123456.csv

⸻

Train classifiers (my pipeline)

3-class (ZIC / GDX / AA)
python3 batch_outputs/baseline_typeB.py

Binary (AA vs GVWY)
python3 batch_outputs/baseline_typeA.py

Both scripts print:
	•	label counts
	•	classification report
	•	confusion matrix
	•	top feature importances

⸻

Reproducibility
	•	Each run uses a unique seed (TBSE_SEED) and saves to a uniquely named CSV.
	•	Scripts aggregate across multiple runs and evaluate with a holdout split (default 90/10).

⸻

Recommended .gitignore
To avoid pushing large generated datasets:
batch_outputs/*.csv
trades.csv
transactions.csv
pycache/
*.pyc
.DS_Store

⸻

Attribution
This repository includes and extends upstream TBSE code:
	•	MichaelRol — Threaded Bristol Stock Exchange (TBSE)
	•	Dave Cliff (University of Bristol) — original Bristol Stock Exchange (BSE)

TBSE has been used in:
	•	Rollins & Cliff (2020)
	•	Cliff & Rollins (2020)

My contributions:
	•	experiment runner: run_batch.py
	•	trader-type classification baselines: batch_outputs/baseline_typeA.py, batch_outputs/baseline_typeB.py

⸻

License
Upstream TBSE is released under the MIT License (see LICENSE.md).
My additions are provided under the same license unless otherwise stated.
