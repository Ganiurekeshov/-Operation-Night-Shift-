# Deep Learning in Cybersecurity — Assignment 2

Authors: Ulagat Batyrbek, Gani Orekeshov, Abylay Medgat  
Group: CS-2430

## Project
Assignment 2: Operation Night Shift — Character-Level CNN for Phishing URLs and GRU for HDFS Log Anomalies.

## Environment and Installation
Python 3.10+ (trained on Google Colab T4 GPU; inference runs on CPU).

```bash
pip install -r requirements.txt
```

## Datasets (not included in the archive)
Place the datasets in `data/` (or in `Colab Notebooks/` when running in Google Colab):
1. **PhiUSIIL Phishing URL Dataset**: `PhiUSIIL_Phishing_URL_Dataset.csv` (from UCI ML Repository, ID 967).
2. **Loghub HDFS_v1** (`HDFS_v1.zip`, `preprocessed/` folder):
   - `Event_traces.csv`
   - `anomaly_label.csv`
   - `HDFS.log_templates.csv`

## Run Order
1. `part1_phishing.ipynb` — URL audit, domain split (`0/0/0` overlap), TF-IDF baseline + format check, CharCNN training, test evaluation, error analysis, and red-team test. Saves `models/cnn_url.pt`, `models/tfidf_baseline.joblib`, `models/url_thresholds.json`, `models/url_split_manifest.csv.gz`, and `redteam_urls.csv`.
2. `part2_logs.ipynb` — 150,000-block stratified sample, block split with seen/unseen check, Count+LogReg baseline, LogGRU with `pack_padded_sequence`, test evaluation (all & unseen), order test, and 3-block analysis. Saves `models/gru_hdfs.pt`, `models/hdfs_count_baseline.joblib`, `models/hdfs_thresholds.json`, `models/hdfs_split_manifest.csv.gz`, and `models/test_blocks_20.csv`.
3. `part3_handover.ipynb` — generates `predict.py`, runs it on `redteam_urls.csv` and `models/test_blocks_20.csv`, checks saved model sizes (`5.88 MB` total), and exports `requirements.txt`.

## Running `predict.py`
The script automatically detects whether the input CSV has a `url` column or an `events` column, loads the saved checkpoint and validation threshold on CPU, and outputs `score` (0–1) and `alert` (0/1):

```bash
python predict.py redteam_urls.csv -o redteam_urls_predicted.csv --models-dir models
python predict.py models/test_blocks_20.csv -o test_blocks_20_predicted.csv --models-dir models
```

## Reproducibility
- Random seed: `42` across all splits, models, and order test.
- Split manifests: `models/url_split_manifest.csv.gz`, `models/hdfs_split_manifest.csv.gz`.
- Saved thresholds: `models/url_thresholds.json`, `models/hdfs_thresholds.json`.
- Pinned versions: `requirements.txt`.
