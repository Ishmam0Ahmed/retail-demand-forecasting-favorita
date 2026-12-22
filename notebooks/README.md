# Notebook

`retail_demand_forecasting_favorita.ipynb` is the Kaggle notebook that produced everything in `../results/`. It is saved with the outputs and figures of that run (41.6 min on 4 CPUs).

**Run it on Kaggle:** create a notebook → File → Import notebook → choose this file → Run All. It finds the data itself in this order:
1. a folder named in the `FAVORITA_DATA_DIR` environment variable (for running outside Kaggle);
2. competition data already attached under `/kaggle/input`;
3. `kagglehub.competition_download` (your Kaggle account must have accepted the competition rules once);
4. a local `data/` folder.

Everything is written to `outputs/` and zipped as `outputs.zip`. For a quick code check, set the environment variable `FAVORITA_DATA_DIR` if needed and `FAST_DEV_RUN=1` (fewer folds, origins and trees).

One fix was made after the run: the `group` column of `feature_importance.csv` (SHAP section) was misaligned, because pandas lines up Series by index. The code now maps groups by feature name. The SHAP values, the figure and the group shares were not affected. The saved table output in that cell shows the corrected table.
