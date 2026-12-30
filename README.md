# 30-year CVD mortality risk prediction (NHANES)

Cox models for 30-year and 10-year cardiovascular mortality.

## Files

| File | Purpose |
| :--- | :--- |
| `data_preparation_final.ipynb` | Prepares the NHANES data |
| `analysis.ipynb` | Fits and validates the models |
| `functions.py` | Functions used by the analysis |
| `create_tables_and_figures.py` | Makes the tables and figures |
| `requirements.txt` | Python packages |

## Data

Public data: [NHANES 1988-2018 on figshare](https://figshare.com/articles/dataset/NHANES_1988-2018/21743372).
Save the files in Google Drive under `MyDrive/NHANES_data/`.

## How to run (Google Colab)

1. Run `data_preparation_final.ipynb` to create `complete_imputed_dataset.csv`, and save it in the same Drive folder.
2. Open `analysis.ipynb`, upload `functions.py`, and choose *Run all*. This saves `results.pkl`.
3. In the same notebook, upload `create_tables_and_figures.py`, remove the `#` from the last cell, and run it.

`results.pkl` contains participant-level data. Do not share it.
