# 30-year CVD mortality risk prediction (NHANES)

## Files

| File | Purpose | Output |
| :--- | :--- | :--- |
| `code/data_preparation_final.ipynb` | Prepares the NHANES data | `complete_imputed_dataset.csv` |
| `code/analysis.ipynb` | Fits and validates the models | `results.pkl` |
| `code/functions.py` | Analysis functions used by the notebooks | |
| `code/create_tables_and_figures.py` | Makes the tables and figures of the paper | `paper_tables_and_figures.zip` (tables, figures and repetitions) |
| `requirements.txt` | Python packages | |

## Data

The data are public: [NHANES 1988-2018 on figshare](https://figshare.com/articles/dataset/NHANES_1988-2018/21743372).
The notebooks read them from one folder in Google Drive, `MyDrive/NHANES_data/`. To use another folder, change
`DATA_DIR` in the first code cell of `analysis.ipynb`.

## How to run (Google Colab)

1. **Analysis.** Open `analysis.ipynb`, upload `functions.py` with the Files icon on the left, and choose *Run all*.
   `results.pkl` is downloaded at the end. For a quick check that every cell works, set `FAST_TEST = True` first; those
   numbers are not valid and are saved as `results_fast_test.pkl`.
2. **Tables and figures.** In the same session, upload `create_tables_and_figures.py` and run this in a new cell:

   ```
   %run create_tables_and_figures.py
   ```

   To do this later, open an empty notebook, upload `functions.py`, `results.pkl` and `create_tables_and_figures.py`,
   run `!pip install -q lifelines==0.30.0`, and then the same line.

Colab deletes its files when the session ends, so keep the downloaded copies.

`results.pkl` contains participant-level data. Do not share it; it can be recreated with `analysis.ipynb`.
