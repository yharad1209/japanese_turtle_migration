# Investigating the Relationship Between Sea Turtle Migration and Unprotected Marine Area

CSE 163 final project by Yu Harada.

This project uses the tracks of 12 female loggerhead sea turtles that nested in Japan and the WDPA protected areas data to answer three questions:

- **RQ1:** What proportion of the migratory pathways of the turtles fall outside of marine protected areas (MPAs)?
- **RQ2:** Does the speed of the turtles differ inside and outside of MPAs?
- **RQ3:** Can a random forest predict the speed of a turtle better than the speed of the step before it?

## Installation

You need Python 3.10 or newer. The report results were made with Python 3.14.

```bash
git clone https://github.com/yharad1209/japanese_turtle_migration.git
cd japanese_turtle_migration
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The data is already in this repository, so nothing needs to be downloaded. Keep these files in the same folder as the `.py` files and do not rename them:

- `Post-nesting migrations of loggerhead sea turtles nesting in Japan.csv`: tracking data (Movebank)
- `Post-nesting migrations of loggerhead sea turtles nesting in Japan-reference-data.csv`: reference data of each turtle (Movebank)
- `WDPA_WDOECM_Nov2026_Public_08dc9c42a7a3c6ac585e32233e750ed7cae1b6e392bd435cb28212a778764078.gdb`: protected areas geodatabase (WDPA). This is a folder, so do not unzip or move anything in it.

## Files

| File | Description |
|---|---|
| `eda.py` | Exploratory data analysis. Prints the checks of the raw data and saves the EDA figures. |
| `test_eda.py` | Tests for `eda.py`. |
| `analysis_1.py` | Data preparation, RQ1 and RQ2. `analysis_2.py` uses its functions. |
| `analysis_2.py` | RQ3. |
| `test_analysis.py` | Tests for `analysis_1.py` and `analysis_2.py`. |
| `report_results.ipynb` | Notebook that shows the tables and figures of RQ1 to RQ3 step by step. |
| `requirements.txt` | The libraries to install. |
| `results/` | The folder where all figures and tables are saved. It is created if it does not exist. |

## How to run

Run all commands from the project folder. Every run saves its files in `results/` and overwrites old ones. No figure windows open.

**1. Exploratory data analysis**

```bash
python eda.py
```

**2. RQ1 and RQ2** (about 3 minutes)

```bash
python analysis_1.py
```

Saves `rq1_table.csv`, `rq1_distances.png`, `rq1_map.png`, `rq2_summary.csv`, `rq2_turtles.csv` and `rq2_turtles.png`.

**3. RQ3** (about 3 minutes)

```bash
python analysis_2.py
```

Saves `rq3_predictions.csv`, `rq3_scores.csv`, `rq3_chosen.csv` and `rq3_predictions.png`.

**4. Tests** (a few minutes)

```bash
python test_eda.py
python test_analysis.py
```

Each test prints `passed`, and the last line is `all tests passed`.

**5. Notebook (optional)**

```bash
jupyter notebook report_results.ipynb
```

Choose **Kernel → Restart & Run All**. It takes about 4 minutes and gives the same results as the two analysis files. Open it from the project folder with the environment you installed above.

## Notes

- The random seed is fixed, so every run gives the same results.
- The code finds the data files next to the `.py` files, so no paths need to be changed.
- Warnings such as `RuntimeWarning` can be ignored.
