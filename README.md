<p align="center">
  <img src="visualizations/banner.svg" alt="Animated project banner" width="100%"/>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=22&duration=3000&pause=1000&color=2563EB&center=true&vCenter=true&width=800&lines=Turning+2M+messy+transactions+into+decisions;Testing+the+brief+against+the+data;Recommendations+in+rupees" alt="Typing animation"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/pandas-EDA-150458?logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/status-submitted-brightgreen"/>
</p>

# EDA Capstone: Indian E-Commerce Transaction Analysis

Exploratory data analysis of 2,030,000 raw e-commerce transactions (January 2022 to December 2024) for the PG-DBDA Statistics & Data Insights module at C-DAC Kharghar.

## Project structure

```
eda-capstone/
├── data/                         raw and cleaned CSVs (not committed)
├── notebooks/capstone-eda.ipynb  analysis notebook
├── scripts/data_cleaning.py      cleaning pipeline
├── reports/cleaning_log.json     row counts for every cleaning step
├── visualizations/               saved charts and banner
├── .gitignore
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install pandas pyarrow matplotlib seaborn jupyter scipy
```

Place the raw file at `data/ecommerce-transactions-raw.csv`. It is not committed because of its size.

## Run the cleaning pipeline

From the repo root:

```bash
python scripts/data_cleaning.py data/ecommerce-transactions-raw.csv data/ecommerce-transactions-cleaned.csv reports/cleaning_log.json
```

This writes the cleaned CSV and a JSON log of every cleaning step.

## Run the analysis

Open `notebooks/capstone-eda.ipynb` and run all cells. The notebook reads the cleaned CSV from `data/`.

## Key findings

- **Cleaning:** 30,000 duplicate transaction IDs and 90,718 rows with zero or negative prices or quantities were removed, leaving 1,909,282 rows.
- **Returns:** the return rate is flat at about 15% across years and categories. Differences by category (p = 0.41) and by state (p = 0.27) are not statistically significant.
- **Delivery:** delivery days are spread evenly from 3 to 15, and the on-time share is about 38% in every state.
- **Payment:** about 16.7% of orders have no payment mode; each recorded mode is also about 16.7%.
- **Revenue:** Maharashtra and Delhi together make up 27% of revenue, not the 60% stated in the brief.
- **Shipping:** the raw file has no positive shipping costs (99.5% zero, 0.5% negative), so shipping cannot be analysed.

## Data limitations

Several claims in the project brief do not appear in this file. The report states where the data differs from the brief.