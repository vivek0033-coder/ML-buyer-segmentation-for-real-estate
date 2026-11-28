# Buyer Segmentation and Investment Profiling

Machine learning based segmentation of real estate buyers for Parcl Co. Limited.
K-Means and Ward hierarchical clustering on client attributes joined with purchase behaviour.

## Project structure

```
data/raw/            clients.csv, properties.csv (input)
data/processed/      segmented clients, segment profiles, k selection, metrics (generated)
models/              fitted K-Means model, scaler and feature names (generated)
notebooks/           01_eda.ipynb (exploration), 02_modeling.ipynb (clustering walkthrough)
src/                 data_prep, features, clustering, profiling, train, make_figures
app/streamlit_app.py Streamlit dashboard
report/              research paper (.docx) and figures
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python -m src.train              # clean, encode, cluster, save outputs
python -m src.make_figures       # optional: regenerate report figures
streamlit run app/streamlit_app.py
```

The dashboard trains the model automatically if `data/processed` is empty.

## Pipeline

1. Cleaning: label normalisation, duplicate check, missing values, two date-of-birth formats parsed into age, price text converted to numbers.
2. Features: purchases of sold units aggregated per client (units, total spend, average price, office share).
3. Encoding and scaling: one-hot encoding for categorical fields, StandardScaler for numeric fields, log transform of spend. Region is label-encoded for reference and kept out of the distance matrix.
4. Models: K-Means (primary) and Ward hierarchical clustering (validation).
5. Selection: elbow, silhouette, Davies-Bouldin, Calinski-Harabasz and agreement (ARI) for k = 2 to 10. Final k is set in `src/config.py` (`N_CLUSTERS`).
6. Interpretation: per-cluster profiles and behaviour-based segment names.

## Result summary

| Segment | Clients | Avg units | Avg spend | Note |
|---|---|---|---|---|
| Premium Apartment Buyers | 760 | 3.7 | $1.48M | Highest unit price |
| Office-Focused Buyers | 607 | 3.5 | $1.16M | 36% office units, lowest satisfaction |
| Value Apartment Buyers | 582 | 3.4 | $0.97M | Lowest price, most international |
| Portfolio Accumulators | 51 | 7.3 | $2.40M | Multi-unit buyers, highest satisfaction |

Segments are separated by purchase behaviour. Purpose, loan use, client type, referral channel and country are not significantly different across segments. Silhouette is 0.125, so segments overlap. See the research paper for details and limitations.
