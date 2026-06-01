# ISS model-based OGTT Calculator

神戸大学臨床糖尿病グループ

This Streamlit app fits an ISS model to OGTT glucose and insulin/IRI data and calculates:

- sigma
- si
- mDI = sigma × si
- Matsuda index
- Insulinogenic index
- Insulinogenic index × Matsuda index
- Insulinogenic index × 1 / fasting IRI
- AUC_IRI 0–120 / AUC_glucose 0–120 × Matsuda index

## Run locally

```bash
cd /Users/sakaguchikazuhiko/Downloads/iss_ogtt_streamlit_app
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Input columns for batch analysis

`subject, G0, G30, G60, G90, G120, I0, I30, I60, I90, I120`

Units:

- Glucose: mg/dL
- Insulin/IRI: μU/mL
