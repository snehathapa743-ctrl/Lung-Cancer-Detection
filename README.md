# Lung Cancer Detection
Classifies lung CT slices as normal or malignant, with Grad-CAM explanations.

**Educational project only. Not for medical diagnosis.**

## Data
IQ-OTH/NCCD Patient-Level Annotated dataset (Mendeley Data, DOI 10.17632/dhzdww85gy.1). Not included here.

## Run
    pip install -r requirements.txt
    python split.py
    python train.py
    streamlit run app.py

`python evaluate.py` compares three models and writes `results.md`.
`python three_class.py` trains the optional normal / malignant / benign model.

## Limitations
Small dataset from a single source; no external or clinical validation.
