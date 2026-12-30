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


## Results
5-fold patient-level cross-validation, slice-level metrics (mean ± std)

| Model | Recall | Precision | ROC AUC |
|---|---|---|---|
| Custom CNN | 0.606 ± 0.204 | 0.657 ± 0.083 | 0.561 ± 0.085 |
| MobileNetV2 | 0.952 ± 0.054 | 0.948 ± 0.033 | 0.988 ± 0.014 |
| EfficientNetB0 | 0.939 ± 0.082 | 0.934 ± 0.061 | 0.982 ± 0.028 |

![ROC curve](roc_mobilenet.png)
![Confusion matrix](confusion_mobilenet.png)
