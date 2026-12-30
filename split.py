from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

rows = []
for p in Path("data").rglob("*"):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    # patient ID comes from the folder name: PatMA... or PatNO... (PatBE is skipped)
    patient = next((x for x in p.parts[:-1] if x.startswith(("PatMA", "PatNO"))), None)
    if patient:
        rows.append((str(p), patient, int(patient.startswith("PatMA"))))

df = pd.DataFrame(rows, columns=["path", "patient", "label"])
assert len(df), "No images found. Check that the patient folders are inside data/"

# split patients, not images, so no patient appears in two sets
pts = df[["patient", "label"]].drop_duplicates()
train, temp = train_test_split(pts, test_size=0.3, stratify=pts.label, random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=temp.label, random_state=42)

for name, part in [("train", train), ("val", val), ("test", test)]:
    out = df[df.patient.isin(part.patient)]
    out.to_csv(f"{name}.csv", index=False)
    print(name, "patients:", len(part), "images:", out.label.value_counts().to_dict())
