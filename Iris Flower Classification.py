from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load local file
file_path = Path(
    r"C:\Users\sugha\OneDrive\Desktop\New folder\Iris Flower Classification\Iris.csv"
)
df = pd.read_csv(file_path)

# 2. Normalize headers and drop non-feature ID columns
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
df = df.drop(columns=[c for c in ["id", "unnamed:_0"] if c in df.columns])

rename_map = {
    "sepallengthcm": "sepal_length",
    "sepal_length_(cm)": "sepal_length",
    "sepal.length": "sepal_length",
    "sepalwidthcm": "sepal_width",
    "sepal_width_(cm)": "sepal_width",
    "sepal.width": "sepal_width",
    "petallengthcm": "petal_length",
    "petal_length_(cm)": "petal_length",
    "petal.length": "petal_length",
    "petalwidthcm": "petal_width",
    "petal_width_(cm)": "petal_width",
    "petal.width": "petal_width",
    "variety": "species",
    "class": "species",
}
df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

feature_cols = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
target_col = "species"

# Fail loudly with exact column names if anything still doesn't match
missing = [c for c in feature_cols + [target_col] if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns {missing}. Available: {df.columns.tolist()}")

# 3. Validate & clean target strings
df = df.dropna(subset=feature_cols + [target_col]).copy()
df[target_col] = (
    df[target_col]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace("iris-", "", regex=False)
)

X = df[feature_cols]
y = df[target_col]

# 4. Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Pipeline + CV + Test evaluation
clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro")
print(f"5-fold CV macro F1: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print(f"Test accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
