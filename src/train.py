import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import CreditRiskMLP

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

TARGET = "loan_status"


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    valid_age = df["person_age"] <= 100
    valid_emp = df["person_emp_length"].isna() | (df["person_emp_length"] <= 60)
    return df[valid_age & valid_emp].reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_pytorch(
    model: nn.Module, x_array: np.ndarray, y_array: np.ndarray
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_array, dtype=torch.float32))
        probs = torch.sigmoid(logits).numpy()
    return (
        float(roc_auc_score(y_array, probs)),
        float(average_precision_score(y_array, probs)),
    )


def main() -> None:
    set_seed(42)
    data_path = Path("data/credit_risk_dataset.csv")
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    df = load_and_clean(data_path)
    x = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].to_numpy(dtype=np.int64)

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, stratify=y, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    preprocessor = build_preprocessor()
    x_train_proc = preprocessor.fit_transform(x_train).astype(np.float32)
    x_val_proc = preprocessor.transform(x_val).astype(np.float32)
    x_test_proc = preprocessor.transform(x_test).astype(np.float32)

    baseline = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    baseline.fit(x_train_proc, y_train)
    baseline_probs = baseline.predict_proba(x_test_proc)[:, 1]
    baseline_roc = float(roc_auc_score(y_test, baseline_probs))
    baseline_pr = float(average_precision_score(y_test, baseline_probs))

    train_dataset = TensorDataset(
        torch.tensor(x_train_proc, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, drop_last=True)

    input_dim = x_train_proc.shape[1]
    model = CreditRiskMLP(input_dim=input_dim)
    pos_weight = torch.tensor(
        [(y_train == 0).sum() / (y_train == 1).sum()], dtype=torch.float32
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_roc = 0.0
    best_state = None
    epochs = 25

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        val_roc, val_pr = evaluate_pytorch(model, x_val_proc, y_val)
        if val_roc > best_val_roc:
            best_val_roc = val_roc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} - val ROC-AUC: {val_roc:.4f}, val PR-AUC: {val_pr:.4f}")

    model.load_state_dict(best_state)
    test_roc, test_pr = evaluate_pytorch(model, x_test_proc, y_test)

    metrics = {
        "baseline_logistic_regression": {
            "test_roc_auc": round(baseline_roc, 4),
            "test_pr_auc": round(baseline_pr, 4),
        },
        "pytorch_mlp": {
            "val_best_roc_auc": round(best_val_roc, 4),
            "test_roc_auc": round(test_roc, 4),
            "test_pr_auc": round(test_pr, 4),
        },
    }

    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": input_dim,
            "model_version": "mlp_v1",
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        artifacts_dir / "model.pt",
    )
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()