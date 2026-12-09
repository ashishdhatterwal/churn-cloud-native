"""Public dataset ingestion, profiling, EDA, leakage-safe training and monitoring."""
import json
import logging
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from app.config import DATA_DIR, DATA_URL

logger = logging.getLogger("pipeline")
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET = "Churn"

def connect_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA_DIR / "runs.db", timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL, rows INTEGER, accuracy REAL, f1 REAL, roc_auc REAL, message TEXT)")
    con.commit()
    return con

def get_runs(limit=20):
    with connect_db() as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

def load_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "telco.csv"
    if not path.exists():
        logger.info("Downloading public dataset from %s", DATA_URL)
        temp = DATA_DIR / "telco.download"
        try:
            urlretrieve(DATA_URL, temp)
            if temp.stat().st_size < 10000:
                raise ValueError("Dataset unexpectedly small")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    df = pd.read_csv(path)
    required = {"customerID", TARGET, *NUMERIC, "Contract"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset missing required columns: {required-set(df.columns)}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if not df[TARGET].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected target values")
    if len(df) < 1000:
        raise ValueError("Insufficient records")
    return df

def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temp.replace(path)

def run_pipeline():
    started = datetime.now(timezone.utc).isoformat()
    with connect_db() as con:
        cur = con.execute("INSERT INTO runs(started_at,status,message) VALUES (?,?,?)", (started, "running", "Pipeline started"))
        run_id = cur.lastrowid
        con.commit()
    try:
        df = load_data()
        missing = {k: int(v) for k, v in df.isna().sum().items()}
        dtypes = {k: str(v) for k, v in df.dtypes.items()}
        summary = json.loads(df.describe(include="all").to_json())
        y = df[TARGET].map({"No": 0, "Yes": 1})
        X = df.drop(columns=[TARGET, "customerID"])
        categorical = [c for c in X.columns if c not in NUMERIC]
        preprocessor = ColumnTransformer([
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
        ])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = Pipeline([("preprocess", preprocessor), ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"))])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = {"accuracy": round(float(accuracy_score(y_test, pred)), 4), "f1": round(float(f1_score(y_test, pred)), 4), "roc_auc": round(float(roc_auc_score(y_test, proba)), 4), "train_rows": len(X_train), "test_rows": len(X_test)}
        # Permutation importance measures original features on held-out data.
        importance = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=2, random_state=42, n_jobs=1)
        feature_importance = dict(sorted(zip(X.columns, [round(float(x), 5) for x in importance.importances_mean]), key=lambda p: p[1], reverse=True))
        # Numeric correlation and a categorical churn-rate comparison.
        corr = df[NUMERIC].corr().round(3).fillna(0).to_dict()
        churn_by_contract = {str(k): round(float(v), 4) for k, v in df.assign(churn_numeric=y).groupby("Contract")["churn_numeric"].mean().items()}
        bins = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
        tenure_bins = {str(k): int(v) for k, v in bins.value_counts().sort_index().items()}
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        sns.countplot(data=df, x="Churn", ax=axes[0]); axes[0].set_title("Churn distribution")
        sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[1]); axes[1].set_title("Monthly charges by churn")
        sns.heatmap(df[NUMERIC].corr(), annot=True, cmap="Blues", ax=axes[2], vmin=-1, vmax=1); axes[2].set_title("Numeric correlations")
        fig.tight_layout()
        plot_tmp = DATA_DIR / "eda.tmp.png"
        fig.savefig(plot_tmp, dpi=120)
        plt.close(fig)
        plot_tmp.replace(DATA_DIR / "eda.png")
        report = {"run_id": run_id, "rows": len(df), "columns": len(df.columns), "missing_values": missing, "data_types": dtypes, "summary_statistics": summary, "correlation": corr, "churn_by_contract": churn_by_contract, "tenure_bins": tenure_bins, "feature_importance": feature_importance, "metrics": metrics, "updated_at": datetime.now(timezone.utc).isoformat()}
        # Publish trained model before marking run successful.
        tmp_model = DATA_DIR / "model.tmp.joblib"
        joblib.dump(model, tmp_model)
        tmp_model.replace(DATA_DIR / "model.joblib")
        atomic_json(DATA_DIR / "report.json", report)
        with connect_db() as con:
            con.execute("UPDATE runs SET finished_at=?, status=?, rows=?, accuracy=?, f1=?, roc_auc=?, message=? WHERE id=?", (datetime.now(timezone.utc).isoformat(), "success", len(df), metrics["accuracy"], metrics["f1"], metrics["roc_auc"], "Completed ingestion, preprocessing, EDA and training", run_id))
            con.commit()
        logger.info("Run %s successful: %s", run_id, metrics)
        return report
    except Exception as exc:
        logger.exception("Pipeline failed")
        with connect_db() as con:
            con.execute("UPDATE runs SET finished_at=?, status=?, message=? WHERE id=?", (datetime.now(timezone.utc).isoformat(), "failed", str(exc)[:1000], run_id))
            con.commit()
        raise
