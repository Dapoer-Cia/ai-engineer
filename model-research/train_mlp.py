"""Latih ulang model estimasi bahan baku Dapoer Cia dari file dataset lokal.

Versi skrip dari notebook 01_train_mlp_dapoer_cia.ipynb, supaya bisa dijalankan
ulang tanpa upload manual ke Colab. Konfigurasi model sama dengan notebook.

Dataset resmi: dataset_training_mlp.xlsx, output notebook Data_Wrangling_&_EDA.ipynb
di repo Dapoer-Cia/data-scientist (folder data_wrangling_&_eda/). Tidak di-commit ke
repo ini. Salin file-nya ke model-research/data/ (di-ignore git) atau pakai --data.

Pakai:
    python model-research/train_mlp.py            # latih, evaluasi, simpan artefak
    python model-research/train_mlp.py --dry-run  # latih & evaluasi saja
    python model-research/train_mlp.py --data path/ke/dataset.xlsx

Catatan: sheet Data_Training_MLP berisi rumus Excel. Jika file dibuat oleh skrip
(bukan disimpan dari Excel), hasil rumusnya kosong. Buka file di Excel lalu Save,
atau skrip ini akan berhenti dengan pesan yang jelas.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "model-research" / "data" / "dataset_training_mlp.xlsx"
ARTIFACTS_DIR = ROOT / "app" / "artifacts"
SHEET = "Data_Training_MLP"

# Konfigurasi terbaik dari tuning di notebook (dipertahankan)
BEST_CONFIG = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "alpha": 0.01,
    "solver": "lbfgs",
    "max_iter": 2000,
    "random_state": 42,
}

# Baris dianggap salah catat jika ada bahan yang menyimpang lebih dari ini
# dari median batch dengan jumlah pouch yang sama (variasi wajar ±10%).
OUTLIER_TOLERANCE = 0.35


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"Dataset tidak ditemukan: {path}\n"
            "Ambil dari repo Dapoer-Cia/data-scientist, salin ke model-research/data/, "
            "atau pakai --data <path>."
        )
    df = pd.read_excel(path, sheet_name=SHEET).rename(columns={"jumlah_pouch (X)": "jumlah_pouch"})
    value_cols = [c for c in df.columns if c != "id_batch"]
    if df[value_cols].isna().all().all():
        raise SystemExit(
            f"Semua nilai di sheet {SHEET} kosong: rumus Excel belum dihitung.\n"
            "Buka file di Excel, tekan Save, lalu jalankan ulang skrip ini."
        )
    if df[value_cols].isna().any().any():
        raise SystemExit(f"Ada sel kosong di sheet {SHEET}; cek data sebelum melatih model.")
    return df


def flag_outliers(df: pd.DataFrame, target_cols: list[str]) -> pd.Series:
    """True untuk baris yang salah satu bahannya jauh dari median kelompok pouch-nya."""
    median = df.groupby("jumlah_pouch")[target_cols].transform("median")
    deviation = (df[target_cols] / median - 1).abs()
    return (deviation > OUTLIER_TOLERANCE).any(axis=1)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, oil_idx: int) -> dict:
    return {
        "mape_all": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "r2_all": r2_score(y_true, y_pred),
        "mae_oil": mean_absolute_error(y_true[:, oil_idx], y_pred[:, oil_idx]),
        "mape_oil": mean_absolute_percentage_error(y_true[:, oil_idx], y_pred[:, oil_idx]) * 100,
    }


def fit_predict(model, X_tr, y_tr, X_te) -> np.ndarray:
    sx, sy = StandardScaler(), StandardScaler()
    model.fit(sx.fit_transform(X_tr), sy.fit_transform(y_tr))
    return sy.inverse_transform(model.predict(sx.transform(X_te)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--dry-run", action="store_true", help="Jangan simpan artefak")
    args = parser.parse_args()

    df = load_dataset(args.data)
    target_cols = [c for c in df.columns if c not in ("id_batch", "jumlah_pouch")]
    oil_idx = target_cols.index("minyak_goreng_l")

    outliers = flag_outliers(df, target_cols)
    print(f"Dataset: {len(df)} batch | dibuang karena salah catat: {outliers.sum()}")
    if outliers.any():
        print("  " + ", ".join(df.loc[outliers, "id_batch"]))
    clean = df[~outliers].reset_index(drop=True)

    X = clean[["jumlah_pouch"]].values.astype(float)
    y = clean[target_cols].values.astype(float)

    # 1) Perbandingan 3 model di data uji yang disisihkan (20%)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=clean["jumlah_pouch"]
    )
    models = {
        "Linear Regression (baseline)": LinearRegression(),
        "MLP Regressor (dipakai)": MLPRegressor(**BEST_CONFIG),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    print(f"\nData latih {len(X_tr)} | data uji {len(X_te)}")
    print(f"{'Model':30s} {'MAPE semua':>11s} {'R2':>7s} {'MAPE minyak':>12s} {'MAE minyak':>11s}")
    holdout = {}
    for name, model in models.items():
        m = evaluate(y_te, fit_predict(model, X_tr, y_tr, X_te), oil_idx)
        holdout[name] = m
        print(f"{name:30s} {m['mape_all']:10.2f}% {m['r2_all']:7.4f} {m['mape_oil']:11.2f}% {m['mae_oil']:9.3f} L")

    # 2) 5-fold cross-validation untuk MLP
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [
        evaluate(y[va], fit_predict(MLPRegressor(**BEST_CONFIG), X[tr], y[tr], X[va]), oil_idx)
        for tr, va in skf.split(X, clean["jumlah_pouch"])
    ]
    cv_all = np.mean([f["mape_all"] for f in folds])
    cv_oil = np.mean([f["mape_oil"] for f in folds])
    print(f"\nMLP 5-fold CV: MAPE semua {cv_all:.2f}% | MAPE minyak {cv_oil:.2f}%")

    # 3) Model final dilatih di seluruh data bersih
    final_sx, final_sy = StandardScaler(), StandardScaler()
    final_model = MLPRegressor(**BEST_CONFIG).fit(final_sx.fit_transform(X), final_sy.fit_transform(y))
    for p in (20, 50, 60, 100):
        oil = final_sy.inverse_transform(final_model.predict(final_sx.transform([[p]])))[0, oil_idx]
        print(f"  prediksi minyak {p:3d} pouch: {oil:.2f} L")

    if args.dry_run:
        print("\n--dry-run: artefak tidak disimpan.")
        return

    metadata_path = ARTIFACTS_DIR / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update({
        "sklearn_version": sklearn.__version__,
        "best_config": {k: list(v) if isinstance(v, tuple) else v for k, v in BEST_CONFIG.items()},
        "target_cols": target_cols,
        "trained_samples": int(len(X)),
        "min_trained_pouch": int(X.min()),
        "max_trained_pouch": int(X.max()),
        "dataset_file": args.data.name,
        "outliers_removed": df.loc[outliers, "id_batch"].tolist(),
        "cv_mape_all_pct": round(float(cv_all), 2),
        "cv_mape_oil_pct": round(float(cv_oil), 2),
        "test_metrics": {
            name: {k: round(float(v), 4) for k, v in m.items()} for name, m in holdout.items()
        },
    })
    joblib.dump(final_model, ARTIFACTS_DIR / "mlp_dapoer_cia.joblib")
    joblib.dump(final_sx, ARTIFACTS_DIR / "scaler_x.joblib")
    joblib.dump(final_sy, ARTIFACTS_DIR / "scaler_y.joblib")
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nArtefak disimpan ke {ARTIFACTS_DIR} (scikit-learn {sklearn.__version__}).")


if __name__ == "__main__":
    main()
