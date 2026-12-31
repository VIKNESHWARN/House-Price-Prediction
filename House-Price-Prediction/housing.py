"""House price prediction using a Linear Regression pipeline."""
# %% 1. Libraries and feature definitions
from pathlib import Path
import json
import hashlib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.exceptions import InconsistentVersionWarning
import sklearn
import joblib

SEED = 42
NUMERIC = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
           "waterfront", "view", "condition", "grade", "yr_built"]
CATEGORICAL = ["zipcode"]
FEATURES = NUMERIC + CATEGORICAL
LABELS = {
    "bedrooms": "Bedrooms", "bathrooms": "Bathrooms", "sqft_living": "Living area",
    "sqft_lot": "Lot area", "floors": "Floors", "waterfront": "Waterfront",
    "view": "View", "condition": "Condition", "grade": "Building grade",
    "yr_built": "Year built", "zipcode": "ZIP code"
}
DEFAULT_HOME = {"bedrooms": 3, "bathrooms": 2, "sqft_living": 2000,
                "sqft_lot": 6500, "floors": 2, "waterfront": 0, "view": 0,
                "condition": 3, "grade": 8, "yr_built": 1990, "zipcode": "98115"}
# Bounds exclude impossible values and one implausible 33-bedroom record.
# Missing feature values are preserved for training-only imputation.
BOUNDS = {"bedrooms": (1, 15), "bathrooms": (0.25, 8),
          "sqft_living": (1, 15000), "sqft_lot": (1, 2000000),
          "floors": (1, 3.5), "waterfront": (0, 1), "view": (0, 4),
          "condition": (1, 5), "grade": (1, 13), "yr_built": (1900, 2015)}


# %% 2. Load, clean, and explore the data
def load_data(path):
    raw = pd.read_csv(path, dtype={"id": str, "zipcode": str})
    required = ["id", "date", "price"] + FEATURES
    if not set(required).issubset(raw.columns):
        raise ValueError("Housing CSV is missing required columns.")
    data = raw[required].copy()
    audit = {"raw_rows": len(data),
             "raw_missing_cells": int(data.isna().sum().sum())}
    for col in NUMERIC + ["price"]:
        data[col] = pd.to_numeric(data[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    data["date"] = pd.to_datetime(data["date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    data["zipcode"] = data["zipcode"].where(data["zipcode"].str.fullmatch(r"[0-9]{5}", na=False))
    before = len(data)
    data = data.drop_duplicates()
    audit["duplicate_rows_removed"] = before - len(data)
    before = len(data)
    data = data.dropna(subset=["id", "date", "price"])
    data = data[(data["price"] > 0) & data["date"].dt.year.isin([2014, 2015])]
    valid = pd.Series(True, index=data.index)
    for feature, (lo, hi) in BOUNDS.items():
        valid &= data[feature].isna() | data[feature].between(lo, hi)
    data = data[valid].copy().reset_index(drop=True)
    audit["invalid_rows_removed"] = before - len(data)
    audit["clean_rows"] = len(data)
    audit["remaining_missing_feature_cells"] = int(data[FEATURES].isna().sum().sum())
    audit["unique_properties"] = data["id"].nunique()
    return data, audit


def explore(data):
    summary = data[NUMERIC + ["price"]].describe().T
    summary.index.name = "feature"
    correlations = (data[NUMERIC + ["price"]].corr(numeric_only=True)["price"]
                    .drop("price").sort_values(key=abs, ascending=False))
    correlations.name = "pearson_correlation_with_price"
    return summary, correlations


# %% 3. Split by property and train Linear Regression
def split_data(data):
    # A property can be sold more than once. Keep every sale of the same ID
    # on only one side of the split to reduce repeated-property leakage.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(data, groups=data["id"]))
    train, test = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()
    assert not set(train["id"]) & set(test["id"])
    return train, test


def train_model(train):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    category = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first",
                                                 sparse_output=False))])
    preprocess = ColumnTransformer([("numeric", numeric, NUMERIC),
                                    ("category", category, CATEGORICAL)])
    model = Pipeline([("preprocess", preprocess), ("regressor", LinearRegression())])
    model.fit(train[FEATURES], train["price"])
    return model


# %% 4. Evaluate on the held-out test set
def evaluate(model, train, test, audit):
    actual = test["price"].to_numpy()
    predicted = model.predict(test[FEATURES])
    residual = actual - predicted
    baseline = np.full(len(test), train["price"].median())
    metrics = {
        **audit, "train_rows": len(train), "test_rows": len(test),
        "train_unique_properties": train["id"].nunique(),
        "test_unique_properties": test["id"].nunique(),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "median_baseline_mae": float(mean_absolute_error(actual, baseline)),
        "median_absolute_error": float(np.median(np.abs(residual))),
        "nonpositive_test_predictions": int((predicted <= 0).sum()),
        "scikit_learn_version": sklearn.__version__
    }
    predictions = pd.DataFrame({"actual_price": actual, "predicted_price": predicted,
                                "residual_actual_minus_predicted": residual})
    assert len(predictions) == metrics["test_rows"]
    assert np.isclose(np.sqrt(np.mean(residual**2)), metrics["rmse"])
    return metrics, predictions


def important_features(model, test):
    # Permutation importance groups all one-hot ZIP columns through the complete
    # pipeline: shuffle one original input and measure the decrease in test R².
    result = permutation_importance(model, test[FEATURES], test["price"],
                                    scoring="r2", n_repeats=4, random_state=SEED, n_jobs=1)
    return pd.DataFrame({"feature": FEATURES,
                         "importance_mean": result.importances_mean,
                         "importance_std": result.importances_std}
                        ).sort_values("importance_mean", ascending=False)


# %% 5. Predict, save and load
def predict_price(model, inputs):
    if not set(FEATURES).issubset(inputs):
        raise ValueError("Please supply every property feature.")
    row = {f: inputs[f] for f in FEATURES}
    for name, (lo, hi) in BOUNDS.items():
        row[name] = float(row[name])
        if not np.isfinite(row[name]) or not lo <= row[name] <= hi:
            raise ValueError(f"{LABELS[name]} must be between {lo} and {hi}.")
    row["zipcode"] = str(row["zipcode"]).strip()
    if len(row["zipcode"]) != 5 or not row["zipcode"].isdigit():
        raise ValueError("Enter a five-digit ZIP code.")
    # An unseen location is not silently treated as the reference ZIP.
    fitted_zips = model.named_steps["preprocess"].named_transformers_["category"].named_steps["onehot"].categories_[0]
    if row["zipcode"] not in fitted_zips:
        raise ValueError("ZIP code is not represented in the training data.")
    return float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])


def dataset_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_model(model, metrics, directory, data_path):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
                "pandas_version": pd.__version__, "dataset_sha256": dataset_digest(data_path),
                "features": FEATURES, "metrics": metrics}
    joblib.dump(model, directory / "house_price_model.joblib", compress=3)
    (directory / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_or_train(data_path, directory):
    """Load a trusted compatible model; otherwise train in this runtime."""
    directory = Path(directory)
    path = directory / "house_price_model.joblib"
    meta_path = directory / "model_metadata.json"
    if path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            compatible = (meta["sklearn_version"] == sklearn.__version__
                          and meta["numpy_version"] == np.__version__
                          and meta["pandas_version"] == pd.__version__
                          and meta["dataset_sha256"] == dataset_digest(data_path)
                          and meta["features"] == FEATURES)
            if compatible:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    model = joblib.load(path)  # only the project's own trusted model
                return model, meta["metrics"], "Saved model loaded"
        except (KeyError, ValueError, OSError, AttributeError, ImportError, EOFError, InconsistentVersionWarning):
            pass
    data, audit = load_data(data_path)
    train, test = split_data(data)
    model = train_model(train)
    metrics, _ = evaluate(model, train, test, audit)
    # In-memory fallback works on read-only deployment systems; train.py saves files.
    return model, metrics, "Model trained in this runtime"


# %% 6. Save tables and create EDA/evaluation plots
def export_results(data, metrics, predictions, importance, summary, correlations, example, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions.to_csv(output / "test_predictions.csv", index=False, float_format="%.2f")
    importance.to_csv(output / "feature_importance.csv", index=False, float_format="%.6f")
    summary.to_csv(output / "data_summary.csv", float_format="%.2f")
    correlations.to_csv(output / "price_correlations.csv", float_format="%.5f")
    lines = [
        "HOUSE PRICE PREDICTION | LINEAR REGRESSION",
        f"Dataset: {metrics['raw_rows']:,} sales; {metrics['clean_rows']:,} usable sales",
        f"Train / test: {metrics['train_rows']:,} / {metrics['test_rows']:,} sales",
        f"Test R²: {metrics['r2']:.4f}",
        f"Test MAE: ${metrics['mae']:,.2f}",
        f"Test RMSE: ${metrics['rmse']:,.2f}",
        f"Median-price baseline MAE: ${metrics['median_baseline_mae']:,.2f}",
        f"Nonpositive test predictions: {metrics['nonpositive_test_predictions']}",
        f"Example home prediction: ${example:,.2f}",
        "",
        "Feature importance (decrease in test R² when shuffled):",
        importance.to_string(index=False),
        "",
        "Historical King County sales, May 2014–May 2015; USD. Not a current appraisal."
    ]
    report = "\n".join(lines)
    print(report)
    (output / "evaluation_report.txt").write_text(report + "\n", encoding="utf-8")


def draw_charts(data, metrics, predictions, importance, example, output):
    from matplotlib.patches import FancyBboxPatch
    output = Path(output)
    navy, teal, gold, muted = "#17364d", "#147d86", "#d99535", "#526678"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    def money(x, _):
        return f"${x/1000:,.0f}k"

    # A separate EDA chart uses the entire cleaned dataset for description.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    price_cap = data["price"].quantile(.99)
    subset = data[data["price"] <= price_cap]
    axes[0].hist(subset["price"], bins=30, color=teal, edgecolor="white")
    axes[0].xaxis.set_major_formatter(FuncFormatter(money))
    axes[0].set(title="Sale price distribution · lowest 99%", xlabel="Sale price (USD)", ylabel="Sales")
    axes[1].scatter(subset["sqft_living"], subset["price"], s=5, alpha=.15, c=navy)
    axes[1].yaxis.set_major_formatter(FuncFormatter(money))
    axes[1].set(title="Living area and sale price · same subset", xlabel="Living area (sq ft)", ylabel="Sale price (USD)")
    fig.suptitle("King County housing data | Historical transactions", color=navy, weight="bold")
    fig.savefig(output / "housing_eda.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(15, 9), facecolor="#f4f7fa")
    fig.text(.055,.942,"HOUSE PRICE PREDICTION",fontsize=26,color=navy,weight="bold")
    fig.text(.055,.896,"Linear Regression  |  King County, Washington, USA  |  May 2014–May 2015",
             fontsize=13,color=muted)
    kpis=[("HELD-OUT R²",f"{metrics['r2']:.3f}"),
          ("MEAN ABSOLUTE ERROR",f"${metrics['mae']/1000:,.1f}k"),
          ("ROOT MEAN SQUARED ERROR",f"${metrics['rmse']/1000:,.1f}k"),
          ("TEST SALES",f"{metrics['test_rows']:,}")]
    for x,(label,value) in zip([.055,.285,.515,.745],kpis):
        fig.add_artist(FancyBboxPatch((x,.765),.20,.093,boxstyle="round,pad=.008",
                        facecolor="white",edgecolor="#dce5ed",transform=fig.transFigure))
        fig.text(x+.010,.825,label,fontsize=9.5,color=muted,weight="medium")
        fig.text(x+.010,.779,value,fontsize=22,color=navy,weight="bold")

    ax=fig.add_axes([.095,.27,.39,.42],facecolor="white")
    actual=predictions["actual_price"].to_numpy()
    pred=predictions["predicted_price"].to_numpy()
    cap=float(np.quantile(np.maximum(actual,pred),.99))
    show=(actual<=cap)&(pred<=cap)&(pred>=0)
    ax.scatter(actual[show],pred[show],s=9,alpha=.28,color=teal)
    ax.plot([0,cap],[0,cap],ls="--",lw=1.4,color=gold,label="Perfect prediction")
    ax.set(xlim=(0,cap),ylim=(0,cap),xlabel="Actual sale price (USD)",ylabel="Predicted price (USD)")
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.legend(loc="upper left",frameon=False,fontsize=9)
    ax.grid(alpha=.16)
    ax.set_title("ACTUAL VS PREDICTED · TEST SET",loc="left",color=navy,weight="bold",fontsize=12,pad=13)
    fig.text(.095,.199,f"{int(show.sum()):,}/{len(actual):,} points visible; extreme and negative values omitted only from this chart. All are included in metrics.",
             fontsize=9,color=muted,wrap=True)

    ax2=fig.add_axes([.645,.27,.29,.42],facecolor="#f4f7fa")
    top=importance.head(7).iloc[::-1]
    bars=ax2.barh([LABELS[f] for f in top["feature"]],top["importance_mean"],color=teal)
    max_val=max(float(top["importance_mean"].max()),.001)
    ax2.set_xlim(min(0,float(top["importance_mean"].min())*1.2),max_val*1.25)
    ax2.bar_label(bars,fmt="%.2f",padding=4,fontsize=9,color=navy)
    ax2.set_xlabel("Decrease in test R² when shuffled")
    ax2.set_title("MOST INFLUENTIAL INPUTS",loc="left",color=navy,weight="bold",fontsize=12,pad=13)
    ax2.grid(axis="x",alpha=.15)
    ax2.set_axisbelow(True)

    fig.add_artist(FancyBboxPatch((.055,.065),.89,.095,boxstyle="round,pad=.008",
                   facecolor="white",edgecolor="#dce5ed",transform=fig.transFigure))
    fig.text(.07,.117,"EXAMPLE PREDICTION",fontsize=10,color=muted,weight="bold")
    fig.text(.07,.079,f"${example:,.0f}",fontsize=23,color=navy,weight="bold")
    fig.text(.30,.115,"3 bedrooms · 2 bathrooms · 2,000 sq ft · ZIP 98115",
             fontsize=13,color=navy,weight="medium")
    fig.text(.30,.080,"Historical model estimate; not a current appraisal or a guaranteed sale price.",
             fontsize=11,color=muted)
    fig.text(.055,.022,"Dataset: King County House Sales (Kaggle archive; CC0 per moderndive documentation). Grouped train/test split by property ID.",
             fontsize=9,color=muted)
    fig.savefig(output / "house_price_dashboard.png",dpi=160,facecolor=fig.get_facecolor())
    plt.close(fig)
