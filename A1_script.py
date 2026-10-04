########################################################################################################################
# Import libaries

import pandas as pd
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
import os

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn import pipeline

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import mlflow
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

from mlflow.models import infer_signature # could maybe do withput?

# sets the alignment type, the features to use and name of the model to register in MLflow
ALIGNMENT = "resample_3h"      # or "inner_join"
FEATURES = ["Speed", "Direction"]
MODEL_NAME = "orkney-wind-power"

########################################################################################################################

# Load the data
def load_data(alignment):
    power = pd.read_csv("data/power.csv", parse_dates=["time"], index_col="time")
    power = power.drop(columns=["ANM", "Non-ANM"]) #part of the total power
    wind = pd.read_csv("data/weather.csv", parse_dates=["time"], index_col="time")
    wind = wind.drop(columns=["Lead_hours", "Source_time"]) # describes the forecast itself rather than the weather

    # average power data into 3-hour intervals
    if alignment == "resample_3h":
        power = power.resample("3h").mean()
    elif alignment != "inner_join":
        raise ValueError(f"Unknown alignment: {alignment}")

    # removes rows with NaN values in the "Total" column and sorts the index
    return power.join(wind, how="inner").dropna(subset=["Total"]).sort_index()


# Future data for predictions
future = pd.read_csv("data/future.csv", parse_dates=["time"], index_col="time")
X_future = future[["Speed", "Direction"]]

# MLflow logging
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Orkney-wind-power-forecasting")


# MLflow run
with mlflow.start_run(run_name="Ridge_RandomForest_Orkney") as run:

    # data
    resample_joined = load_data(ALIGNMENT)

    # train/test split
    cut = int(len(resample_joined) * 0.8)

    X = resample_joined[["Speed", "Direction"]]
    y = resample_joined["Total"]

    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]

    # Define pipeline
    preprocess = ColumnTransformer([
        ("speed", Pipeline([("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler())]), ["Speed"]),
        ("direction", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["Direction"]),
    ])

    pipeline = Pipeline([
        ('preprocess', preprocess),
        ('model', Ridge())
    ])

    grid_params = [
        {
            "model": [Ridge()],
            "preprocess__speed__scaler": [StandardScaler(), MinMaxScaler(), RobustScaler()],
            "model__alpha": [0.01, 0.1, 1, 10, 100], # strength of the penalty
        },
        {
            "model": [RandomForestRegressor(random_state=42, n_jobs=-1)],
            "preprocess__speed__scaler": ["passthrough"],
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 5, 10],
        },
    ]

    grid_search = GridSearchCV(
        pipeline, 
        grid_params,
        cv=TimeSeriesSplit(n_splits=5), 
        scoring="neg_mean_absolute_error", 
        n_jobs=-1)

    grid_search.fit(X_train, y_train)

    # one child run per grid-search parameter combination
    cv = pd.DataFrame(grid_search.cv_results_)
    for i, p in enumerate(cv["params"]):
        child_params = {k: (v if isinstance(v, (int, float, str, type(None))) else type(v).__name__)
                        for k, v in p.items()}
        with mlflow.start_run(run_name=f"{child_params['model']}_{i}", nested=True):
            mlflow.log_params(child_params)
            mlflow.log_metric("cv_MAE", -cv.loc[i, "mean_test_score"])
            mlflow.log_metric("cv_MAE_std", cv.loc[i, "std_test_score"])
    #cv["model_name"] = cv["param_model"].apply(lambda m: type(m).__name__)
    #for m, g in cv.groupby("model_name"):
    #    mlflow.log_metric(f"cv_MAE_{m}", -g["mean_test_score"].max())

    os.makedirs("plots", exist_ok=True)
    cv.to_csv("plots/cv_results.csv", index=False)
    mlflow.log_artifact("plots/cv_results.csv")

    # evaluate on the held-out test set
    preds = grid_search.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5 
    r2 = r2_score(y_test, preds)

    best_params = {k: (v if isinstance(v, (int, float, str, type(None))) else type(v).__name__)
                   for k, v in grid_search.best_params_.items()}
    name = best_params["model"]

    # log parameters, metrics, dataset
    mlflow.log_param("model_type", name)
    mlflow.log_param("alignment", ALIGNMENT)
    mlflow.log_param("train_rows", len(X_train))
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_metric("cv_MAE", -grid_search.best_score_) 
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("r2", r2)
    mlflow.log_input(mlflow.data.from_pandas(resample_joined.reset_index()), context="training")

    # predictions on future.csv + plot as artifact
    future_preds = grid_search.predict(X_future)
    fig, ax = plt.subplots(2, 1, figsize=(12, 6))
    ax[0].plot(y_test.index, y_test, label="Truth")
    ax[0].plot(y_test.index, preds, label="Prediction")
    ax[0].set_title(f"{name}: test set")
    ax[0].legend()
    ax[1].plot(X_future.index, future_preds)
    ax[1].set_title(f"{name}: future.csv forecast")
    fig.tight_layout()
    plot_path = f"plots/{name}_predictions.png"
    fig.savefig(plot_path)
    plt.close(fig)
    mlflow.log_artifact(plot_path)

    # log the fitted pipeline as an MLflow model (with signature)
    signature = infer_signature(X_train, grid_search.predict(X_train))
    mlflow.sklearn.log_model(
        grid_search.best_estimator_, name="model",
        signature=signature,
        input_example=X_train.head(3),
        serialization_format="cloudpickle",
    )
    print(f"{name}: MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")


# register the best model
mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
print(f"Registered best model (MAE={mae:.3f}) as '{MODEL_NAME}'")