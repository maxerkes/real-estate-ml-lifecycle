from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)


def calculate_metrics(y_true, y_pred) -> dict[str, float]:

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            root_mean_squared_error(y_true, y_pred)
        ),
        "mape": float(
            mean_absolute_percentage_error(y_true, y_pred) * 100
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
    }
