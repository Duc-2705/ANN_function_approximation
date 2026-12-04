"""Đánh giá mô hình bằng MAE, RMSE và Maximum Error."""
import numpy as np
import torch

def predict(model, x, device: str):
    model.eval()
    with torch.no_grad():
        return model(x.to(device)).detach().cpu().numpy().reshape(-1)

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    return {
        "MAE": float(np.mean(abs_errors)),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "Max_Error": float(np.max(abs_errors)),
    }

def evaluate_model(model, dataset, device: str):
    y_train_pred = predict(model, dataset.x_train, device)
    y_test_pred = predict(model, dataset.x_test, device)
    y_train = dataset.y_train.numpy().reshape(-1)
    y_test = dataset.y_test.numpy().reshape(-1)
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    result = {}
    for key, value in train_metrics.items():
        result[f"train_{key}"] = value
    for key, value in test_metrics.items():
        result[f"test_{key}"] = value
    result["generalization_gap_RMSE"] = (
        test_metrics["RMSE"] - train_metrics["RMSE"]
    )
    return result, y_train_pred, y_test_pred
