import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.calibration import calibration_curve


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> Tuple[float, pd.DataFrame]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    rows = []
    for index, threshold in enumerate(thresholds):
        p, r = float(precision[index]), float(recall[index])
        f1 = 2 * p * r / max(p + r, 1e-12)
        rows.append({"threshold": float(threshold), "precision": p, "recall": r, "f1": f1})
    table = pd.DataFrame(rows)
    if table.empty:
        return 0.5, table
    best = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    return float(best["threshold"]), table


def binary_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if np.unique(y_true).size == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probabilities)) if np.unique(y_true).size == 2 else float("nan"),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def fit_anomaly_fusion(
    y_val: np.ndarray, base_logits: np.ndarray, val_errors: np.ndarray,
) -> Tuple[float, float, np.ndarray, float, pd.DataFrame]:
    median = float(np.median(val_errors))
    scale = float(np.quantile(val_errors, 0.75) - np.quantile(val_errors, 0.25))
    if scale < 1e-8:
        scale = float(np.std(val_errors))
    if scale < 1e-8:
        scale = 1.0
    z_val = np.clip((val_errors - median) / scale, -8, 8)
    rows = []
    best = None
    for alpha in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        logits = base_logits + alpha * z_val
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        threshold, _ = choose_threshold(y_val, probabilities)
        metrics = binary_metrics(y_val, probabilities, threshold)
        row = {"alpha": alpha, "threshold": threshold, "validation_f1": metrics["f1"], "validation_pr_auc": metrics["pr_auc"]}
        rows.append(row)
        rank = (metrics["f1"], metrics["pr_auc"], -alpha)
        if best is None or rank > best[0]:
            best = (rank, alpha, threshold)
    assert best is not None
    return median, scale, z_val, float(best[1]), pd.DataFrame(rows)


def anomaly_probabilities(logits: np.ndarray, errors: np.ndarray, median: float, scale: float, alpha: float) -> np.ndarray:
    z = np.clip((errors - median) / scale, -8, 8)
    return 1.0 / (1.0 + np.exp(-np.clip(logits + alpha * z, -40, 40)))


def save_figures(
    output_dir: Path,
    y_test: np.ndarray,
    probabilities: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
    loss_history: List[dict],
    threshold_table: pd.DataFrame,
    ablation: pd.DataFrame,
    anomaly_errors: np.ndarray,
    pca_features: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if loss_history:
        history = pd.DataFrame(loss_history)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(history["epoch"], history["train_weighted_bce"], label="Entrenamiento (BCE ponderada)")
        ax.plot(history["epoch"], history["validation_log_loss"], label="Pérdida logarítmica de validación")
        ax.set(xlabel="Época", ylabel="Pérdida", title="Convergencia del modelo híbrido")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "loss_curve.png", dpi=180)
        fig.savefig(output_dir / "loss_curve.pdf")
        plt.close(fig)

    main_name = "hybrid_autoencoder"
    main_prob = probabilities[main_name]
    main_threshold = thresholds[main_name]
    pred = (main_prob >= main_threshold).astype(int)
    matrix = confusion_matrix(y_test, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Legítimo", "Phishing"],
           yticklabels=["Legítimo", "Phishing"], xlabel="Predicción", ylabel="Real",
           title="Matriz de confusión (prueba)")
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    fig.savefig(output_dir / "confusion_matrix.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, values in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, values)
        ax.plot(recall, precision, label=name.replace("_", " "))
    ax.set(xlabel="Sensibilidad", ylabel="Precisión", title="Curvas precision–sensibilidad (prueba)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall.png", dpi=180)
    fig.savefig(output_dir / "precision_recall.pdf")
    plt.close(fig)

    if not threshold_table.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(threshold_table["threshold"], threshold_table["precision"], label="Precisión")
        ax.plot(threshold_table["threshold"], threshold_table["recall"], label="Sensibilidad")
        ax.plot(threshold_table["threshold"], threshold_table["f1"], label="F1")
        ax.set(xlabel="Umbral τ", ylabel="Métrica", title="Calibración del umbral en validación")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "threshold_calibration.png", dpi=180)
        fig.savefig(output_dir / "threshold_calibration.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(ablation["model"], ablation["f1"], color="steelblue")
    ax.set(ylabel="F1 en prueba", title="Ablación (umbral calibrado en validación)", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "ablation.png", dpi=180)
    fig.savefig(output_dir / "ablation.pdf")
    plt.close(fig)

    pca = PCA(n_components=2, random_state=42)
    projected = pca.fit_transform(pca_features)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(pca.explained_variance_ratio_) + 1), np.cumsum(pca.explained_variance_ratio_), marker="o")
    ax.set(xlabel="Componentes principales", ylabel="Varianza explicada acumulada",
           title=f"PCA de señales numéricas (2 comp.: {pca.explained_variance_ratio_.sum():.1%})")
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "pca_explained_variance.png", dpi=180)
    fig.savefig(output_dir / "pca_explained_variance.pdf")
    plt.close(fig)
    pd.DataFrame({
        "component": [1, 2],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
    }).to_csv(output_dir / "pca_variance.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(anomaly_errors, bins=25, color="darkorange", alpha=0.8)
    ax.set(xlabel="Error de reconstrucción MSE", ylabel="Frecuencia",
           title="Error de reconstrucción en prueba")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstruction_error.png", dpi=180)
    fig.savefig(output_dir / "reconstruction_error.pdf")
    plt.close(fig)

    fraction_positive, mean_predicted = calibration_curve(
        y_test, main_prob, n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(mean_predicted, fraction_positive, marker="o", label="Detector")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Calibración ideal")
    ax.set(xlabel="Probabilidad media predicha", ylabel="Fracción positiva",
           title="Calibración (prueba)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "probability_calibration.png", dpi=180)
    fig.savefig(output_dir / "probability_calibration.pdf")
    plt.close(fig)
