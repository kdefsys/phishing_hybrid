import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .config import Config, effective_config
from .data import grouped_train_validation_test, load_dataset
from .evaluation import (
    anomaly_probabilities, binary_metrics, choose_threshold, fit_anomaly_fusion,
    save_figures,
)
from .features import HybridFeatureBuilder
from .models import (
    fit_logistic_baselines, predict_hybrid, reconstruction_errors,
    set_global_seed, train_autoencoder, train_hybrid_network,
)


def _arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detector híbrido defensivo de phishing por correo y URL."
    )
    parser.add_argument("--emails-csv", type=Path, default=None, help="CSV con asunto/cuerpo/etiqueta.")
    parser.add_argument("--urls-csv", type=Path, default=None, help="CSV con URL/etiqueta.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Reduce épocas y vocabularios para una ejecución rápida.")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.20)
    return parser


def run(config: Config) -> pd.DataFrame:
    config = effective_config(config)
    set_global_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(config.email_csv, config.url_csv, config.seed)
    train_idx, val_idx, test_idx = grouped_train_validation_test(
        frame, config.test_size, config.validation_size, config.seed
    )
    train, val, test = (frame.iloc[index].reset_index(drop=True) for index in (train_idx, val_idx, test_idx))
    builder = HybridFeatureBuilder(config.text_max_features, config.url_max_features)
    x_text_train, x_url_train, anomaly_train = builder.fit_transform_train(train)
    x_text_val, x_url_val, anomaly_val = builder.transform(val)
    x_text_test, x_url_test, anomaly_test = builder.transform(test)
    y_train = train["label"].to_numpy(dtype=np.int64)
    y_val = val["label"].to_numpy(dtype=np.int64)
    y_test = test["label"].to_numpy(dtype=np.int64)

    baselines = fit_logistic_baselines(x_text_train, x_url_train, y_train, config.seed)
    probability_sets: Dict[str, np.ndarray] = {}
    thresholds: Dict[str, float] = {}
    threshold_tables: Dict[str, pd.DataFrame] = {}
    for name, model in baselines.items():
        val_features = x_text_val if name == "text_only" else x_url_val if name == "url_only" else None
        test_features = x_text_test if name == "text_only" else x_url_test if name == "url_only" else None
        if val_features is None:
            from scipy.sparse import hstack
            val_features = hstack([x_text_val, x_url_val], format="csr")
            test_features = hstack([x_text_test, x_url_test], format="csr")
        val_prob = model.predict_proba(val_features)[:, 1]
        threshold, table = choose_threshold(y_val, val_prob)
        probability_sets[name] = model.predict_proba(test_features)[:, 1]
        thresholds[name] = threshold
        threshold_tables[name] = table

    hybrid, loss_history, hybrid_val_logits, hybrid_val_prob = train_hybrid_network(
        x_text_train, x_url_train, y_train, x_text_val, x_url_val, y_val, config
    )
    hybrid_threshold, hybrid_threshold_table = choose_threshold(y_val, hybrid_val_prob)
    _, hybrid_test_prob = predict_hybrid(hybrid, x_text_test, x_url_test, config.batch_size)
    probability_sets["hybrid_neural"] = hybrid_test_prob
    thresholds["hybrid_neural"] = hybrid_threshold
    threshold_tables["hybrid_neural"] = hybrid_threshold_table

    autoencoder, ae_history, _, ae_val_errors = train_autoencoder(
        anomaly_train, y_train, anomaly_val, config
    )
    ae_test_errors = reconstruction_errors(autoencoder, anomaly_test)
    error_median, error_scale, _, alpha, fusion_table = fit_anomaly_fusion(
        y_val, hybrid_val_logits, ae_val_errors
    )
    fused_val_prob = anomaly_probabilities(
        hybrid_val_logits, ae_val_errors, error_median, error_scale, alpha
    )
    fused_threshold, fused_threshold_table = choose_threshold(y_val, fused_val_prob)
    fused_test_prob = anomaly_probabilities(
        predict_hybrid(hybrid, x_text_test, x_url_test, config.batch_size)[0],
        ae_test_errors, error_median, error_scale, alpha,
    )
    probability_sets["hybrid_autoencoder"] = fused_test_prob
    thresholds["hybrid_autoencoder"] = fused_threshold
    threshold_tables["hybrid_autoencoder"] = fused_threshold_table

    model_order = ["logistic_baseline", "text_only", "url_only", "hybrid_neural", "hybrid_autoencoder"]
    metrics_rows = []
    for name in model_order:
        metrics_rows.append({"model": name, **binary_metrics(y_test, probability_sets[name], thresholds[name])})
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(config.output_dir / "test_metrics.csv", index=False)
    metrics.to_json(config.output_dir / "test_metrics.json", orient="records", indent=2)

    val_threshold_rows = []
    for name, table in threshold_tables.items():
        if not table.empty:
            sample = table.copy()
            sample["model"] = name
            val_threshold_rows.append(sample)
    if val_threshold_rows:
        pd.concat(val_threshold_rows, ignore_index=True).to_csv(config.output_dir / "threshold_sweep_validation.csv", index=False)
    fusion_table.to_csv(config.output_dir / "anomaly_fusion_validation.csv", index=False)
    pd.DataFrame(loss_history).to_csv(config.output_dir / "neural_training_history.csv", index=False)
    pd.DataFrame(ae_history).to_csv(config.output_dir / "autoencoder_training_history.csv", index=False)

    metrics.to_csv(config.output_dir / "ablation.csv", index=False)

    stress_rows = []
    for variant, stressed in _stress_variants(test).items():
        tx, ux, numeric = builder.transform(stressed)
        _, stressed_logits = predict_hybrid(hybrid, tx, ux, config.batch_size)
        stressed_errors = reconstruction_errors(autoencoder, numeric)
        stressed_fused = anomaly_probabilities(stressed_logits, stressed_errors, error_median, error_scale, alpha)
        stress_y = stressed["label"].to_numpy(dtype=np.int64)
        stress_metrics = binary_metrics(stress_y, stressed_fused, fused_threshold)
        stress_rows.append({"stress_test": variant, **stress_metrics})
    pd.DataFrame(stress_rows).to_csv(config.output_dir / "robustness_tests.csv", index=False)

    error_frame = test.copy()
    error_frame["probability_phishing"] = fused_test_prob
    error_frame["reconstruction_error"] = ae_test_errors
    error_frame["prediction"] = (fused_test_prob >= fused_threshold).astype(int)
    error_frame["error_type"] = np.where(
        (error_frame["prediction"] == 1) & (error_frame["label"] == 0), "false_positive",
        np.where((error_frame["prediction"] == 0) & (error_frame["label"] == 1), "false_negative", "correct"),
    )
    error_frame.loc[error_frame["error_type"] != "correct"].to_csv(
        config.output_dir / "error_analysis.csv", index=False
    )
    split_manifest = pd.concat([
        train.assign(split="train"), val.assign(split="validation"), test.assign(split="test")
    ], ignore_index=True)
    split_manifest[["group", "label", "source", "split"]].to_csv(config.output_dir / "split_manifest.csv", index=False)

    # El análisis PCA
    pca = PCA(n_components=min(2, anomaly_train.shape[1]), random_state=config.seed)
    pca.fit(anomaly_train)
    save_figures(
        config.output_dir, y_test, probability_sets, thresholds, loss_history,
        fused_threshold_table, metrics, ae_test_errors, anomaly_train,
    )
    run_summary = {
        "configuration": config.as_serializable_dict(),
        "dataset_rows": len(frame),
        "class_counts": {str(key): int(value) for key, value in frame["label"].value_counts().sort_index().items()},
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "group_counts": {
            "train": int(train["group"].nunique()),
            "validation": int(val["group"].nunique()),
            "test": int(test["group"].nunique()),
        },
        "selected_anomaly_alpha": alpha,
        "selected_thresholds": thresholds,
        "pca_train_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "synthetic_data_used": config.email_csv is None and config.url_csv is None,
    }
    (config.output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    return metrics


def _stress_variants(test: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    variants: Dict[str, pd.DataFrame] = {}
    obfuscated = test.copy()
    obfuscated["url"] = obfuscated["url"].str.replace("https://", "hxxps://", regex=False)
    obfuscated["url"] = obfuscated["url"].str.replace(".", "[.]", regex=False)
    variants["url_obfuscation"] = obfuscated

    extra_subdomain = test.copy()
    extra_subdomain["url"] = extra_subdomain["url"].apply(
        lambda value: value.replace("://", "://verify.notice.", 1) if "://" in value else "verify.notice." + value
    )
    variants["extra_subdomain"] = extra_subdomain

    lexical = test.copy()
    lexical["text"] = lexical["text"].str.replace(
        r"(?i)\b(urgent|immediately|verify|confirm|suspend)\b",
        "please review", regex=True,
    )
    variants["lexical_paraphrase"] = lexical

    legitimate = test[test["label"] == 0].copy()
    if not legitimate.empty:
        legitimate["text"] = "URGENT: limited offer, please act today. " + legitimate["text"]
        variants["legitimate_high_pressure"] = legitimate
    return variants


def main() -> None:
    args = _arg_parser().parse_args()
    config = Config(
        seed=args.seed,
        output_dir=args.output_dir,
        email_csv=args.emails_csv,
        url_csv=args.urls_csv,
        quick=args.quick,
        test_size=args.test_size,
        validation_size=args.validation_size,
    )
    results = run(config)
    print(results.to_string(index=False))
    print(f"\nArtefactos guardados en: {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
