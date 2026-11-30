import html
import re
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
POSITIVE_LABELS = {"1", "phishing", "phish", "malicious", "spam", "fraud", "yes", "true"}
NEGATIVE_LABELS = {"0", "legitimate", "legit", "ham", "benign", "safe", "no", "false"}


def _normalize_label(value: object) -> int:
    normalized = str(value).strip().lower()
    if normalized in POSITIVE_LABELS:
        return 1
    if normalized in NEGATIVE_LABELS:
        return 0
    try:
        numeric = int(float(normalized))
    except ValueError as exc:
        raise ValueError(f"Etiqueta no reconocida: {value!r}. Use 1/phishing o 0/legítimo.") from exc
    if numeric not in (0, 1):
        raise ValueError(f"Etiqueta binaria esperada (0/1), recibido: {value!r}.")
    return numeric


def _first_value(row: pd.Series, names: Iterable[str]) -> str:
    for name in names:
        if name in row.index and pd.notna(row[name]):
            value = str(row[name]).strip()
            if value and value.lower() != "nan":
                return value
    return ""


def _domain(value: str) -> str:
    candidate = value if "://" in value else "http://" + value
    try:
        host = urlparse(candidate).hostname or ""
    except ValueError:
        host = ""
    return host.lower().strip(".")


def _clean_email_text(subject: str, body: str) -> str:
    raw = html.unescape(f"{subject} {body}")
    raw = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = URL_PATTERN.sub(" URLTOKEN ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def _rows_from_csv(path: Path, source: str) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    columns = {str(column).strip().lower(): column for column in frame.columns}
    label_column = next((columns[name] for name in ("label", "target", "class", "is_phishing", "phishing") if name in columns), None)
    if label_column is None:
        raise ValueError(f"{path}: falta una columna label/target/class/is_phishing.")

    records: List[dict] = []
    for _, row in frame.iterrows():
        label = _normalize_label(row[label_column])
        subject = _first_value(row, ("subject", "title", "asunto"))
        body = _first_value(row, ("body", "text", "content", "message", "email", "cuerpo"))
        explicit_url = _first_value(row, ("url", "link", "href", "website"))
        found_urls = URL_PATTERN.findall(body)
        url = " ".join(([explicit_url] if explicit_url else []) + found_urls)
        sender = _first_value(row, ("sender", "from", "from_email", "email_address", "remitente"))
        campaign = _first_value(row, ("campaign", "campaign_id", "group", "domain"))
        if source == "url":
            url = explicit_url or body
            body = ""
            subject = ""
        group = campaign or sender or _domain(explicit_url) or (_domain(found_urls[0]) if found_urls else "")
        if not group:
            group = f"{source}-row-{len(records)}"
        records.append({
            "text": _clean_email_text(subject, body),
            "url": " ".join(url.split()),
            "label": label,
            "group": group.lower(),
            "source": source,
            "raw_subject": subject,
            "raw_body": body,
        })
    return records


def load_dataset(email_csv: Optional[Path], url_csv: Optional[Path], seed: int) -> pd.DataFrame:
    records: List[dict] = []
    if email_csv is not None:
        records.extend(_rows_from_csv(email_csv, "email"))
    if url_csv is not None:
        records.extend(_rows_from_csv(url_csv, "url"))
    if not records:
        records = make_synthetic_dataset(seed)
    frame = pd.DataFrame(records)
    frame = frame.drop_duplicates(subset=["text", "url", "label"]).reset_index(drop=True)
    if frame["label"].nunique() != 2:
        raise ValueError("Se requieren ejemplos de ambas clases (legítimo y phishing).")
    if len(frame) < 30:
        raise ValueError("El conjunto debe contener al menos 30 ejemplos después de eliminar duplicados.")
    return frame


def make_synthetic_dataset(seed: int, n_samples: int = 600) -> List[dict]:
    rng = np.random.default_rng(seed)
    benign_subjects = [
        "Resumen de su pedido", "Boletín semanal", "Actualización del equipo",
        "Recibo de su compra", "Agenda de la reunión", "Novedades de la biblioteca",
    ]
    benign_bodies = [
        "Hola, compartimos el resumen solicitado. Puede consultar la información en {url}.",
        "Gracias por participar. El calendario actualizado está disponible en {url}.",
        "Adjuntamos los detalles de la actividad. Para más información visite {url}.",
        "Su recibo está listo en el portal de demostración: {url}.",
    ]
    phishing_subjects = [
        "Acción urgente: verifique su cuenta", "Aviso de acceso inusual",
        "Su cuenta será suspendida", "Confirme el pago pendiente",
        "Actualice sus datos ahora",
    ]
    phishing_bodies = [
        "Detectamos un problema. Verifique su identidad inmediatamente en {url} para evitar el bloqueo.",
        "Su acceso requiere validación urgente. Confirme la contraseña y los datos de pago: {url}.",
        "La cuenta se suspenderá hoy. Abra {url} y complete la verificación de seguridad.",
        "Se retuvo una entrega. Pague la tarifa y confirme sus datos en {url}.",
    ]
    benign_hosts = ["portal.example", "news.example", "library.example", "shop.example", "team.example"]
    phish_hosts = [
        "secure-login.example", "account-verify.example", "update-payment.example",
        "signin-alert.example", "support-check.example",
    ]
    records: List[dict] = []
    for index in range(n_samples):
        label = int(index % 2)
        if label:
            host = str(rng.choice(phish_hosts))
            path = str(rng.choice(["/login/verify", "/account/confirm", "/billing/update", "/security/check"]))
            token = f"?session={rng.integers(10000, 99999)}"
            url = f"https://{host}{path}{token}"
            subject = str(rng.choice(phishing_subjects))
            body = str(rng.choice(phishing_bodies)).format(url=url)
        else:
            host = str(rng.choice(benign_hosts))
            path = str(rng.choice(["/help", "/events", "/account/receipt", "/weekly", "/schedule"]))
            url = f"https://{host}{path}"
            subject = str(rng.choice(benign_subjects))
            body = str(rng.choice(benign_bodies)).format(url=url)
            if index % 17 == 0:
                body = "Oferta especial: últimas horas para reservar. " + body

        group = f"synthetic-campaign-{rng.integers(0, 60):02d}"
        records.append({
            "text": _clean_email_text(subject, body),
            "url": url,
            "label": label,
            "group": group,
            "source": "synthetic",
            "raw_subject": subject,
            "raw_body": body,
        })
    return records


def grouped_train_validation_test(
    frame: pd.DataFrame, test_size: float, validation_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide solo por grupos y elige una partición viable con ambas clases en cada conjunto."""
    y = frame["label"].to_numpy(dtype=np.int64)
    groups = frame["group"].astype(str).to_numpy()
    if len(np.unique(groups)) < 3:
        raise ValueError("Se necesitan al menos tres grupos independientes para la partición sin fuga.")
    rng = np.random.default_rng(seed)
    candidates = []
    for split_seed in rng.integers(0, 2**31 - 1, size=160):
        first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=int(split_seed))
        train_val_idx, test_idx = next(first.split(np.zeros(len(y)), y, groups))
        relative_val = validation_size / (1.0 - test_size)
        second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=int(split_seed) + 1)
        local_train, local_val = next(second.split(
            np.zeros(len(train_val_idx)), y[train_val_idx], groups[train_val_idx]
        ))
        train_idx = train_val_idx[local_train]
        val_idx = train_val_idx[local_val]
        if any(np.unique(y[idx]).size < 2 for idx in (train_idx, val_idx, test_idx)):
            continue
        proportions = [len(train_idx) / len(y), len(val_idx) / len(y), len(test_idx) / len(y)]
        targets = [1.0 - validation_size - test_size, validation_size, test_size]
        size_error = sum((actual - target) ** 2 for actual, target in zip(proportions, targets))
        class_error = sum(abs(float(y[idx].mean()) - float(y.mean())) for idx in (train_idx, val_idx, test_idx))
        candidates.append((size_error + class_error * 0.02, train_idx, val_idx, test_idx))
    if not candidates:
        raise ValueError(
            "No se pudo crear una partición de entrenamiento/validación/prueba con ambas clases y grupos disjuntos. "
            "Aumente los datos o revise si los grupos están demasiado correlacionados con la etiqueta."
        )
    _, train_idx, val_idx, test_idx = min(candidates, key=lambda item: item[0])
    group_sets = [set(groups[idx]) for idx in (train_idx, val_idx, test_idx)]
    if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]:
        raise RuntimeError("Error interno: se detectó solapamiento de grupos.")
    return train_idx, val_idx, test_idx
