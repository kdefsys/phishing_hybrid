from copy import deepcopy
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def fit_logistic_baselines(
    x_text: csr_matrix,
    x_url: csr_matrix,
    y: np.ndarray,
    seed: int,
) -> Dict[str, LogisticRegression]:
    models: Dict[str, LogisticRegression] = {}
    for name, matrix in (
        ("text_only", x_text),
        ("url_only", x_url),
        ("logistic_baseline", hstack([x_text, x_url], format="csr")),
    ):
        model = LogisticRegression(
            max_iter=1000, class_weight="balanced", solver="liblinear",
            random_state=seed,
        )
        model.fit(matrix, y)
        models[name] = model
    return models


class HybridNetwork(nn.Module):
    def __init__(self, text_dim: int, url_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        branch_dim = max(hidden_dim // 2, 8)
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, branch_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.url_branch = nn.Sequential(
            nn.Linear(url_dim, branch_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(branch_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, text: torch.Tensor, url: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.text_branch(text), self.url_branch(url)], dim=1)
        return self.fusion(fused).squeeze(1)


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        hidden = max(4, min(16, input_dim))
        latent = max(2, min(8, hidden // 2))
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, latent), nn.ReLU(),
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


def _dense_batch(matrix: csr_matrix, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(matrix[indices].toarray(), dtype=torch.float32, device=device)


def _probabilities(
    model: HybridNetwork, x_text: csr_matrix, x_url: csr_matrix,
    batch_size: int, device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_text.shape[0], batch_size):
            ids = np.arange(start, min(start + batch_size, x_text.shape[0]))
            output = model(_dense_batch(x_text, ids, device), _dense_batch(x_url, ids, device))
            logits.append(output.cpu().numpy())
    values = np.concatenate(logits)
    return values, 1.0 / (1.0 + np.exp(-np.clip(values, -40, 40)))


def train_hybrid_network(
    x_text_train: csr_matrix,
    x_url_train: csr_matrix,
    y_train: np.ndarray,
    x_text_val: csr_matrix,
    x_url_val: csr_matrix,
    y_val: np.ndarray,
    config,
) -> Tuple[HybridNetwork, List[dict], np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridNetwork(
        x_text_train.shape[1], x_url_train.shape[1],
        config.hidden_dim, config.dropout,
    ).to(device)
    positives = max(int(y_train.sum()), 1)
    negatives = max(len(y_train) - positives, 1)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / positives], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2,
    )
    rng = np.random.default_rng(config.seed)
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history: List[dict] = []
    for epoch in range(config.max_epochs):
        model.train()
        indices = rng.permutation(len(y_train))
        batch_losses = []
        for start in range(0, len(indices), config.batch_size):
            batch_ids = indices[start:start + config.batch_size]
            text_batch = _dense_batch(x_text_train, batch_ids, device)
            url_batch = _dense_batch(x_url_train, batch_ids, device)
            target = torch.as_tensor(y_train[batch_ids], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(text_batch, url_batch)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        val_logits, _ = _probabilities(model, x_text_val, x_url_val, config.batch_size, device)
        val_loss = float(log_loss(y_val, 1.0 / (1.0 + np.exp(-np.clip(val_logits, -40, 40))), labels=[0, 1]))
        train_loss = float(np.mean(batch_losses))
        scheduler.step(val_loss)
        history.append({
            "epoch": epoch + 1,
            "train_weighted_bce": train_loss,
            "validation_log_loss": val_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    val_logits, val_prob = _probabilities(model, x_text_val, x_url_val, config.batch_size, device)
    return model, history, val_logits, val_prob


def predict_hybrid(
    model: HybridNetwork, x_text: csr_matrix, x_url: csr_matrix,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    return _probabilities(model, x_text, x_url, batch_size, device)


def train_autoencoder(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    config,
) -> Tuple[Autoencoder, List[dict], np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(train_features.shape[1]).to(device)
    normal = train_features[train_labels == 0]
    if len(normal) < 8:
        raise ValueError("El train debe incluir al menos 8 ejemplos legítimos para ajustar el Autoencoder.")
    tensor = torch.as_tensor(normal, dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(tensor), batch_size=config.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()
    history: List[dict] = []
    for epoch in range(config.autoencoder_epochs):
        model.train()
        losses = []
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "train_reconstruction_mse": float(np.mean(losses))})
    train_errors = reconstruction_errors(model, train_features)
    val_errors = reconstruction_errors(model, validation_features)
    return model, history, train_errors, val_errors


def reconstruction_errors(model: Autoencoder, values: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(values), 256):
            batch = torch.as_tensor(values[start:start + 256], dtype=torch.float32, device=device)
            errors = torch.mean((model(batch) - batch) ** 2, dim=1)
            chunks.append(errors.cpu().numpy())
    return np.concatenate(chunks)
