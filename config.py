from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    seed: int = 42
    output_dir: Path = Path("artifacts")
    email_csv: Optional[Path] = None
    url_csv: Optional[Path] = None
    quick: bool = False
    test_size: float = 0.20
    validation_size: float = 0.20
    text_max_features: int = 1400
    url_max_features: int = 700
    batch_size: int = 64
    hidden_dim: int = 96
    dropout: float = 0.25
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 35
    patience: int = 7
    autoencoder_epochs: int = 30

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.email_csv is not None:
            self.email_csv = Path(self.email_csv)
        if self.url_csv is not None:
            self.url_csv = Path(self.url_csv)
        if not 0 < self.test_size < 1:
            raise ValueError("test_size debe estar entre 0 y 1.")
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size debe estar entre 0 y 1.")
        if self.test_size + self.validation_size >= 1:
            raise ValueError("La suma de test_size y validation_size debe ser menor que 1.")

    def as_serializable_dict(self) -> dict:
        result = asdict(self)
        return {key: str(value) if isinstance(value, Path) else value for key, value in result.items()}


def effective_config(config: Config) -> Config:
    if not config.quick:
        return config
    return Config(
        seed=config.seed,
        output_dir=config.output_dir,
        email_csv=config.email_csv,
        url_csv=config.url_csv,
        quick=True,
        test_size=config.test_size,
        validation_size=config.validation_size,
        text_max_features=min(config.text_max_features, 500),
        url_max_features=min(config.url_max_features, 300),
        batch_size=config.batch_size,
        hidden_dim=48,
        dropout=config.dropout,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        max_epochs=min(config.max_epochs, 12),
        patience=min(config.patience, 4),
        autoencoder_epochs=min(config.autoencoder_epochs, 10),
    )
