from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = project_root / "data" / "raw"
    processed_dir: Path = project_root / "data" / "processed"
    outputs_dir: Path = project_root / "data" / "outputs"
    config_dir: Path = project_root / "config"

    ollama_base_url: str = "http://localhost:11434"
    orchestrator_model: str = "gemma4:e2b"
    worker_model_small: str = "qwen2.5:1.5b"
    worker_model_medium: str = "gemma3:1b"

    chroma_persist_dir: Path = project_root / "data" / "chroma_db"

    anomaly_weights: dict = {
        "column": 0.10,
        "multivariate": 0.15,
        "entity": 0.10,
        "temporal": 0.10,
        "supervized": 0.55,
    }

    sample_size: int | None = None

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
