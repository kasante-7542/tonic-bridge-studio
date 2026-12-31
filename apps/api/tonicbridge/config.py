from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_here = Path(__file__).resolve()
# In the repo: <root>/apps/api/tonicbridge/config.py. In a container the package sits higher up,
# and every path comes from TB_* environment variables instead.
REPO_ROOT = _here.parents[3] if len(_here.parents) > 3 else _here.parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TB_", env_file=REPO_ROOT / ".env", extra="ignore")

    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'tonicbridge.db').as_posix()}"
    # Job queue between the API and the worker. Empty = a SQLite file in the data folder (no server needed).
    queue_url: str = ""
    data_dir: Path = REPO_ROOT / "data"
    registry_path: Path = REPO_ROOT / "models" / "registry.yaml"
    # Run pipeline tasks inline in the API process instead of the worker (tests).
    celery_eager: bool = False
    # Dev-only checkpoints (licence not cleared for commercial use) may run in development.
    allow_dev_only_models: bool = True
    max_upload_mb: int = 200
    # Where downloaded checkpoints live (never committed).
    model_dir: Path = REPO_ROOT / "data" / "models"
    # auto = GPU when available, falling back to CPU if the GPU runs out of memory.
    device: str = "auto"  # auto | cuda | cpu
    compact_cuda: bool = True  # fit RoFormer inference in local VRAM on <= 3 GiB CUDA cards
    # Run a second copy of the model on the CPU alongside the GPU (auto: when there are >= 6 cores and
    # 5 GB of free RAM; ~17% faster, +3 GB RAM). cpu_threads 0 = all cores but two.
    cpu_helper: str = "auto"  # auto | on | off
    cpu_threads: int = 0
    cors_origins: list[str] = ["http://localhost:5173"]


settings = Settings()


def queue_url() -> str:
    if settings.queue_url:
        return settings.queue_url
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return f"sqla+sqlite:///{(settings.data_dir / 'queue.db').as_posix()}"
