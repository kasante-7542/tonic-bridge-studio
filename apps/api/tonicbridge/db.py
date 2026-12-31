from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import settings

_connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    from . import models  # noqa: F401  (register tables)

    if settings.database_url.startswith("sqlite"):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns() -> None:
    """create_all never alters existing tables: add columns introduced after a database was created."""
    from sqlalchemy import inspect, text

    have = {c["name"] for c in inspect(engine).get_columns("jobs")}
    if "options" not in have:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN options JSON"))


def get_session():
    with SessionLocal() as session:
        yield session
