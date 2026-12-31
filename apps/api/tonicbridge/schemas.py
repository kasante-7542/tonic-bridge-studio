from datetime import datetime

from pydantic import BaseModel, ConfigDict


class _ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class StageRunOut(_ORM):
    position: int
    name: str
    label: str
    status: str
    confidence: float | None
    message: str | None
    provenance: dict
    started_at: datetime | None
    finished_at: datetime | None


class ArtifactOut(_ORM):
    id: str
    stage: str
    kind: str
    role: str
    provenance: dict


class JobOut(_ORM):
    id: str
    filename: str
    status: str
    current_stage: str | None
    progress: float
    error: str | None
    consent_training: bool
    options: dict | None = None
    created_at: datetime
    updated_at: datetime


class JobDetail(JobOut):
    stages: list[StageRunOut]
    artifacts: list[ArtifactOut]


class ModelLicence(BaseModel):
    code: str
    weights: str
    data: str


class ModelEntryOut(BaseModel):
    id: str
    stage: str
    name: str
    status: str
    source: str
    licence: ModelLicence
    notes: str = ""


class Health(BaseModel):
    status: str
    version: str
