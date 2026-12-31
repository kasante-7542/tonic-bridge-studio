"""The stage contract: stage(input) -> output + confidence + provenance.

Every stage consumes named inputs (role -> file) and produces named outputs, so any model can be
swapped without touching the rest of the pipeline.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class StageContext:
    job_id: str
    workdir: Path                 # this stage's output folder
    inputs: dict[str, Path]       # role -> file produced by earlier stages (plus "source")
    # live progress for the UI: message and, when known, this stage's completion 0..1
    report: Callable[[str, float | None], None] = lambda _msg, _frac=None: None
    cancelled: Callable[[], bool] = lambda: False  # True once the user has cancelled the job
    options: dict = field(default_factory=dict)    # the job's upload choices (quality, preview range)

    @property
    def fast(self) -> bool:
        return self.options.get("quality", "fast") != "best"


@dataclass
class StageOutput:
    artifacts: dict[str, Path] = field(default_factory=dict)  # role -> file
    kind: str = "audio"
    confidence: float | None = None
    provenance: dict = field(default_factory=dict)
    message: str = ""


class Stage(Protocol):
    name: str
    label: str

    def run(self, ctx: StageContext) -> StageOutput: ...
