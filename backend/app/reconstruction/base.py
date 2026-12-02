from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.reconstruction.models import VideoReconstructionResult


class VideoReconstructor(ABC):
    backend_name: str
    model_id: str

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        ...

    @abstractmethod
    def reconstruct_keyframes(
        self,
        video_id: str,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
    ) -> VideoReconstructionResult:
        ...

    def reconstruct_video(
        self,
        video_id: str,
        source_path: Path,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
        video_meta: Any | None = None,
    ) -> VideoReconstructionResult:
        del source_path, video_meta
        return self.reconstruct_keyframes(
            video_id,
            frames,
            reconstruction_id=reconstruction_id,
        )
