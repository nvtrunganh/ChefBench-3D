"""Standalone optional video recording helper for external dataset/rollout capture."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def save_mp4(path: str | Path, frames: Sequence[np.ndarray], fps: int = 15) -> Path:
    """Write an H.264 `.mp4` video from a sequence of `uint8[H, W, 3]` RGB frames."""
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError(
            "Video recording requires optional dependencies. Install with: pip install 'chefbench3d[video]'"
        ) from exc

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        out,
        fps=int(fps),
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    return out
