"""Compatibility entry point for the 30-second 600-step Stage 4 generator."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "sequence_generation" / "generate_stage4_600steps_ts30.py"),
        run_name="__main__",
    )
