"""Compatibility entry point for the Seed 46 600-step Stage 4 generator."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "sequence_generation" / "generate_stage4_600steps_seed46.py"),
        run_name="__main__",
    )
