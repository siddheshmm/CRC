"""Compatibility entry point for the Seed 43 500-step Stage 4 generator."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "sequence_generation" / "generate_stage4_500steps_seed43.py"),
        run_name="__main__",
    )
