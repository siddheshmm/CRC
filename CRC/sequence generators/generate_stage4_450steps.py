"""Compatibility entry point for the 450-step Stage 4 sequence generator."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "sequence_generation" / "generate_stage4_450steps.py"),
        run_name="__main__",
    )
