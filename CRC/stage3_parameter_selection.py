"""Compatibility entry point for the Stage 3 parameter and sequence workflow."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "sequence_generation" / "stage3_parameter_selection.py"),
        run_name="__main__",
    )
