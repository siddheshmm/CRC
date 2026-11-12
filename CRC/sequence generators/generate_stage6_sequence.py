"""Compatibility entry point for the Stage 6 sequence generator."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "sequence_generation" / "generate_stage6_sequence.py"),
        run_name="__main__",
    )
