"""Compatibility entry point for the consolidated Stage 2 Block B/C analysis.

The maintained implementation is ``stage2_blockB_blockC_analysis.py``. This
historical filename remains available for existing commands and notes.
"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().with_name("stage2_blockB_blockC_analysis.py")),
        run_name="__main__",
    )
