"""Fail (exit 1) if nwbinspector reports anything at or above BEST_PRACTICE_VIOLATION.

The nwbinspector CLI exits 0 even when it finds issues, so CI uses this instead.
Usage: python tools/check_nwb.py file.nwb [file2.nwb ...]
"""

import sys

from nwbinspector import Importance, inspect_nwbfile

bad = 0
for path in sys.argv[1:]:
    for m in inspect_nwbfile(nwbfile_path=path):
        if m.importance.value >= Importance.BEST_PRACTICE_VIOLATION.value:
            print(f"{path}: {m.importance.name}: {m.check_function_name}: {m.message}")
            bad += 1
print(f"{bad} issue(s) at BEST_PRACTICE_VIOLATION or above")
sys.exit(1 if bad else 0)
