"""UEFT-IDS: trust-gated online adaptation on top of AOC-IDS (see SPEC.md)."""

import os as _os

# joblib/loky shells out to `wmic` (absent on new Windows) to count cores; give it the count.
_os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(_os.cpu_count() or 1))
