from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Ahead of every entry the start put on the path, where the path names the checkout already
# as well: behind an entry that holds another `scripts` or cupano, PYTHONPATH's other
# checkout say, the tests would import that one's and run it. pytest's default import mode
# puts the tests' own directory first again before it imports a test file; that directory
# holds neither.
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))
