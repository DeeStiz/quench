"""Put tests/reference, the Python test oracle, on sys.path.

The modules there (native_forward, native_stages, ...) are the Python runner
the C engine was ported from. They are kept only as the bit-exact reference
for the parity tests and the tools that trace or measure it; nothing on the
inference path imports them.
"""
import sys
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "tests" / "reference"
if str(REFERENCE) not in sys.path:
    sys.path.insert(0, str(REFERENCE))
