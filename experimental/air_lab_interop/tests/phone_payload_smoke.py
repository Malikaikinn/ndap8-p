"""Exact round trips and basic corrupt-capture rejection for the one profile."""
import random
import sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve()
repo = next(p for p in here.parents if (p / "ndap.py").is_file())
sys.path[:0] = [str(here.parents[1] / "python"), str(repo)]
import air_lab

identity = "00000000-0000-4000-8000-000000000001"
rng = random.Random(27)
for message in ("hello", "".join(chr(rng.randrange(33, 127)) for _ in range(501))):
    wave = air_lab.encode(message, identity, "Fixture")
    capture = np.r_[np.zeros(7919), np.rint(wave * 30000) / 32768, np.zeros(12000)]
    assert air_lab.decode(capture) == (identity, "Fixture", message)
    try:
        air_lab.decode(capture[:len(capture) // 2])
    except ValueError:
        pass
    else:
        raise AssertionError("Truncated capture accepted")
    print(len(message.encode("utf-8")), "bytes: exact round trip and truncation rejected")
