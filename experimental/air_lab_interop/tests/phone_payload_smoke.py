"""Offline round trips for the two Android 0.4.9 long-message encodings."""
import random
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
repo = next(p for p in here.parents if (p / "ndap.py").is_file())
sys.path[:0] = [str(here.parents[1] / "python"), str(repo)]
from stream_decoder import STEP, StreamDecoder, encode_for_phone

rng = random.Random(27)
message = "".join(chr(rng.randrange(33, 127)) for _ in range(501))
for fast in (False, True):
    audio = encode_for_phone(
        message, "00000000-0000-4000-8000-000000000001", "Fixture",
        True, True, True, fast, True,
    )
    samples = np.r_[np.zeros(12000, np.int16), np.frombuffer(audio, "<i2"),
                    np.zeros(12000, np.int16)]
    decoder = StreamDecoder(True)
    results = []
    for offset in range(0, len(samples), STEP):
        results.extend(decoder.feed(samples[offset:offset + STEP]))
    assert len(results) == 1 and results[0].split("\n> ", 1)[-1] == message, results
    print(("fast" if fast else "slow"), "501-byte round trip passed")
