"""One phone-compatible NDAP-8-P profile: 20 ms, single-frame simplex."""
import struct
import uuid
import zlib

import numpy as np
import ndap8_p_legacy as ndap
import ndap8_p
import single_frame_p as modem

PREFIX = b"NDAP-LAB2\x00"
ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
MAX_CAPTURE = 12 * ndap.SR
OFFSETS = (0, -8, 8, -16, 16, -32, 32, -64, 64, -112, 112, -144, 144)
DECODE_ERRORS = (ValueError, RuntimeError, IndexError, struct.error, zlib.error)


def encode(text, identity, alias=""):
    """Return a mono float waveform at 48 kHz."""
    ident = uuid.UUID(str(identity))
    n = ident.int >> 108
    label = alias.strip() or "".join(ALPHABET[(n >> i) & 31] for i in (15, 10, 5, 0))
    body, label = text.encode("utf-8"), label.encode("utf-8")
    if not 1 <= len(body) <= 512 or len(label) > 24:
        raise ValueError("Text must be 1-512 UTF-8 bytes; alias at most 24.")
    return modem.encode(PREFIX + ident.bytes + bytes([len(label)]) + label + body)


def decode(samples):
    """Decode one normalized 48 kHz mono capture; return unverified sender and text."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not modem.HEADER_END <= x.size <= MAX_CAPTURE or not np.all(np.isfinite(x)):
        raise ValueError("Expected one bounded 48 kHz mono capture.")
    peak = ndap8_p._onset(x)
    recovery_budget = 2
    for delta in OFFSETS:
        start = peak + delta
        if start < 0 or start + modem.HEADER_END > len(x):
            continue
        y = x[start:]
        mini = y[:modem.HEADER_END] / ndap8_p._envelope(modem.HEADER_END)
        try:
            h = ndap._mini_decode(mini, len(ndap8_p._SYNC), ndap8_p._MINI)
            if not modem.is_header(h) or not modem.valid_header(h):
                continue
            size = modem.frame_end(h["seglen"])
            if len(y) >= size:
                try:
                    return _unpack(modem.decode_payload(y[:size], h["seglen"]))
                except DECODE_ERRORS:
                    pass
            if len(y) < int(size / 1.0032) or not recovery_budget:
                continue
            recovery_budget -= 1
            y = y[:size + int(size * .0032) + 146]
            guesses = modem.timing_candidates(y, size)
            guesses.extend((ppm, 0) for ppm in (0, 800, -800, 1500, -1500, 2300, -2300, 3000, -3000))
            for ppm, offset in dict.fromkeys(guesses):
                target = np.arange(size) / (1 + ppm * 1.e-6) + offset
                if target[-1] >= len(y):
                    continue
                try:
                    corrected = np.interp(target, np.arange(len(y)), y, left=0., right=0.)
                    return _unpack(modem.decode_payload(corrected, h["seglen"], soft=True))
                except DECODE_ERRORS:
                    continue
        except DECODE_ERRORS:
            continue
    raise ValueError("No valid 20 ms Air Lab frame.")


def _unpack(packet):
    if not packet.startswith(PREFIX):
        raise ValueError("Not an identified Air Lab message.")
    body = packet[len(PREFIX):]
    if len(body) < 18 or body[16] > 24 or not 1 <= len(body) - 17 - body[16] <= 512:
        raise ValueError("Invalid Air Lab text or alias length.")
    end = 17 + body[16]
    return str(uuid.UUID(bytes=body[:16])), body[17:end].decode("utf-8"), body[end:].decode("utf-8")
