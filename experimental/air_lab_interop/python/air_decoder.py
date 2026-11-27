import unicodedata
import numpy as np
import ndap

LAB_PREFIX = b"NDAP-LAB1\x00"
MAX_TEXT_BYTES = 160
KNOWN = {
    b"NDAP AIR LAB: BLACKVIEW TO REDMI": "Received: Test A (fixture, not paired identity)",
    b"NDAP AIR LAB: REDMI TO BLACKVIEW": "Received: Test B (fixture, not paired identity)",
}

def display_text(body, multiline=True):
    return "".join(c for c in body if (multiline and c in "\n\t") or not unicodedata.category(c).startswith("C"))

def encode_custom(text):
    body = text.encode("utf-8")
    if not body or len(body) > MAX_TEXT_BYTES:
        raise ValueError("Custom lab messages must be 1-160 UTF-8 bytes.")
    signal = ndap.encode_adaptive(LAB_PREFIX + body, "C")
    return np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()

def _decode(x):
    try:
        return ndap.decode_adaptive(x)
    except (ValueError, RuntimeError):
        pass
    ref = ndap.sounding_burst()
    if x.size < ref.size + 24000:
        return None
    rms = np.max(np.abs(x))
    if not np.isfinite(rms) or rms < 0.001:
        return None
    n = 1 << (x.size + ref.size - 2).bit_length()
    cc = np.fft.irfft(np.fft.rfft(x,n)*np.conj(np.fft.rfft(ref,n)),n)[:x.size-ref.size+1]
    cumsq = np.r_[0., np.cumsum(x*x)]
    energy = np.maximum(cumsq[ref.size:]-cumsq[:-ref.size], 1e-12)
    match = np.abs(cc)/(np.sqrt(energy)*np.linalg.norm(ref))
    start = int(match.argmax())
    if float(match[start]) < .20:
        return None
    adjusted = x * (.8/rms)
    # Tight bounded timing search for acoustic capture drift. Every
    # acceptance still goes through NDAP's unmodified error checks.
    offsets = [0,112,120,128,136,144,152,160,-112,-120,-128,-136,-144,-152,-160,
               32,-32,64,-64,96,-96,192,-192,240,-240,256,-256]
    for shift in offsets:
        try:
            burst = start+shift
            if burst < 0:
                continue
            got = ndap.decode_adaptive(adjusted, start=burst)
            return got
        except (ValueError, RuntimeError):
            continue
    return None

def lab_decode(pcm):
    x = np.array(pcm, dtype=np.float64) / 32768.0
    if x.ndim != 1 or x.size > 7 * 48000 or x.size < 9600:
        return "No verified packet (capture length)."
    payload = _decode(x)
    if payload is None:
        return "No verified NDAP packet."
    if payload in KNOWN:
        return KNOWN[payload]
    if payload.startswith(LAB_PREFIX):
        part = payload[len(LAB_PREFIX):]
        if not 0 < len(part) <= MAX_TEXT_BYTES:
            return "Custom packet ignored: bad length."
        try:
            body = part.decode("utf-8", errors="strict")
        except UnicodeError:
            return "Custom packet ignored: invalid text."
        body = "".join(c for c in body if c in "\n\t" or not unicodedata.category(c).startswith("C"))
        return "Received: Unpaired lab device\n> " + body.replace("\n", "\n> ")
    return "Other packet ignored: not an Air Lab message."
