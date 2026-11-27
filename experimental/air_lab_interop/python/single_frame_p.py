"""Experimental, single-frame resilient NDAP-8-P payload.

Two pips and a CRC-gated mini header, followed by one interleaved
rate-1/3 convolutional frame. The mini's next_speaker value 3 is
reserved for this private simplex profile, not duplex negotiation.
"""
import secrets
import struct
import zlib

import numpy as np
import ndap
import ndap8_p

MODE = ndap.MODES["C"]
MASK = [int(400 <= f <= 2200) for f in MODE.grid]
TONES = np.arange(400, 2301, 100)
CFG = ndap.Cfg("resilient-p-single", TONES, np.linspace(1., .72, len(TONES)), 480,
               bits=[2] * len(TONES))
GUARD = 240
SLOT = CFG.sym + GUARD
HEADER_END = len(ndap8_p._SYNC) + ndap._mini_len(ndap8_p._MINI)
MAX_RAW = 11 + 16 + 1 + 24 + 512
MAX_INFO = MAX_RAW + 7
MARKER = 3
STEADY_MARKER = 2
STEADY_CFG = ndap.Cfg("resilient-p-steady", TONES, np.linspace(1., .72, len(TONES)), 960,
                      bits=[2] * len(TONES))


def profile(steady):
    cfg = STEADY_CFG if steady else CFG
    return cfg, cfg.sym+GUARD


def frame_end(length, steady=False):
    cfg, slot = profile(steady)
    coded = len(ndap.CODE_GENS) * (length * 8 + ndap.K_TAIL)
    return HEADER_END + (ndap.PREAMBLE + -(-coded // cfg.bits_per_sym)) * slot


def is_header(h):
    return h is not None and h["mode"] == "C" and h["mask"] == MASK and h["next_speaker"] in (MARKER, STEADY_MARKER)


def valid_header(h):
    return (h["index"], h["total"], h["final"], h["token"]) == (0, 1, True, None) and 8 <= h["seglen"] <= MAX_INFO


def encode(data, steady=False):
    cfg, _ = profile(steady)
    if not 1 <= len(data) <= MAX_RAW:
        raise ValueError("invalid one-frame P payload size")
    stored, flags = ndap._stored_of(data)
    body = struct.pack(">BH", flags, len(data)) + stored
    info = body + struct.pack(">I", zlib.crc32(body))
    bits = np.unpackbits(np.frombuffer(info, np.uint8))
    coded = ndap.conv_encode(bits, ndap.CODE_GENS)
    coded = ndap._permute(coded, ndap._data_perm_P(len(coded)))
    wave = np.r_[ndap8_p._SYNC,
                 ndap._mini_encode("C", secrets.randbits(16), 0, 1, len(info), MASK,
                                   cfg=ndap8_p._MINI, final=True, next_speaker=STEADY_MARKER if steady else MARKER),
                 ndap._modulate_bits_g(coded, cfg, GUARD)]
    assert len(wave) == frame_end(len(info), steady)
    return wave * ndap8_p._envelope(len(wave))


def decode_payload(samples, length, soft=False, steady=False):
    cfg, slot = profile(steady)
    if not 8 <= length <= MAX_INFO or len(samples) != frame_end(length, steady):
        raise ValueError("invalid one-frame P size")
    coded_len = len(ndap.CODE_GENS) * (length * 8 + ndap.K_TAIL)
    slots = (len(samples) - HEADER_END) // slot
    payload = samples[HEADER_END:].reshape(slots, slot)
    if np.linalg.norm(payload[-1]) < max(1e-7, .045*np.linalg.norm(payload[0])):
        raise ValueError("missing one-frame P tail")
    unpulsed = samples / ndap8_p._envelope(len(samples))
    coeffs = ndap._slots_coeffs(unpulsed, cfg, GUARD, HEADER_END, slots)
    soft_bits = ndap._qpsk_llrs(coeffs)
    if soft:
        # Differential phase is unreliable when either of the two slots
        # fades. The stock metric uses only the later slot's amplitude.
        a, b = np.abs(coeffs[:-1]), np.abs(coeffs[1:])
        previous = a / (np.median(a, axis=1, keepdims=True) + 1e-12)
        current = b / (np.median(b, axis=1, keepdims=True) + 1e-12)
        weight = np.clip(previous / (current + 1e-12), .02, 1.)
        # Also erase across a broadband fade, which the per-row median
        # would otherwise rescale as if it were strong.
        row = np.minimum(np.median(a, axis=1), np.median(b, axis=1))
        weight *= np.clip(row / (np.median(row) + 1e-12), .02, 1.)[:, None]
        soft_bits *= weight[..., None]
    llrs = ndap._llrs_to_chan(soft_bits, cfg, ndap.PREAMBLE, coded_len)
    decoded = ndap.viterbi_decode(ndap._unpermute(llrs, ndap._data_perm_P(coded_len)),
                                  length * 8, ndap.CODE_GENS)
    info = np.packbits(decoded).tobytes()
    body = info[:-4]
    if zlib.crc32(body) != int.from_bytes(info[-4:], "big"):
        raise ValueError("one-frame P checksum mismatch")
    flags, raw_len = struct.unpack(">BH", body[:3])
    if flags not in (0, ndap.FLAG_COMPRESSED) or not 1 <= raw_len <= MAX_RAW:
        raise ValueError("invalid one-frame P header")
    data = body[3:]
    if flags == ndap.FLAG_COMPRESSED:
        z = zlib.decompressobj()
        data = z.decompress(data, raw_len + 1)
        if not z.eof or z.unused_data or z.unconsumed_tail:
            raise ValueError("invalid one-frame P compressed payload")
    if len(data) != raw_len:
        raise ValueError("one-frame P payload length mismatch")
    return data


def timing_candidates(samples, frame_samples, steady=False):
    """Use known guard gaps to estimate clock rate without guessing message bits."""
    cfg, slot = profile(steady)
    rows = np.arange((frame_samples - HEADER_END) // slot)
    if len(rows) < 12:
        return []
    rows = rows[np.linspace(1, len(rows)-2, min(110, len(rows)-2), dtype=int)]
    offsets = np.arange(-96, 97, 16)
    periods = np.arange(-3200, 3201, 100)
    scale = 1. / (1.+periods[:, None, None]*1e-6)
    center = offsets[None, :, None]
    base = HEADER_END+rows[None, None, :]*slot
    energy = np.r_[0., np.cumsum(samples*samples)]
    def mean(begin, end):
        lo = np.clip(np.rint((base+begin)*scale+center).astype(int), 0, len(samples))
        hi = np.clip(np.rint((base+end)*scale+center).astype(int), 0, len(samples))
        return (energy[hi]-energy[lo])/np.maximum(hi-lo,1)
    active=mean(100, cfg.sym-100)
    quiet=mean(cfg.sym+45,slot-45)
    # Penalize moving the end of the guard into the next symbol's onset.
    # A broad flat optimum is sorted toward small origin offsets.
    score=np.median((active-quiet)/(active+quiet+1.e-8),axis=-1)
    score-=abs(offsets[None,:])*.000025
    flattened=np.argsort(score,axis=None)[::-1]
    result=[]
    for rank in flattened:
        i,j=np.unravel_index(rank,score.shape)
        p,d=int(periods[i]),int(offsets[j])
        if all(abs(p-pp)>200 or abs(d-dd)>32 for pp,dd in result):
            result.append((p,d))
        if len(result)==3:
            break
    return result
