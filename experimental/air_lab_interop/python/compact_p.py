"""Compact NDAP-8-P short-message wire frames."""
import struct
import zlib

import numpy as np

import ndap
import ndap8_p

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
MODE = ndap.MODES["C"]
MASK = [int(400 <= f <= 2200) for f in MODE.grid]
CFG = ndap._sel_cfg(MODE, MASK)[0]
SYNC = ndap8_p._SYNC
MAX_TEXT = 12
ALIAS_BUCKETS = (6, 12, 24)
VERSION = 0xA


def limits(alias_cap):
    info_bytes=1+3+2+2+MAX_TEXT+alias_cap+4
    coded_bits=len(ndap.CODE_GENS)*(8*info_bytes+6)
    samples=len(SYNC)+(ndap.PREAMBLE+-(-coded_bits//CFG.bits_per_sym))*(MODE.active+MODE.guard)
    return info_bytes,samples


def encode(code, seq, msg, alias):
    if not 1 <= len(code) <= 4 or any(c not in ALPHABET for c in code):
        raise ValueError("expected 1-4 code characters")
    if not 0 <= seq < 65536:
        raise ValueError("sequence out of range")
    raw=msg.encode("utf-8")
    if not 1 <= len(raw) <= MAX_TEXT:
        raise ValueError("use the full mode for larger text")
    wire_alias=(alias.strip() or code.zfill(4)).encode("utf-8")
    alias_cap=next((n for n in ALIAS_BUCKETS if len(wire_alias)<=n),None)
    if alias_cap is None:
        raise ValueError("alias exceeds 24 UTF-8 bytes")
    tag=(VERSION+ALIAS_BUCKETS.index(alias_cap))<<20
    for i,c in enumerate(code.zfill(4)):
        tag|=ALPHABET.index(c)<<((3-i)*5)
    body=b"\x00"+tag.to_bytes(3,"big")+struct.pack(">HBB",seq,len(raw),len(wire_alias))
    body+=(wire_alias+raw).ljust(alias_cap+MAX_TEXT,b"\x00")
    info=body+struct.pack(">I",zlib.crc32(body))
    bits=np.unpackbits(np.frombuffer(info,np.uint8))
    coded=ndap.conv_encode(bits,ndap.CODE_GENS)
    coded=ndap._permute(coded,ndap._data_perm_P(len(coded)))
    wave=np.r_[SYNC,ndap._modulate_bits_g(coded,CFG,MODE.guard)]
    samples=limits(alias_cap)[1]
    assert len(wave)==samples
    return wave*ndap8_p._envelope(samples)


def decode(x):
    if not limits(ALIAS_BUCKETS[0])[1]<=len(x)<=limits(ALIAS_BUCKETS[-1])[1]+ndap.SR:
        return None
    try:
        start=ndap8_p._onset(x)
    except ValueError:
        return None
    for shift in (0,-16,16,-32,32,-64,64,-112,112):
        lo=start+shift
        if lo<0:
            continue
        for tier,cap in enumerate(ALIAS_BUCKETS):
            info_bytes,samples=limits(cap)
            if lo+samples>len(x):
                continue
            got = decode_at(x, lo, tier)
            if got is not None:
                return got
    return None


def decode_at(x, lo, tier):
    cap = ALIAS_BUCKETS[tier]
    info_bytes, samples = limits(cap)
    raw = x[lo:lo+samples]
    slot = MODE.active + MODE.guard
    if len(raw) != samples:
        return None
    # Reject a burst cut off and followed by silence. A valid CRC alone
    # can survive erasures when the convolutional code reconstructs them.
    training = raw[len(SYNC):len(SYNC)+slot]
    tail = raw[-slot:]
    if np.linalg.norm(tail) < max(1e-7, .045*np.linalg.norm(training)):
        return None
    wave = raw / ndap8_p._envelope(samples)
    try:
        packet=ndap._decode_section(MODE,wave,len(SYNC),info_bytes,
                                    MASK,chan=(CFG,range(CFG.ntones),CFG))
        if len(packet)!=7+MAX_TEXT+cap:
            return None
        tag=int.from_bytes(packet[:3],"big")
        seq,count,label_count=struct.unpack(">HBB",packet[3:7])
        if tag>>20!=VERSION+tier or not 1<=count<=MAX_TEXT or not 1<=label_count<=cap:
            return None
        if any(packet[7+label_count+count:]):
            return None
        code="".join(ALPHABET[(tag>>i)&31] for i in (15,10,5,0))
        alias=packet[7:7+label_count].decode("utf-8")
        msg=packet[7+label_count:7+label_count+count].decode("utf-8")
        return code,seq,alias,msg
    except (ValueError,RuntimeError,IndexError,struct.error,zlib.error):
        return None
