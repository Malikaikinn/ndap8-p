"""Experimental opt-in NDAP-8-P simplex waveform. See NDAP8_P.md."""
import os
import struct
import zlib
import numpy as np
import ndap8_p_legacy as ndap

MAX_PAYLOAD=1024
MAX_CAPTURE=8*ndap.SR
_GRID=ndap._grid_freqs(400,2300,100)
_MINI=ndap.Cfg("ndap8-p-mini",_GRID,np.linspace(1.,.64,20),ndap.MINI_SYM,bits=[2]*20)
_MODE=ndap.MODES["B"]
_MASK=[int(400<=f<=3900) for f in _MODE.grid]
_PAYLOAD_CFG=ndap._sel_cfg(_MODE,_MASK)[0]


def _envelope(size):
    pulse=.5+.5*np.cos(2*np.pi*25*np.arange(size)/ndap.SR)
    return .60+.40*pulse*pulse


def _chirp():
    def tone(duration, low, high, gain):
        t=np.arange(round(duration*ndap.SR))/ndap.SR
        phase=2*np.pi*(low*t+.5*(high-low)*t*t/duration)
        edge=np.clip(np.minimum(t,duration-t)/.004,0,1)
        return gain*(.5-.5*np.cos(np.pi*edge))*np.sin(phase)
    return np.r_[tone(.046,580,1310,.50),np.zeros(round(.013*ndap.SR)),
                 tone(.061,900,2180,.64)]


_SYNC=_chirp()
_REFERENCE=_SYNC*_envelope(len(_SYNC))


def encode(data, session_id=None):
    """Encode 1–1024 bytes as one Mode B segment."""
    if not isinstance(data,bytes) or not 1<=len(data)<=MAX_PAYLOAD:
        raise ValueError("expected 1–1024 bytes")
    chunk,=ndap._split_work(data,_MODE)
    if session_id is None:
        session_id=int.from_bytes(os.urandom(2),"big")
    wave=np.r_[_SYNC,ndap._mini_encode("B",session_id,0,1,len(chunk),_MASK,
                 cfg=_MINI,final=True),ndap._encode_section(_MODE,chunk,_MASK)]
    return wave*_envelope(len(wave))


def _onset(x):
    n=1 << (len(x)+len(_REFERENCE)-2).bit_length()
    corr=np.fft.irfft(np.fft.rfft(x,n)*np.conj(np.fft.rfft(_REFERENCE,n)),n)[:len(x)-len(_REFERENCE)+1]
    energy=np.r_[0.,np.cumsum(x*x)]
    energy=np.maximum(energy[len(_REFERENCE):]-energy[:-len(_REFERENCE)],1.e-12)
    score=np.abs(corr)/(np.sqrt(energy)*np.linalg.norm(_REFERENCE))
    i=int(np.argmax(score))
    if score[i]<.25:
        raise ValueError("no NDAP-8-P sync")
    return i


def _body(stored, flags, size):
    if flags & ndap.FLAG_COMPRESSED:
        z=zlib.decompressobj()
        body=z.decompress(stored,size+1)
        if not z.eof or z.unused_data or z.unconsumed_tail:
            raise ValueError("invalid compressed section")
    else:
        body=stored
    if len(body)!=size:
        raise ValueError("section length does not match mini-header")
    data=body[:-4]
    if zlib.crc32(data)!=struct.unpack(">I",body[-4:])[0]:
        raise ValueError("message checksum mismatch")
    return data


def decode(samples):
    """Find and decode one complete burst from bounded, mono 48 kHz samples."""
    x=np.asarray(samples,dtype=float)
    if x.ndim!=1 or not len(_SYNC)+ndap._mini_len(_MINI)<len(x)<=MAX_CAPTURE or not np.all(np.isfinite(x)):
        raise ValueError("invalid capture")
    onset=_onset(x)
    for delta in (0,-8,8,-16,16,-32,32,-64,64,112,-112,144,-144):
        off=onset+delta
        if off<0:
            continue
        y=x[off:]/_envelope(len(x)-off)
        try:
            mini=ndap._mini_decode(y,len(_SYNC),_MINI)
            if (mini is None or mini["mode"]!="B" or mini["total"]!=1 or mini["index"]!=0
                or not mini["final"] or mini["mask"]!=_MASK or not 5<=mini["seglen"]<=MAX_PAYLOAD+4):
                continue
            sec=len(_SYNC)+ndap._mini_len(_MINI)
            size=mini["seglen"]
            # No stored section may be longer than its raw section. Limit
            # projection and RS work even when the capture contains more audio.
            blocks=(size+4+_MODE.rs_data-1)//_MODE.rs_data
            framed=255*blocks+ndap.HDR_LEN*((255*blocks+ndap.CHUNK-1)//ndap.CHUNK)
            syms=ndap.PREAMBLE+(8*framed+_PAYLOAD_CFG.bits_per_sym-1)//_PAYLOAD_CFG.bits_per_sym
            c=ndap._slots_coeffs(y,_PAYLOAD_CFG,_MODE.guard,sec,syms)
            vals=ndap._values_from_coeffs(c,_PAYLOAD_CFG,ndap.PREAMBLE)
            stored,flags=ndap._unframe_rs(ndap._values_to_stream(vals,_PAYLOAD_CFG),_MODE.rs_data,_MODE.rs_nsym)
            if len(stored)<=size:
                return _body(stored,flags,size)
        except (ValueError,RuntimeError,IndexError,struct.error,zlib.error):
            continue
    raise ValueError("no complete NDAP-8-P frame with a valid checksum")
