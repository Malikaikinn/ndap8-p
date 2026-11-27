"""Bounded live NDAP-8 simplex decoder. Raw audio is rolling RAM only."""
import json
import secrets
import struct
import uuid
import zlib

import numpy as np
import ndap
import ndap8_p
import compact_p
import single_frame_p
from air_decoder import KNOWN, LAB_PREFIX, MAX_TEXT_BYTES as LEGACY_TEXT_BYTES, display_text

PREFIX = b"NDAP-LAB2\x00"
MAX_ALIAS = 24
MAX_TEXT_BYTES = 512
MAX_SEGMENTS = (len(PREFIX) + 16 + 1 + MAX_ALIAS + MAX_TEXT_BYTES + 4
                + ndap.MODES["C"].seg_cap - 1) // ndap.MODES["C"].seg_cap
MAX_BURST = 12 * ndap.SR
STEP = 2048
_ROBUST_MODE=ndap.MODES["C"]
_ROBUST_MASK=[int(400<=f<=2200) for f in _ROBUST_MODE.grid]
_ROBUST_CFG=ndap._sel_cfg(_ROBUST_MODE,_ROBUST_MASK)[0]
_ROBUST_MINI=ndap._mini_len(ndap8_p._MINI)
_ROBUST_SLOT=_ROBUST_MODE.active+_ROBUST_MODE.guard
_ROBUST_MAX_BURST=(len(ndap8_p._SYNC)+MAX_SEGMENTS*(
    _ROBUST_MINI+(ndap.PREAMBLE+
        -(-(len(ndap.CODE_GENS)*((_ROBUST_MODE.seg_cap+5)*8+6))//
          _ROBUST_CFG.bits_per_sym))*_ROBUST_SLOT))
SHIFTS = (0, 128, 144, 112, 160, -128, -144, -112, -160, 16, -16, 32, -32,
          48, -48, 64, -64, 80, -80, 96, -96, 120, 136, 152, -120, -136, -152,
          192, -192, 240, -240, 256, -256)


def _encode_robust(payload):
    chunks=ndap._split_work(payload,_ROBUST_MODE)
    sid=int.from_bytes(uuid.uuid4().bytes[:2],"big")
    sections=[ndap8_p._SYNC]
    for i,chunk in enumerate(chunks):
        sections.append(ndap._mini_encode(
            "C",sid,i,len(chunks),ndap._seg_stored_len(_ROBUST_MODE,chunk),
            _ROBUST_MASK,cfg=ndap8_p._MINI,final=i==len(chunks)-1))
        sections.append(ndap._encode_section(_ROBUST_MODE,chunk,_ROBUST_MASK,_ROBUST_CFG))
    wave=np.concatenate(sections)
    return wave*ndap8_p._envelope(len(wave))


def encode_identified(text, identity, alias, purr=False, robust=False):
    body = text.encode("utf-8")
    label = alias.strip().encode("utf-8")
    if not 0 < len(body) <= MAX_TEXT_BYTES or len(label) > MAX_ALIAS:
        raise ValueError("Air Lab text or alias length is out of range.")
    payload = PREFIX + uuid.UUID(identity).bytes + bytes([len(label)]) + label + body
    if purr:
        signal=_encode_robust(payload) if robust else ndap8_p.encode(payload)
    else:
        signal=ndap.encode_adaptive(payload,"C")
    return np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()


def short_id(identity):
    n = uuid.UUID(identity).int >> 108
    return "".join(compact_p.ALPHABET[(n >> i) & 31] for i in (15, 10, 5, 0))


def encode_for_phone(text, identity, alias, purr, robust, compact, single=False, steady=False):
    alias = alias.strip() or short_id(identity)
    if purr and compact and 0 < len(text.encode("utf-8")) <= compact_p.MAX_TEXT:
        signal = compact_p.encode(short_id(identity), secrets.randbits(16), text, alias)
        return np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()
    if purr and single and len(text.encode("utf-8")) > compact_p.MAX_TEXT:
        body = text.encode("utf-8")
        label = alias.encode("utf-8")
        if len(label) > MAX_ALIAS or len(body) > MAX_TEXT_BYTES:
            raise ValueError("Air Lab text or alias length is out of range.")
        data = PREFIX + uuid.UUID(identity).bytes + bytes([len(label)]) + label + body
        signal = single_frame_p.encode(data, steady)
        return np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()
    return encode_identified(text, identity, alias, purr, robust)


def sender_display(code, alias, labels):
    return f"{labels.get(code) or alias or code} ({code})"


class _CompactTiming:
    OFFSETS = (0, -8, 8, -16, 16, -32, 32, -64, 64, -112, 112, -144, 144)

    def __init__(self, start):
        self.start = start
        self.tier = 0

    def advance(self, x, base, end):
        while self.tier < len(compact_p.ALIAS_BUCKETS):
            _, length = compact_p.limits(compact_p.ALIAS_BUCKETS[self.tier])
            if end < self.start + length + max(self.OFFSETS):
                return None
            for offset in self.OFFSETS:
                lo = self.start + offset - base
                if lo >= 0:
                    found = compact_p.decode_at(x, lo, self.tier)
                    if found is not None:
                        return found
            self.tier += 1
        return False


def describe(payload, labels=None):
    if payload in KNOWN:
        return KNOWN[payload]
    try:
        if payload.startswith(PREFIX):
            rest = payload[len(PREFIX):]
            if len(rest) < 18:
                return ""
            identity = str(uuid.UUID(bytes=rest[:16]))
            n = rest[16]
            if n > MAX_ALIAS or not 0 < len(rest) - 17 - n <= MAX_TEXT_BYTES:
                return ""
            alias = display_text(rest[17:17+n].decode("utf-8"), multiline=False).strip()
            body = display_text(rest[17+n:].decode("utf-8"))
            sender = sender_display(short_id(identity), alias, labels or {}) if labels is not None else (f"{alias} ({identity})" if alias else identity)
            return f"Received \u2022 {sender} [unverified]\n> " + body.replace("\n", "\n> ")
        if payload.startswith(LAB_PREFIX):
            rest = payload[len(LAB_PREFIX):]
            if 0 < len(rest) <= LEGACY_TEXT_BYTES:
                body = display_text(rest.decode("utf-8"))
                return "Received \u2022 Legacy lab packet (no sender ID)\n> " + body.replace("\n", "\n> ")
    except (UnicodeError, ValueError):
        pass
    return ""


class _Timing:
    def __init__(self, start):
        self.start = start
        self.pos = start + ndap.SND_LEN
        self.chunks = []
        self.first = self.head = None
        self.need = self.pos + ndap.MINI_LEN

    def advance(self, x, base, end):
        # None means incomplete, False means invalid, bytes means verified.
        while end >= self.need:
            if self.head is None:
                m = ndap._mini_decode(x, self.pos - base)
                if m is None:
                    return False
                i = len(self.chunks)
                if (m["index"] != i or not 1 <= m["total"] <= MAX_SEGMENTS
                        or m["final"] != (i == m["total"] - 1)):
                    return False
                if self.first is None:
                    self.first = m
                elif any(m[k] != self.first[k] for k in
                         ("session", "mode", "total", "mask", "token")):
                    return False
                self.mc = ndap.MODES[m["mode"]]
                self.sec = self.pos + ndap.MINI_LEN
                if self.mc.code == "conv":
                    if not 5 <= m["seglen"] <= self.mc.seg_cap + 5:
                        return False
                    nbits = len(ndap.CODE_GENS) * (m["seglen"] * 8 + 6)
                else:
                    # All supported Air Lab A/B frames fit one RS block.
                    if not 0 < m["seglen"] <= self.mc.rs_data - 4:
                        return False
                    nbits = 8 * (255 + ndap.HDR_LEN * -(-255 // ndap.CHUNK))
                cfg = ndap._sel_cfg(self.mc, m["mask"])[0]
                bps = cfg.bits_per_sym
                if bps <= 0:
                    return False
                self.pos = self.sec + (ndap.PREAMBLE + -(-nbits // bps)) * (self.mc.active + self.mc.guard)
                self.need = self.pos
                self.head = m
                continue
            m = self.head
            try:
                chunk = ndap._decode_section(self.mc, x[:self.pos-base], self.sec-base, m["seglen"], m["mask"])
            except (ValueError, RuntimeError, IndexError, struct.error):
                return False
            self.chunks.append(chunk)
            self.head = None
            self.need = self.pos + ndap.MINI_LEN
            if m["final"]:
                work = b"".join(self.chunks)
                if len(work) < 5 or zlib.crc32(work[:-4]) != int.from_bytes(work[-4:], "big"):
                    return False
                return work[:-4]
        return None


_PURR_PROJECTOR=None

def _purr_slots(y,cfg,guard,start,count):
    # Regularization prevents the least-squares detector from amplifying
    # reverberated symbol edges and small capture offsets. Transmit waveform
    # and stock NDAP modes are unchanged.
    global _PURR_PROJECTOR
    if _PURR_PROJECTOR is None:
        basis=cfg.basis()[2]
        u,s,v=np.linalg.svd(basis,full_matrices=False)
        _PURR_PROJECTOR=(v.conj().T*(s/(s*s+(.20*s[0])**2)))@u.conj().T
    slot=cfg.sym+guard
    data=y[start:start+count*slot]
    if len(data)!=count*slot:
        raise ValueError("incomplete symbols")
    return (data.reshape(count,slot)[:,:cfg.sym]@_PURR_PROJECTOR.T)[:,:cfg.ntones]


# The first two wire symbols follow a recoverable RS header, so their
# transmitted phases can be regenerated without knowing any message bytes.
# Estimate a short phone/room response and use its filtered tone basis only
# when the ordinary differential detector cannot verify the payload.
_PURR_EQ_TAPS=96
_PURR_EQ_MODELS={}
_PURR_EQ_BASIS=None


def _purr_equalized(y, raw, start, stored, blocks, flags):
    global _PURR_EQ_BASIS
    cfg=ndap8_p._PAYLOAD_CFG
    slot=cfg.sym+ndap8_p._MODE.guard
    ntrain=ndap.PREAMBLE+2
    taps=_PURR_EQ_TAPS
    key=(stored,blocks,flags)
    model=_PURR_EQ_MODELS.get(key)
    if model is None:
        header=b"N8"+struct.pack(">IHB",stored,blocks,flags)
        wire=ndap.rs_encode(header,ndap.HDR_NSYM)
        known=ndap._modulate_g(wire,cfg,ndap8_p._MODE.guard)
        known=known[:ntrain*slot].reshape(ntrain,slot)
        hist=np.lib.stride_tricks.sliding_window_view(
            np.pad(known,((0,0),(taps-1,0))),taps,axis=1)[:,:,::-1]
        scale=np.linalg.norm(hist,axis=(1,2))
        train=(hist/scale[:,None,None]).reshape(-1,taps)
        model=(train,scale,train.T@train+.01*np.eye(taps))
        if len(_PURR_EQ_MODELS)>=2:
            _PURR_EQ_MODELS.pop(next(iter(_PURR_EQ_MODELS)))
        _PURR_EQ_MODELS[key]=model
    train,scale,gram=model
    observed=raw[start:start+ntrain*slot].reshape(ntrain,slot)
    observed=(observed/scale[:,None]).reshape(-1)
    h=np.linalg.solve(gram,train.T@observed)
    if np.linalg.norm(observed-train@h)>.80*(np.linalg.norm(observed)+1e-12):
        return None
    if _PURR_EQ_BASIS is None:
        basis=cfg.basis()[2]
        _PURR_EQ_BASIS=basis
    basis=_PURR_EQ_BASIS
    filt=np.stack([np.convolve(col,h) for col in basis.T],axis=1)
    u,sv,v=np.linalg.svd(filt,full_matrices=False)
    if sv[0]<1.e-9:
        return None
    project=(v.conj().T*(sv/(sv*sv+(.10*sv[0])**2)))@u.conj().T
    coeffs=(y[start:].reshape(-1,slot)[:,:len(filt)]@project.T)[:,:cfg.ntones]
    # A shared phase reference avoids compounding noise from two decisions.
    phase=np.rint(np.angle(coeffs*np.conj(coeffs[ndap.PREAMBLE-1]))/(np.pi/2)).astype(int)
    steps=np.diff(phase,axis=0)[ndap.PREAMBLE-1:]%4
    vals=np.asarray(ndap._gray_tables(2)[1])[steps]
    return ndap._values_to_stream(vals,cfg)


class _PurrRobustTiming:
    """A segmented Mode C payload under the two-pip P envelope."""
    def __init__(self,start,report):
        self.start=start
        self.pos=len(ndap8_p._SYNC)
        self.need=self.pos+_ROBUST_MINI
        self.chunks=[]
        self.head=self.first=None
        self.report=report

    def _slice(self,x,base,lo,hi):
        ix=self.start-base
        # 25 Hz envelope repeats exactly every 1920 samples at 48 kHz.
        cycle=lo%(ndap.SR//25)
        env=ndap8_p._envelope(hi-lo+cycle)[cycle:]
        return x[ix+lo:ix+hi]/env

    def advance(self,x,base,end,initial=None):
        while end>=self.start+self.need:
            if self.head is None:
                m=initial
                initial=None
                if m is None:
                    m=ndap._mini_decode(self._slice(x,base,self.pos,self.need),0,ndap8_p._MINI)
                i=len(self.chunks)
                if (m is None or m["mode"]!="C" or m["mask"]!=_ROBUST_MASK or
                    m["index"]!=i or not 1<=m["total"]<=MAX_SEGMENTS or
                    m["final"]!=(i==m["total"]-1) or
                    not 5<=m["seglen"]<=_ROBUST_MODE.seg_cap+5):
                    return False
                if self.first is None:
                    self.first=m
                elif any(m[k]!=self.first[k] for k in ("session","total","token")):
                    return False
                self.head=m
                self.sec=self.pos+_ROBUST_MINI
                nbits=len(ndap.CODE_GENS)*(8*m["seglen"]+6)
                self.need=self.sec+(ndap.PREAMBLE+-(-nbits//_ROBUST_CFG.bits_per_sym))*_ROBUST_SLOT
                continue
            self.report["payload_attempt"]=True
            try:
                y=self._slice(x,base,self.sec,self.need)
                chunk=ndap._decode_section(
                    _ROBUST_MODE,y,0,self.head["seglen"],_ROBUST_MASK,
                    chan=(_ROBUST_CFG,range(_ROBUST_CFG.ntones),_ROBUST_CFG))
            except (ValueError,RuntimeError,IndexError,struct.error,zlib.error):
                self.report["stage"]=max(self.report["stage"],2)
                return False
            if not 0<len(chunk)<=_ROBUST_MODE.seg_cap:
                self.report["stage"]=4
                return False
            self.chunks.append(chunk)
            if self.head["final"]:
                work=b"".join(self.chunks)
                if not 5<=len(work)<=MAX_TEXT_BYTES+55 or zlib.crc32(work[:-4])!=int.from_bytes(work[-4:],"big"):
                    self.report["stage"]=4
                    return False
                return work[:-4]
            self.pos=self.need
            self.need=self.pos+_ROBUST_MINI
            self.head=None
        return None


class _PurrTiming:
    def __init__(self,start,budget,report):
        self.start=start
        self.mini_end=len(ndap8_p._SYNC)+ndap._mini_len(ndap8_p._MINI)
        self.need=self.mini_end
        self.header=None
        self.blocks=None
        self.rescue=False
        self.payload_end=None
        self.budget=budget
        self.report=report
        self.robust=None
        self.single=False
        self.single_rescue=False
        self.single_steady=False

    def _sample_end(self,framed_bytes):
        cfg=ndap8_p._PAYLOAD_CFG
        mode=ndap8_p._MODE
        return self.mini_end+(ndap.PREAMBLE+(-(-8*framed_bytes//cfg.bits_per_sym)))*(mode.active+mode.guard)

    def _framed_size(self,blocks):
        return 255*blocks+ndap.HDR_LEN*(-(-(255*blocks)//ndap.CHUNK))

    def _corrected(self,x,base):
        return x[self.start-base:self.start-base+self.need]/ndap8_p._envelope(self.need)

    def _bytes(self,y,length):
        cfg=ndap8_p._PAYLOAD_CFG
        mode=ndap8_p._MODE
        slots=(length-self.mini_end)//(mode.active+mode.guard)
        coeffs=_purr_slots(y,cfg,mode.guard,self.mini_end,slots)
        return ndap._values_to_stream(ndap._values_from_coeffs(coeffs,cfg,ndap.PREAMBLE),cfg)

    def _decode_wire(self,wire):
        mode=ndap8_p._MODE
        size=self.header["seglen"]
        try:
            stored,flags=ndap._unframe_rs(wire,mode.rs_data,mode.rs_nsym)
        except ValueError as exc:
            # Status only: never surface frame bytes, raw errors or decoded
            # content in the numerical diagnostic.
            reason=str(exc)
            stage=(0 if reason=="payload header unrecoverable" else
                   1 if reason=="payload stream truncated" else
                   3 if reason=="CRC-32 mismatch after RS decode" else 2)
            self.report["stage"]=max(self.report["stage"],stage)
            return None
        except (RuntimeError,IndexError,struct.error):
            return None
        try:
            if len(stored)<=size:
                return ndap8_p._body(stored,flags,size)
        except (ValueError,zlib.error,struct.error):
            pass
        self.report["stage"]=4
        return None

    def _clock_rescue(self,x,base):
        source=x[self.start-base:self.start-base+self.need]
        target=np.arange(self.payload_end)
        axis=np.arange(len(source))
        env=ndap8_p._envelope(self.payload_end)
        # Bounded recovery only after a valid mini and failed nominal
        # payload. Keep the protocol and the integrity checks unchanged.
        # First try a few sample alignments with a channel estimate from
        # the known prefix. Try the observed inner header and, when needed,
        # the exact uncompressed header implied by the valid mini header.
        n=self.header["seglen"]
        headers=[]
        for delta in (0,-16,16,-32,32):
            raw=np.interp(target+delta,axis,source,left=0.,right=0.)
            y=raw/env
            wire=self._bytes(y,self.payload_end)
            found=self._decode_wire(wire)
            if found is not None:
                return found
            head=ndap._read_header_rs(wire,0)
            if head is not None and 0<head[0]<=n and head[1]==self.blocks:
                if head not in headers:
                    headers.append(head)
            fallback=(n,self.blocks,0)
            trials=list(headers[:1])
            if fallback not in trials and -(-(n+4)//ndap8_p._MODE.rs_data)==self.blocks:
                trials.append(fallback)
            for stored,blocks,flags in trials[:2]:
                self.report["eq_tried"]+=1
                wire=_purr_equalized(y,raw,self.mini_end,stored,blocks,flags)
                if wire is not None:
                    self.report["eq_fit"]+=1
                    found=self._decode_wire(wire)
                    if found is not None:
                        return found
        for ppm in (1600,-1600,3000,-3000,900,-900,2200,-2200):
            y=np.interp(target/(1+ppm*1.e-6),axis,source)/env
            found=self._decode_wire(self._bytes(y,self.payload_end))
            if found is not None:
                return found
        return False

    def advance(self,x,base,end):
        if self.robust is not None:
            return self.robust.advance(x,base,end)
        mode=ndap8_p._MODE
        while end>=self.start+self.need:
            try:
                if self.single:
                    self.report["payload_attempt"]=True
                    if self.single_rescue:
                        source=x[self.start-base:self.start-base+self.need]
                        t=np.arange(self.payload_end)
                        axis=np.arange(len(source))
                        guesses=single_frame_p.timing_candidates(source,self.payload_end,self.single_steady)
                        guesses.extend((p,0) for p in (0,800,-800,1500,-1500,2300,-2300,3000,-3000))
                        for ppm,offset in dict.fromkeys(guesses):
                            try:
                                y=np.interp(t/(1+ppm*1.e-6)+offset,axis,source,left=0.,right=0.)
                                return single_frame_p.decode_payload(y,self.header["seglen"],soft=True,steady=self.single_steady)
                            except (ValueError,RuntimeError,IndexError,struct.error,zlib.error):
                                continue
                        return False
                    try:
                        y=x[self.start-base:self.start-base+self.need]
                        return single_frame_p.decode_payload(y,self.header["seglen"],steady=self.single_steady)
                    except (ValueError,RuntimeError,IndexError,struct.error,zlib.error):
                        self.report["stage"]=2
                        if self.budget[0]<=0:
                            return False
                        self.budget[0]-=1
                        self.single_rescue=True
                        self.payload_end=self.need
                        self.need+=int(self.need*.0032)+2
                        continue
                if self.rescue:
                    return self._clock_rescue(x,base)
                y=self._corrected(x,base)
                if self.header is None:
                    m=ndap._mini_decode(y,len(ndap8_p._SYNC),ndap8_p._MINI)
                    if single_frame_p.is_header(m):
                        if not single_frame_p.valid_header(m):
                            return False
                        self.single=True
                        self.single_steady=m["next_speaker"]==single_frame_p.STEADY_MARKER
                        self.header=m
                        self.report["single"]=True
                        self.need=single_frame_p.frame_end(m["seglen"],self.single_steady)
                        continue
                    if m is not None and m["mode"]=="C" and m["mask"]==_ROBUST_MASK:
                        self.header=m
                        self.report["robust"]=True
                        self.robust=_PurrRobustTiming(self.start,self.report)
                        return self.robust.advance(x,base,end,m)
                    if (m is None or (m["mode"],m["index"],m["total"],m["final"])!=("B",0,1,True)
                            or m["mask"]!=ndap8_p._MASK or not 5<=m["seglen"]<=MAX_TEXT_BYTES+55):
                        return False
                    self.header=m
                    self.need=self._sample_end(ndap.HDR_LEN)
                    continue
                wire=self._bytes(y,self.need)
                size=self.header["seglen"]
                cap=-(-(size+4)//mode.rs_data)
                if self.blocks is None:
                    first=ndap._read_header_rs(wire,0)
                    # If the first payload header was lost, allow repeated
                    # headers to recover it after the bounded section.
                    self.blocks=cap
                    if first is not None:
                        stored,count,_=first
                        if 0<stored<=size and count==-(-(stored+4)//mode.rs_data):
                            self.blocks=count
                    self.need=self._sample_end(self._framed_size(self.blocks))
                    continue
                self.report["payload_attempt"]=True
                found=self._decode_wire(wire)
                if found is not None:
                    return found
                if self.budget[0]<=0:
                    self.rescue=True
                    return False
                self.budget[0]-=1
                self.rescue=True
                self.payload_end=self.need
                self.need+=int(self.need*.0032)+2
                continue
            except (ValueError,RuntimeError,IndexError,struct.error,zlib.error,np.linalg.LinAlgError):
                return False
        return None


class StreamDecoder:
    """One instance per listen session. Call serially with small PCM16 blocks."""
    def __init__(self,purr=False):
        self.purr = purr
        self.ref = ndap8_p._REFERENCE if purr else ndap.sounding_burst()
        self.chirp_floor = .25 if purr else .20
        self.ref_norm = np.linalg.norm(self.ref)
        self.fft_n = 1 << (STEP + 2 * self.ref.size - 1).bit_length()
        self.ref_fft = np.conj(np.fft.rfft(self.ref, self.fft_n))
        self.raw = np.empty(0, dtype=np.float64)
        self.base = self.scan = 0
        self.pending = []
        self.compact_pending = {}
        self.labels = None
        self.peak = self.score = 0.
        self.sync_seen = self.header_seen = self.payload_failed = self.valid_seen = False
        self.last_report=None

    def set_labels(self, raw):
        self.labels = {key: display_text(label, multiline=False).strip()
                       for key, label in json.loads(raw).items() if isinstance(label, str)}

    def diagnostics(self):
        peak,score=self.peak,self.score
        self.peak=self.score=0.
        stage=("decoded" if self.valid_seen else "payload check failed" if self.payload_failed else "header found; waiting for payload" if self.header_seen
               else "sync candidate found" if self.sync_seen else "looking for sync")
        if not self.purr:
            return f"Standard NDAP-8 | mic peak {peak*100:.2f}%"
        if self.last_report:
            r=self.last_report
            phase=("payload header", "frame length", "error correction",
                   "outer checksum", "message checksum or format")[r["stage"]]
            stage=("decoded" if self.valid_seen else
                   f"payload check failed at {phase}")
            if r.get("single"):
                stage="Single-frame P: "+stage
            if r.get("compact"):
                stage="Compact P: "+stage
            if r.get("robust"):
                stage="Resilient P: "+stage
            stage+=f" | burst sync {r['sync']:.2f} | channel fits {r['eq_fit']}/{r['eq_tried']}"
        return f"NDAP-8-P | mic peak {peak*100:.2f}% | sync score {score:.2f} | {stage}"

    def feed(self, pcm):
        block = np.asarray(pcm, dtype=np.float64) / 32768.0
        if block.ndim != 1 or not 0 < block.size <= STEP:
            return []
        self.peak=max(self.peak,float(np.max(np.abs(block))))
        self.raw = np.concatenate((self.raw, block))
        end = self.base + self.raw.size
        shown = []
        while self.scan + self.ref.size + STEP - 1 <= end:
            # One new window per block, overlapping only the sounding length.
            lo = self.scan - self.base
            x = self.raw[lo:lo + self.ref.size + STEP - 1]
            self.scan += STEP
            if np.max(np.abs(x)) < .001:
                continue
            cc = np.fft.irfft(np.fft.rfft(x, self.fft_n) * self.ref_fft, self.fft_n)[:STEP]
            energy = np.r_[0., np.cumsum(x*x)]
            energy = np.maximum(energy[self.ref.size:self.ref.size+STEP] - energy[:STEP], 1e-12)
            score = np.abs(cc) / (np.sqrt(energy) * self.ref_norm)
            i = int(score.argmax())
            self.score=max(self.score,float(score[i]))
            start = lo + self.base + i
            if score[i] >= self.chirp_floor and all(abs(p[0] - start) >= ndap.SND1_SYM for p in self.pending):
                # Always cap queued candidates (including arbitrary ambient input).
                if len(self.pending) < 4 and len(self.compact_pending) < 4 and all(abs(s-start)>=ndap.SND1_SYM for s in self.compact_pending):
                    self.sync_seen = True
                    if self.purr:
                        budget=[2]
                        trial=(0,-8,8,-16,16,-32,32,-64,64,-112,112,-144,144)
                        report={"stage":0,"eq_tried":0,"eq_fit":0,"sync":float(score[i])}
                        timings=[_PurrTiming(start+d,budget,report) for d in trial if start+d>=self.base]
                        self.compact_pending[start]=_CompactTiming(start)
                    else:
                        timings=[_Timing(start+d) for d in SHIFTS if start+d>=self.base]
                    self.pending.append((start, timings))
        kept = []
        finished = []
        for start, timings in self.pending:
            limit=_ROBUST_MAX_BURST+4096 if self.purr and timings and timings[0].robust is not None else MAX_BURST
            if end - start > limit or start < self.base:
                continue
            # Try one alignment at a time. A clean burst does not pay
            # for the recovery sweep or decode partially received sections.
            report=timings[0].report if self.purr and timings else None
            while timings:
                result = timings[0].advance(self.raw, self.base, end)
                if getattr(timings[0],"header",None) is not None:
                    self.header_seen = True
                if isinstance(result, bytes):
                    label = describe(result, self.labels)
                    if label:
                        self.valid_seen = True
                        if report is not None:
                            self.last_report=report.copy()
                        shown.append(label)
                    finished.append(start)
                    break
                if result is None:
                    kept.append((start, timings))
                    break
                if getattr(timings[0],"rescue",False):
                    self.payload_failed=True
                timings.pop(0)
            if not timings and report is not None and report.get("payload_attempt"):
                self.last_report=report.copy()
                self.valid_seen=False
        for start, compact in list(self.compact_pending.items()):
            if start < self.base or any(abs(start-f) < ndap.SND_LEN for f in finished):
                del self.compact_pending[start]
                continue
            # A recognized regular/resilient mini header rules out compact.
            if any(s == start and tt and tt[0].header is not None for s, tt in kept):
                del self.compact_pending[start]
                continue
            result = compact.advance(self.raw, self.base, end)
            if result is None:
                continue
            del self.compact_pending[start]
            if result is not False:
                code, _, alias, body = result
                alias = display_text(alias, multiline=False).strip()
                body = display_text(body)
                shown.append(f"Received: {sender_display(code, alias, self.labels or {})} [unverified]\n> "
                             + body.replace("\n", "\n> "))
                self.valid_seen = True
                self.last_report = {"stage":0, "eq_fit":0, "eq_tried":0, "sync":self.score, "compact":True}
                finished.append(start)
        self.pending = [(s,t) for s,t in kept if all(abs(s-f) >= ndap.SND_LEN for f in finished)]
        earliest = min([self.scan - 256] + [s - 256 for s,_ in self.pending] + [s - 256 for s in self.compact_pending])
        remove = max(0, earliest - self.base)
        if remove:
            self.raw[:remove].fill(0)
            self.raw = self.raw[remove:].copy()
            self.base += remove
        return shown

    def clear(self):
        self.raw.fill(0)
        self.raw = np.empty(0, dtype=np.float64)
        self.pending.clear()
        self.compact_pending.clear()
        self.last_report=None
        self.sync_seen = self.header_seen = self.payload_failed = self.valid_seen = False
