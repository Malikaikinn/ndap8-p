"""Reproducible tests with generated, non-private payloads."""
import unittest
import numpy as np
import ndap
import ndap8_p as p
import ndap8_p_legacy as p_wire


class ProfileTests(unittest.TestCase):
    def test_wave_roundtrip(self):
        rng=np.random.default_rng(114)
        for n in (1,255,954,1024):
            data=rng.integers(0,256,n,dtype=np.uint8).tobytes()
            audio=p.encode(data,session_id=0x5042)
            pcm=np.round(audio*32767).astype(np.int16).astype(float)/32767
            self.assertEqual(p.decode(np.r_[np.zeros(7391),pcm,np.zeros(512)]),data)
        data=(b"Acoustic modem test. "*100)[:954]
        audio=p.encode(data)
        self.assertEqual(p.decode(audio+rng.normal(0,.004,len(audio))),data)

    def test_invalid(self):
        data=b"Short integrity check."
        audio=p.encode(data)
        for src in (audio[:len(audio)//2],np.zeros(48000),ndap.encode_adaptive(data,"B")):
            with self.assertRaises(ValueError):
                p.decode(src)
        with self.assertRaises(ValueError):
            p.encode(b"x"*1025)

    def test_actual_rs_correction(self):
        data=(b"Correcting corrupted bytes in a single codeword. "*4)
        mode=p_wire.MODES["B"]
        chunk,=p_wire._split_work(data,mode)
        stored,flags=p_wire._stored_of(chunk)
        self.assertLess(len(stored)+4,mode.rs_data)
        for count in (5,33):
            wire=bytearray(p_wire._frame_rs(stored,flags,mode.rs_data,mode.rs_nsym))
            for i in range(count):
                wire[p_wire.HDR_LEN+i+3]^=0x21
            audio=np.r_[p._SYNC,p_wire._mini_encode("B",0x5042,0,1,len(chunk),p._MASK,
                          cfg=p._MINI,final=True),
                          p_wire._modulate_g(bytes(wire),p._PAYLOAD_CFG,mode.guard)]
            audio*=p._envelope(len(audio))
            if count==5:
                self.assertEqual(p.decode(audio),data)
            else:
                with self.assertRaises(ValueError):
                    p.decode(audio)


if __name__=="__main__":
    unittest.main()
