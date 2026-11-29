# Experimental NDAP-8-P

Separate opt-in simplex profile; existing NDAP-8 modes are unchanged.
The 120 ms two-chirp sync locates the frame but does not perform the
standard channel sounding. The coded mini-header uses 400–2300 Hz;
Mode B payload carriers use 400–3900 Hz. The 25 Hz gain envelope is
removed after synchronization. Both endpoints must opt in.

The profile reuses the upstream mini-header coding, Mode B framing and
Reed–Solomon correction, and validates the full-message CRC. The
prototype supports one segment, 1–1024 bytes, and a bounded 48 kHz
mono capture. It does not implement duplex or automatic adaptation.
Phone-to-phone validation is pending.

Run tests with python -m unittest test_ndap8_p.

## Compatibility with standard NDAP 8.2

The standard codec in ndap.py follows upstream NDAP 8.2. Its new wire
format is not backward-compatible with standard 8.0/8.1 captures.

P itself keeps its original waveform, mini-header and payload format.
Its private dependency ndap8_p_legacy.py is the unchanged ndap.py blob
from upstream commit 21e63a356e3b1905dcbf70989419c908e6dd637c, bundled
so upstream wire revisions cannot silently change P. It is not a second
entry point for the standard codec. Use ndap8_p.py for P bursts and
ndap.py for standard 8.2 bursts. The frozen helper is under the same
repository license.
