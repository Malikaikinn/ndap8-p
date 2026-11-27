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
