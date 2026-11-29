# Air Lab interoperability

One fixed profile: the 20 ms single-frame NDAP-8-P format used by
**Faster long messages** in Air Lab 0.4.9. It keeps the two chirps and
the 5 ms guard. It does not offer other encodings. The original NDAP-8
and standalone NDAP-8-P tools elsewhere in the repository are unchanged.

On Air Lab 0.4.9, enable NDAP-8-P and Faster long messages and send a
13-512 UTF-8 byte message to use this format. The receiver here takes
one mono 48 kHz capture per call. In Python, use `air_lab.encode` and
`air_lab.decode` (see the smoke test). The sender ID and alias are
unverified labels. No Android app or audio routing changes are included.

The faster setting worked in a user-reported phone-to-phone test with
about 500 bytes on a Redmi K70 Ultra and Blackview BV9300 Pro. The test
below is offline; it does not establish over-the-air Python-to-phone
compatibility or simultaneous duplex.

Requires Python 3 and NumPy. From the repository root:

    python experimental/air_lab_interop/tests/phone_payload_smoke.py

## Standard NDAP 8.2 vs. Air Lab

The repository also contains standard NDAP 8.2. This adapter deliberately
keeps the Air Lab 0.4.9 format: the same mini-header, tones, coding and
timing. It uses the P profile's frozen wire helper, not the standard
8.2 codec. No phone app update is needed for this repository sync.
