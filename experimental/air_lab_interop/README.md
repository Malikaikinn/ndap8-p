# Experimental Air Lab interoperability

This optional Python adapter adds the Android Air Lab 0.4.9 long-message
formats: segmented Resilient P and single-frame Faster long messages.
It does not replace the original NDAP-8-P codec or change stock NDAP-8
modes. Original P receivers do not decode the new frames.

Faster long messages uses one interleaved rate-1/3 frame. Air Lab 0.4.9
sends 20 ms active symbols with a 5 ms guard; the adapter also accepts
the earlier experimental 10 ms frames. Checksums verify data integrity,
not sender identity. Sender IDs and aliases are unverified labels.

A Redmi K70 Ultra and Blackview BV9300 Pro exchange was reported
successful with about 500 bytes in each direction using slow and fast
modes in Air Lab 0.4.9. This was not a reliability benchmark or a duplex
test. This adapter contains no Android app, speaker settings, or field
recordings.

Requires Python 3 and NumPy. From the repository root on this branch:

    python -m unittest test_ndap8_p
    python experimental/air_lab_interop/tests/phone_payload_smoke.py

The smoke test shows encoding a message and decoding successive blocks
of mono 48 kHz signed 16-bit PCM.
