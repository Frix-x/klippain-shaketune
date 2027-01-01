---
title: Resonance at the end of the tested range
summary: The strongest vibration was measured at {freq:.1} Hz, at the end of the tested range ({max_freq:.0} Hz).
---
## What it means
The test stopped before the end of the peak. The real resonance may be higher than the last tested frequency, so the measured frequency and damping ratio are not reliable, and neither are the recommended input shapers.

## Likely causes
- A light and stiff printer, whose resonance is higher than the default range of the test.
- A test that stops at a low frequency.

## Check first
Run the test again up to a higher frequency.

## Confirm
The new graph must show the complete peak, with the curve going down on both sides.
