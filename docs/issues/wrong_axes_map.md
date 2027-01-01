---
title: The axes of the sensor are mixed up
summary: The head moves along the tested axis, but the {subject} axis of the sensor feels it ({main_part:.0%} of the main peak).
---
## What it means
The accelerometer is not mounted in the directions that the printer expects, and `axes_map` does not say so. The input shapers stay right, because they are computed from the three axes together. The names of the directions are wrong: the graphs of each axis, and everything that needs to know which way is up.

The sign of an axis cannot be seen in this test: only the Sensor test finds it.

## Likely causes
- `axes_map` is missing in the section of the accelerometer, and the sensor is not mounted along the axes of the printer.
- The accelerometer was moved or turned since the last Sensor test.

## Check first
Run the Sensor test. It gives the value of `axes_map` to write in the configuration of the printer.

## Confirm
After the change and a restart, the test of each axis must be felt mostly on the sensor axis of the same name.
