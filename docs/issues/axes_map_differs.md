---
title: Wrong axes_map in the configuration
summary: The Sensor test found another axes_map than the one of the configuration.
---
## What it means
The accelerometer is not mounted in the directions that the configuration of the printer says. The input shapers stay right, because they are computed from the three axes together. The names of the directions are wrong: the graphs of each axis of the sensor, and everything that needs to know which way is up.

## Likely causes
- `axes_map` is missing in the section of the accelerometer, and the sensor is not mounted along the axes of the printer.
- The accelerometer was moved or turned since `axes_map` was written.

## Check first
Write the line that this test found in the section of the accelerometer, in the configuration of the printer: `[adxl345]` for example. Then restart the firmware.

## Confirm
Run the Sensor test again: it must find the map of the configuration, and this message is gone.
