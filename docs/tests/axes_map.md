---
title: Sensor
---
## What it does
The toolhead makes one short move along X, one along Y and one along Z. The accelerometer feels each of them on one of its own axes: this tells how it is mounted, and gives the value of `axes_map` for the configuration of the printer.

## How to read the graph
- **Each curve** is the speed that one axis of the accelerometer felt during the three moves. The grey bands are the moves.
- **In each band, one curve leaves zero**: it is the axis of the sensor that felt this move. Upwards is the same direction, downwards is the opposite one.
- **Acceleration** shows what the accelerometer measured, before it is added up into a speed.

## The values
- **axes_map found**: what the test found.
- **In the configuration**: what the printer uses today. When they differ, the names of the directions are wrong in the other tests. The input shapers stay right, because they are computed from the three axes together.
- **Noise**: what the accelerometer measures when nothing moves.

## What to do
Write the value in the section of the accelerometer, in the configuration of the printer: `axes_map: -z, y, x` for example. Then restart the firmware, and run this test again: it must find `x, y, z`.
