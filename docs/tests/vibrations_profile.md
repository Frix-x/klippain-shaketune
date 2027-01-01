---
title: Motors
---
## What it does
The toolhead moves at a steady speed, many times, each time a little faster, in the directions where one motor works alone. At some speeds the motors make the machine vibrate: this leaves fine lines at a regular distance on the walls of a print.

## How to read the graph
- **The curve** is the vibration at each speed. Its peaks are the speeds to avoid for the outer walls.
- **The shaded zones** are the quiet speeds: the curve stays low over a wide range of speeds.
- **The marks on the peaks** are the noisy speeds.
- **The two thin curves** are the two motors. They must look alike.
- **The drawer** shows the vibration for every direction and every speed, computed from the two motors. A bright band at one speed is a speed that is noisy in every direction.

## The values
- **Motors alike**: how much the two motors vibrate in the same way, in percent.
- **Quiet speeds**: the ranges of speed to choose from for the outer walls.
- **Resonance of the motors**: the frequency that the motors excite the most.

## What to do
Set the speed of the outer walls in the slicer inside a quiet range. When the two motors are not alike, compare the settings of their two drivers, then the belts, with the Belts test.
