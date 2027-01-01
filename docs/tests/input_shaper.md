---
title: X axis and Y axis
---
## What it does
The toolhead shakes along one axis, slowly at first and then faster and faster, while the accelerometer records. Every machine has frequencies at which it answers much more than at the others: its resonances. They are what leaves ripples on a wall after a corner, called ringing. An input shaper removes them when it knows their frequency.

## How to read the graph
- **The large curve** is the strength of the vibration at each frequency, for the whole test. A dot marks each peak, with its frequency.
- **One peak is the goal.** A second peak is another part that moves by itself: the page flags it.
- **The two dotted lines** are the limits of the analysis. A peak under the lower one is not counted. A peak above the upper one counts for the choice of the input shaper.
- **The light curve** is what the advised input shaper leaves of the vibration.
- **Sensor axes** shows what each axis of the accelerometer felt. The axis that is tested must be the strongest.
- **The spectrogram**, in the drawer, shows every moment of the test. The bright diagonal line is the test itself. A vertical line is a vibration that does not follow the test, such as a fan.

## The values
- **Resonance**: the frequency of the main peak.
- **Damping ratio**: how fast the vibration dies. The input shaper needs it.
- **Advised input shaper**: the one that removes the most vibration for the least smoothing of the corners, with its frequency.
- **Highest acceleration**: above it, this input shaper rounds the corners too much.

## What to do
Write the advised input shaper in the `[input_shaper]` section of the configuration of the printer, for this axis: its type, its frequency and the damping ratio. Then restart the firmware.

## Reading a graph
Move over a graph to read its values. Drag to zoom on a part, or use the wheel; double click for the whole range. On a phone, slide one finger to read and pinch to zoom. With a keyboard: the arrows move the reading line, plus and minus zoom, 0 shows everything. "Values" shows the numbers as a table.
