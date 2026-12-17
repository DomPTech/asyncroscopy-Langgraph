## When to use
To align the beam with the axis of the objective lens. Afterwards the picture stays in place when the focus changes. Set the eucentric height first.

## Settings
- `swing_m`: focus goes this far to each side of the present setting. A larger swing is more precise. It must fit in the objective range.
- `probe_rad`: size of the two test tilts that show how the picture answers.
- `repeats`: measurements after the first correction.

## Pitfalls
- The specimen needs particles or edges in the field. Dark and bright change places between underfocus and overfocus; the workflow compares the strength of the detail and not its sign.
- The picture must stay in the field: swing x 2 x tilt error must be below a third of the field.
- The beam tilt stays at the new value.

## Verification
`response` compares the measured answer with the expected one and must be near 1. `misfit_rad` is the scatter of the measurements. On the simulator the result was usually within 0.007 mrad of the true axis, but in about one run in twenty it seems to be about 0.05 mrad off. `misfit_rad` does not show this reliably.
