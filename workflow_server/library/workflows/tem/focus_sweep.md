## When to use
To find focus from images alone, when the height is already right. tem_autofocus is better when the beam tilt works; this workflow needs only the focus and the camera.

## Settings
- `span_m` is the width of one sweep around the present focus. When the dip is off centre the sweep moves there and runs again, up to six times.
- `count` and `exposure_s` set the noise. More images help as much as longer ones.
- `target_m` leaves a chosen defocus, for example -5e-8 for a little underfocus.

## Pitfalls
- It looks for the least fine contrast. That holds for thin specimens with phase contrast, not for thick ones.
- The beam must light the whole camera field; run light_field first.
- Use 100000 times or more. At low magnification the dip is too shallow.
- It is good to a few hundred nanometres, not to the last nanometres.
- The workflow leaves the microscope at the new focus on purpose. If it fails, the focus stays at the last setting of the sweep.

## Verification
- `depth` should be well above 5 and `sweeps` 3 or less.
- Run it again from the new focus. `focus_m` should agree within about 400 nm.
