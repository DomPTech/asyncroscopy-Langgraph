## When to use
To learn how far the specimen is from focus, with its sign, without changing the focus. Positive is overfocus. Light the whole field first with `light_field`.

To focus: read `optics.focus`, set it to that value minus `defocus_m`, then measure again to check.

## Settings
- `tilt_rad`: a larger tilt is more precise, but the picture moves further. The movement is 2 x tilt x (defocus + offset) and must stay below a third of the field.
- `offset_m`: the workflow measures at this distance below and above the present focus. Thin specimens have almost no contrast in focus, so choose an offset at least 2 um larger than the likely defocus.
- `direction_rad`: run once with 0 and once with pi/2 and take the mean when the objective may be astigmatic.
- `focus_limit_m`: end of the objective range. The two settings are kept inside it.
- `strict`: set it to false inside a retry loop and look at `trusted`.

## Pitfalls
- If one of the two settings happens to lie in focus, that pair has no contrast and the result is not trusted. Use another offset.
- The answer is not valid for an empty hole or a fully opaque area.

## Verification
`scale` is the measured response divided by the expected one. It needs no calibration and must be near 1. `across_m` must be small compared with `offset_m`. `quality` above 10 is safe. A weaker match is accepted only when `scale` is within 3 % and `across_m` is within 3 % of the offset.
