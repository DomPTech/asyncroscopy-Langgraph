## When to use
To learn what the most striking particle in the present field is made of.

## Settings
- `fov_m` should be several times the size of the particle.
- `smallest_m` and `largest_m` limit what counts as a feature.
- The feature with the largest total brightness above the film wins.

## Pitfalls
- Heavy elements look brighter, so a small gold particle can win over a larger light one.
- Neighbours and the film under the particle also give x rays.
- Features cut by the edge of the field are left out only when their centre is within 2 percent of it.
- The workflow stops when nothing fits; move or use a larger `fov_m`.

## Verification
- `feature` gives the size and place of the chosen particle.
- Run spectrum_at_point on bare film nearby. The lines of the particle should be much weaker there.
