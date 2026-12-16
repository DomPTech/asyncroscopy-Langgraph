## When to use
To measure the composition at a stage position that is already known.

## Settings
- `exposure_s` is the live time. Five seconds show the main elements of a 20 nm particle; minor ones need a minute.
- `fov_m` sets how finely the beam can be parked.

## Pitfalls
- The stage can miss by more than the size of a particle. Use spectrum_on_feature when the target is a particle.
- Copper usually comes from the grid.
- The beam returns to its earlier state when the workflow ends, so blank it yourself to protect the specimen.

## Verification
- `total` should be at least a few thousand counts.
- Compare with a spectrum on bare film. Lines that appear in both are not from the particle.
