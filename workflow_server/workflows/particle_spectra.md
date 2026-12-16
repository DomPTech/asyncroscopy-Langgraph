## When to use
To tell the kinds of particles in a mixture apart.

## Settings
- `most` limits the number of spectra. The brightest and largest come first.
- `exposure_s` is for each particle.
- `fov_m`, `smallest_m` and `largest_m` choose the particles.

## Pitfalls
- Because bright particles come first, a low `most` misses small light ones.
- Drift during a long run moves the beam off small particles. Keep the total time short or measure fewer at a time.
- The film and the grid add carbon and copper to every spectrum.

## Verification
- Compare `table` between particles. A real difference is many times larger than the square root of the counts.
- Particles of one kind should have similar ratios of lines, whatever their size.
