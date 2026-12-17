## When to use
To get a first composition from an area when nobody has chosen where to look.

## Settings
- `width_m` and `height_m` give the mapped area around the present position.
- `region_m` is the width of the squares that are compared; use a few times the particle size.
- The other settings go to map_region and spectrum_on_feature.

## Pitfalls
- Brightest means thick or heavy. It can be a clump, dirt or a grid bar.
- The stage stays at the region, as the next step is usually there.
- The stage misses by some percent of the move from the tile centre, so keep `fov_m` at 1 micrometre or more.

## Verification
- `region` gives the brightest square and `feature` what was measured there.
- Scan the place again and check that the feature is the one you meant.
