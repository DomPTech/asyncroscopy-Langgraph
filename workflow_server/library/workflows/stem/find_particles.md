## When to use
Use this paired EDMORE survey to locate particles by equivalent diameter and aspect ratio in a 6 µm square. The notebook generates segmentation steps. The survey and coordinate transformation come from the preserved reference.

## Settings
The initial TEM frame anchors a 2048-pixel HAADF image with a margin around the requested area. The workflow reads the stage without moving it. It registers the views and uses the measured scan axes and centre. Claude chose smoothing, background subtraction, a median-based threshold and watershed separation. The server preserves each projected area diameter in `area_diameter_m`. For aspect ratios above 1.5, it estimates the diameter of a sphere with the same volume as a cylindrical rod. It infers width from projected area and aspect ratio, then uses the larger of the measured aspect and the requested lower bound for length. Other regions retain their projected area diameter. The filter uses `diameter_m`.

## Pitfalls
Touching particles may merge. The cylinder model estimates volume from a projection. Irregular or touching particles may violate its assumptions. Compare candidate recovery before and after filtering. Do not infer registration accuracy from repeatability alone.

## Verification
The exported skill was evaluated on EDMORE development seeds 1, 2 and 3 using the segmentation graph saved by notebook 04. The challenge requires F1 of at least 0.6 per seed. All three passed. In four additional development trials, seeds 5 and 8 passed and seeds 4 and 20 failed with excess detections for the 40–120 nm range. These are development results only. The separate reference detector remains in find_particles_reference.
