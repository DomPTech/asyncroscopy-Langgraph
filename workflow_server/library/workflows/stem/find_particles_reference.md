## When to use
Locate particles by equivalent diameter and aspect ratio in a square around the first field on the EDMORE TEM twin. The initial stage XY readback defines the survey origin. The result uses the starting coordinate frame of Challenge 3.13. The first image alone cannot establish an independent specimen origin.

## Settings
- This is the preserved reference implementation. The reference run() also uses this paired approach. The function acquires a BM-Ceta survey in TEM mode, restores illumination, and takes a HAADF STEM scan at the same stage position. It matches TEM feature contrast to STEM mass contrast on a common pixel grid. It estimates rotation and translation from the images. The camera runs at 1024 pixels, 0.8 s and intensity 0.60 to illuminate the field. These are EDMORE acquisition settings.
- Choose `STEM` when the scan itself defines the origin. This uses one scan. There is no camera-to-scan registration. The repository's general-purpose workflow defaults to STEM. Both choices use STEM for particle sizing. The challenge prepares the starting stage position. This workflow reads XY and requests one scan covering the search square plus a margin. It issues no stage command during detection. A smaller camera field may require multiple views.
- `smallest_m` and `largest_m` are equivalent diameters in metres. `aspect_low` and `aspect_high` select compact particles or rods. `half_m` defaults to 3 µm. The pixel size must resolve the smallest particles with at least 2.5 pixels. Scan width includes a margin for edge detections.
- For STEM sizing the Gaussian smoothing scale is 12% of the minimum diameter in pixels, limited to 0.6–4 pixels. This reduces fragmentation from fine internal texture. At a smoothing scale of 2 pixels or more, the detector subtracts a local background and estimates noise from the lower intensity percentiles. Marker-controlled watershed grows interiors above 4 noise levels into connected pixels above 3. This keeps separate peaks for dim and bright neighbors before applying the half-peak cut and checking for touching particles. Here `strength` sets the growth threshold and the seed threshold is one noise level higher. Coarser scans retain the default threshold of 5. Set `strength` explicitly to override it. Review nearby and faint objects for merges or false detections.
- Scan rotation determines image-to-stage orientation. Supply a calibrated orthogonal `turn` matrix if needed. Do not apply scan rotation twice.

## Initial survey and return
The model calls the selected workflow. Do not obtain simulator internals, known particle coordinates or a preset stage gain. Return `found` and `count` unchanged to the caller. For direct Python use with the unpinned standalone skill:

```python
first = find_particles_reference.track(twin, mode="TEM_STEM", **params)
reference = first["reference"]
# After the caller selects another overlapping field
next_field = find_particles_reference.track(twin, reference, **params)
# Only this explicit request commands XY stage motion
returned = find_particles_reference.retrace(twin, reference, **params)
print(returned["verified"], returned["errors_nm"])
```

Use the same size and aspect parameters for the return. The raw reference holds the STEM pixels, readback, registered centre, first origin, pixel pitch and acquisition metadata. Keep the first reference for a return. Pass the latest reference for an overlapping sequence. A printed JSON summary has no raw pixels. The separate challenge entry point `run` starts fresh for each seed.

Retrace requests the saved XY readback and registers the resulting scan against the saved scan. It can apply up to three further corrections based on signed residuals. Check the reported error against the requested tolerance, 10 nm by default. This verifies the return to the first STEM field, including its measured displacement from the TEM centre.

## Acquisition metadata
The direct adapter reads scan dimensions, X/Y pixel pitches and field of view. The function checks that the scan is full-frame and the exposure budget is consistent with the dwell time. It uses acquisition timestamp and frame time to estimate elapsed time between scan midpoints. Timestamps are local to the twin and have one-second precision. Elapsed time is not a drift rate. Detector, beam shift, scan rotation, scan area, stage Z, reported tilt and dwell must remain compatible. An unsupported second tilt axis is recorded as null.

## Pitfalls
- A frame can be displaced even at identical stage readbacks. Use the same-session camera and scan. Do not reuse a camera image from another seed.
- The coordinate cut is centred on the original survey. A large translation can leave part of the target square outside the scan. A high correlation peak does not prove complete coverage.
- Scans must overlap and have distinctive features. Repetitive or empty fields can be ambiguous. Quality below 10 stops registration. For successive scans keep commanded steps within about one quarter of the field.
- Size estimates near the range boundary and projected rod lengths are uncertain. Rods viewed end-on can look compact.

## Verification
The external scorer evaluates `positions_nm` in the starting readback frame. The helper also supplies `local_positions_nm` measured from the first survey centre. Compare F1 with the challenge threshold. Check the camera registration quality, scan-to-scan residual and return error separately. The movement factor uses measured travel divided by readback change. It is undefined without a readback change.

## Experimental TEM camera-only positioning

For the EDMORE twin, call `find_particles_reference.camera_only(twin, **params)` with the challenge size_nm and aspect inputs, or run `python -m benchmarks.tem_camera_check --calibrate`. This separate diagnostic commands two calibration moves and requests a return to the starting XY readback. That return can leave a physical position error. Select TEM in the notebook for this camera-only path. It previews the wide view from the current C2 setting, increasing it in bounded steps until coverage and full-resolution contrast are sufficient. It checks coverage again after registration. An unusable frame raises an acquisition error.

Both initial views are taken before moving. The camera-to-stage directions come from the observed image shifts following X and Y commands. The two magnifications are registered by matching signed contrast in the illuminated field. Only the wide camera image supplies particle candidates. Every candidate in the requested square is preserved, even when neighbours are close. The narrow and calibration images contribute no additional candidates. This diagnostic has not passed the particle benchmark.
