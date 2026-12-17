## When to use
To find the particles of a given size and aspect ratio within 3 um of the present stage position, with their stage coordinates. On the EDMORE twin it needs a TEM camera image and a STEM scan in one run.

Gemma 4 31B wired this workflow in the factory (`benchmarks/factory.py --from-scratch --only-roles-and-steps`) from the step-by-step brief in `benchmarks/requests_tasks.json`, with every other workflow hidden from it. Its first candidate passed development seeds 1-5 and holdout seeds 101-105 on the EDMORE twin; nobody edited the graph. The log is in `benchmarks/logs/factory/20261217-165912`.

## How it works
A camera image and a scan of the same place are not centred alike. The workflow takes a camera image, then one 2048-pixel scan that covers the 6 by 6 um square and a margin of 1.5 times the largest diameter on each side. `register_images` finds where the centre of the scan lies in the camera image. `size_particles` finds and sizes the particles in the scan. `to_stage` gives them stage coordinates from the stage readback, that offset and their place in the scan. `keep` selects the aspect ratio and the square.

## Settings
- `smallest_m`, `largest_m`: the range of diameters, as the diameter of a sphere of the same volume.
- `aspect_low`, `aspect_high`: the range of length over width. For rods the lower limit is relaxed to 0.55 of `aspect_low`, because a rod that leans looks shorter than it is.

## Pitfalls
- It stops with an error when the camera image and the scan do not match well. Check the light and the overlap.
- Rods of 40 to 120 nm are few and hard to tell from touching particles. F1 is lowest there, 0.68 and 0.76 on two holdout seeds, and the limit is 0.6.
- The C2 intensity of 0.6 lights the camera image on the twin. Another microscope needs its own value.
- It assumes that the image axes are the stage axes.

## Verification
`count` says how many particles it found, not how many of them are right. Compare `found` with an image or with the twin's truth.
