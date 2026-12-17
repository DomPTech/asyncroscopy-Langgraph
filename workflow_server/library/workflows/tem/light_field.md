## When to use
Before any measurement that compares images: focus, height, tilt or shift. The beam may be small, dim or beside the field after other work.

## Settings
- `intensity`: first C2 value to try. Choose one on the spread side of the crossover. The default 0.65 suits a crossover near 0.5.
- `step`: how far C2 is raised when part of the image is dark.
- The output `exposure_s` is a good exposure for this beam. It is longer when the beam is dim. Pass it on.

## Pitfalls
- A grid bar in the image also looks dark. The workflow then stops with an error; move the stage.
- The intensity stays changed. A workflow that calls this one should restore `optics.intensity`.

## Verification
`evenness` is the darkest part divided by the brightest part. It is above 0.5 when the workflow ends and is normally above 0.9.
