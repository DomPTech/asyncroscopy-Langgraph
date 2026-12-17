"""General image operations for model-authored measurement graphs. All coordinates use metres."""

import math

import numpy as np
from scipy import ndimage
from skimage import filters, measure, segmentation

from .particle_survey import align_survey
from .roles import number, text, whole
from .scope import DirectScope
from .steps import image, items, pixels, step


class ImagingScope(DirectScope):
    """A saved STEM field must not leave the instrument in STEM before a TEM exposure."""

    def _get(self, role):
        if role != "optics.fov" or self.tem_intensity is not None:
            return super()._get(role)
        try:
            return super()._get(role)
        finally:
            self.finish()

    def _do(self, role, a):
        if role in ("acquire.image", "optics.magnification", "optics.intensity"):
            self.finish()
        return super()._do(role, a)


@step(
    "filter_image",
    "Filter one image. Scale is sigma for gaussian, window width otherwise.",
    {
        "image": image(),
        "operation": text(choices=["gaussian", "median", "opening", "closing", "minimum", "maximum"]),
        "scale": number("px", min=0.1, max=4096),
    },
    {"image": image()},
)
def filter_image(image, operation, scale):
    a = pixels(image)
    if operation == "gaussian":
        return {"image": ndimage.gaussian_filter(a, min(scale, min(a.shape)))}
    width = max(1, round(scale))
    if operation == "median" and width > 15:
        raise ValueError("Use a median window up to 15 pixels")
    fn = {
        "median": ndimage.median_filter,
        "opening": ndimage.grey_opening,
        "closing": ndimage.grey_closing,
        "minimum": ndimage.minimum_filter,
        "maximum": ndimage.maximum_filter,
    }[operation]
    return {"image": fn(a, size=width)}


@step(
    "image_math",
    "Pixelwise arithmetic on two equal-sized images.",
    {"a": image(), "b": image(), "operation": text(choices=["add", "subtract", "multiply"])},
    {"image": image()},
)
def image_math(a, b, operation):
    if a.shape != b.shape:
        raise ValueError("Image dimensions differ")
    fn = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}[operation]
    return {"image": fn(pixels(a), pixels(b))}


@step(
    "image_stat",
    "Measure an intensity statistic. Percentiles range from 0 to 100.",
    {
        "image": image(),
        "stat": text(choices=["mean", "std", "percentile", "otsu", "mad"]),
        "percentile": number(default=50, min=0, max=100),
    },
    {"value": number("counts")},
)
def image_stat(image, stat, percentile):
    a = pixels(image)
    fn = {
        "mean": np.mean,
        "std": np.std,
        "otsu": filters.threshold_otsu,
        "mad": lambda x: np.median(abs(x - np.median(x))),
        "percentile": lambda x: np.percentile(x, percentile),
    }[stat]
    return {"value": float(fn(a))}


@step(
    "threshold",
    "Select pixels above or below an intensity level.",
    {"image": image(), "level": number("counts"), "side": text(default="above", choices=["above", "below"])},
    {"mask": image("binary mask")},
)
def threshold(image, level, side):
    return {"mask": image > level if side == "above" else image < level}


@step(
    "components",
    "Label connected foreground pixels. Zero denotes background.",
    {"mask": image(), "connectivity": whole(default=1, min=1, max=2)},
    {"labels": image(), "count": whole()},
)
def components(mask, connectivity):
    labels, count = ndimage.label(mask, ndimage.generate_binary_structure(2, connectivity))
    return {"labels": labels, "count": count}


@step(
    "watershed",
    "Expand labeled markers within a mask using the supplied intensity surface.",
    {
        "image": image(),
        "markers": image(),
        "mask": image(),
        "peaks": {"type": "boolean", "default": True, "doc": "Flood from maxima if true, minima otherwise"},
    },
    {"labels": image()},
)
def watershed(image, markers, mask, peaks):
    surface = pixels(image)
    return {
        "labels": segmentation.watershed(
            -surface if peaks else surface, markers.astype(np.int32), mask=mask > 0
        )
    }


@step(
    "region_properties",
    "Measure labeled regions. Centroids are relative to image center, x right and y up. "
    "diameter_m is equal-area diameter. aspect is major/minor axis ratio.",
    {"labels": image(), "pixel_m": number("m", min=1e-13), "min_area": whole("px", min=1, default=1)},
    {"found": items("x_m, y_m, diameter_m, aspect, area_px, major_m, minor_m"), "count": whole()},
)
def region_properties(labels, pixel_m, min_area):
    rows, cols = labels.shape
    if labels.min() < 0 or labels.max() > labels.size or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Supply integer component labels")
    found = []
    for r in measure.regionprops(labels):
        if r.area < min_area:
            continue
        y, x = r.centroid
        major, minor = (4 * math.sqrt(max(0, v) + 1 / 12) for v in r.inertia_tensor_eigvals)
        found.append(
            dict(
                x_m=(float(x) - (cols - 1) / 2) * pixel_m,
                y_m=((rows - 1) / 2 - float(y)) * pixel_m,
                diameter_m=float(r.equivalent_diameter_area) * pixel_m,
                area_px=int(r.area),
                major_m=major * pixel_m,
                minor_m=minor * pixel_m,
                aspect=major / minor,
            )
        )
    return {"found": found, "count": len(found)}


@step(
    "particle_diameters",
    "Use volume-equivalent diameter for rods and projected area diameter otherwise.",
    {
        "found": items("Measured regions"),
        "pixel_m": number("m", min=1e-13),
        "least_aspect": number(min=1, default=1),
    },
    {"found": items("Regions with the diameter used for filtering"), "count": whole()},
)
def particle_diameters(found, pixel_m, least_aspect=1):
    """Use the reference cylinder model. Preserve measured shape, centroids and original area diameter."""
    sized = []
    for row in found:
        aspect = row["aspect"]
        diameter = row["diameter_m"]
        if aspect > 1.5:
            # Projected area = width * length. A tilted rod may appear shorter than requested.
            width_px = math.sqrt(row["area_px"] / aspect)
            diameter = (1.5 * width_px**3 * max(aspect, least_aspect)) ** (1 / 3) * pixel_m
        sized.append({**row, "area_diameter_m": row["diameter_m"], "diameter_m": diameter})
    return {"found": sized, "count": len(sized)}


@step(
    "register_images",
    "Register a TEM reference and STEM scan. Add offset to stage XY for the scan center.",
    {"camera": image(), "scan": image(), "camera_pixel_m": number("m"), "scan_pixel_m": number("m")},
    {"dx_m": number("m"), "dy_m": number("m"), "angle_deg": number("degrees"), "quality": number()},
)
def register_images(camera, scan, camera_pixel_m, scan_pixel_m):
    quality, angle, shift = align_survey(camera, scan, camera_pixel_m, scan_pixel_m)
    return dict(dx_m=float(shift[0]), dy_m=float(shift[1]), angle_deg=float(angle), quality=float(quality))
