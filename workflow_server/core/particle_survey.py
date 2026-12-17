"""Registration of paired TEM/STEM frames and successive particle scans."""

import math
import time
from typing import Any

import numpy as np
from scipy import ndimage
from skimage import segmentation

from .steps import (
    Outputs,
    Tone,
    image_shift,
    items,
    pixels,
    size_particles,
    split_touching,
    squareness,
    step,
    steps,
)


@step(
    "size_survey_particles",
    "Size particles after suppressing texture below the requested diameter.",
    {
        **steps["size_particles"].inputs,
        "strength": {
            **steps["size_particles"].inputs["strength"],
            "default": None,
            "doc": "Edge threshold in noise multiples. Automatic uses 3 for well sampled images and 5 otherwise.",
        },
    },
    steps["size_particles"].outputs,
)
def size_survey_particles(image, pixel_m, smallest_m, largest_m, tone, strength, least_aspect):
    """Extend smoothing only on well sampled particle surveys. Gaussian variances add."""
    sigma = min(4.0, 0.12 * smallest_m / pixel_m)
    if strength is None:
        strength = 3.0 if sigma >= 2.0 else 5.0
    if sigma >= 2.0:
        a = pixels(image) * (-1 if Tone(tone) is Tone.DARK else 1)
        return grow_survey_particles(a, pixel_m, smallest_m, largest_m, sigma, strength, least_aspect)
    if sigma > 1.0:
        # The shared sizing step already applies a one-pixel Gaussian in this range.
        image = ndimage.gaussian_filter(np.asarray(image, dtype=float), math.sqrt(sigma**2 - 1.0))
    return size_particles(image, pixel_m, smallest_m, largest_m, tone, strength, least_aspect)


def grow_survey_particles(a, pixel_m, smallest_m, largest_m, sigma, strength, least_aspect):
    """Grow confident interiors on resolved scans, then split touching particles before sizing."""
    smooth = ndimage.gaussian_filter(a, sigma)
    span = int(np.clip(round(1.6 * largest_m / pixel_m), 5, max(5, min(a.shape) // 3)))
    over = smooth - ndimage.grey_opening(smooth, size=span)
    # Estimate noise from the lower tail so bright particles do not dominate dense fields.
    # For Gaussian noise, the 10th and 25th percentiles are 0.607 standard deviations apart.
    q10, q25 = np.percentile(over, [10, 25])
    noise = max(float(q25 - q10) / 0.607, 1e-12)
    over -= q25
    edge = strength * noise
    # Give each strong interior its own peak even when weak edges form a bridge.
    seeds, _ = ndimage.label(over > edge + noise)
    labels = segmentation.watershed(-over, seeds, mask=over > edge)
    # Keep the same shape and diameter conventions as the shared particle sizer.
    found = []
    for n, place in enumerate(ndimage.find_objects(labels), 1):
        place = tuple(slice(max(side.start - 1, 0), side.stop + 1) for side in place)
        mine, level = labels[place] == n, over[place]
        if mine.sum() < 3:
            continue
        top = float(np.percentile(level[mine], 90))
        for spot in split_touching(mine & (level > 0.5 * top), level, 0.5 * top):
            if spot.area < 3:
                continue
            points = spot.coords.astype(float)
            spread_out = np.linalg.eigvalsh(np.cov(points.T, bias=True) + np.eye(2) / 12)
            aspect = math.sqrt(spread_out[1] / spread_out[0])
            width = math.sqrt(spot.area / aspect)
            if aspect > 1.5:
                size = (1.5 * width**3 * max(aspect, least_aspect)) ** (1 / 3)
            else:
                size = math.sqrt(spot.area) * (
                    1.18 if width < 8 else 1.24 if squareness(points) > 0.3 else 1.128
                )
            row, column = points.mean(0) + [place[0].start, place[1].start]
            found.append(
                {
                    "x_m": float((column - (a.shape[1] - 1) / 2) * pixel_m),
                    "y_m": float(((a.shape[0] - 1) / 2 - row) * pixel_m),
                    "x": float((column + 0.5) / a.shape[1]),
                    "y": float((row + 0.5) / a.shape[0]),
                    "size_m": float(size * pixel_m),
                    "length_m": float(width * aspect * pixel_m),
                    "width_m": float(width * pixel_m),
                    "aspect": float(aspect),
                    "strength": float(top / noise),
                    "sum": float(level[tuple(spot.coords.T)].sum()),
                }
            )
    fits = [one for one in found if smallest_m <= one["size_m"] <= largest_m]
    return {"found": fits, "count": len(fits), "everything": found}


def align_survey(cam: np.ndarray, stem: np.ndarray, pc: float, ps: float) -> tuple[float, float, list[float]]:
    """Match TEM edge contrast to STEM mass contrast at a shared pixel pitch."""

    def features(img: np.ndarray, camera: bool) -> np.ndarray:
        """The edges of a camera image, or the bright mass of a scan, without the slow background."""
        a = np.asarray(img, float)
        high = a - ndimage.gaussian_filter(a, 5 if camera else 12)
        return ndimage.gaussian_filter(abs(high), 1.5) if camera else np.maximum(high, 0)

    if min(pc, ps) <= 0 or any(a.ndim != 2 or a.shape[0] != a.shape[1] for a in (cam, stem)):
        raise ValueError("Expected calibrated, square TEM and STEM images")
    return register_views(features(cam, True), features(stem, False), pc, ps, "TEM/STEM", whiten=True)


def register_views(
    source: np.ndarray, target: np.ndarray, pc: float, ps: float, label: str, *, whiten: bool = False
) -> tuple[float, float, list[float]]:
    """Rotate the first image onto the second. Express their centre offset in target axes.

    whiten uses a partial phase correlation. It damps broad background peaks and keeps more signal on noisy images
    than a full phase correlation. The search goes from a coarse grid of angles to a fine one."""

    def search(n: int, angles: Any) -> tuple[float, float, list[float]]:
        """The best quality, angle and shift over angles, with source on a grid of n pixels."""
        pitch = max(pc * len(source), ps * len(target) / 2) / n

        def sample(a: np.ndarray, p: float, size: int) -> np.ndarray:
            """a at the search pitch on a centred grid of size pixels, scaled to its noise and clipped."""
            scale = pitch / p
            v = ndimage.gaussian_filter(a, 0.4 * scale)
            v = ndimage.affine_transform(
                v,
                np.eye(2) * scale,
                (len(v) - 1 - (size - 1) * scale) / 2,
                output_shape=(size, size),
                order=1,
            )
            v = np.clip((v - np.median(v)) / max(v.std(), 1e-12), -2, 3)
            return v - v.mean()

        x, y = sample(source, pc, n), sample(target, ps, 2 * n)
        spectrum = np.fft.rfft2(y)
        best = None
        for angle in angles:
            u = ndimage.rotate(x, angle, reshape=False, order=1)
            cross = spectrum * np.fft.rfft2(u, s=y.shape).conj()
            if whiten:
                cross /= np.sqrt(np.maximum(np.abs(cross), 1e-12))
            c = np.fft.irfft2(cross, s=y.shape)
            row, col = np.unravel_index(c.argmax(), c.shape)
            q = float((c.max() - c.mean()) / max(c.std(), 1e-12))
            if best is None or q > best[0]:
                best = q, float(angle), [(n / 2 - col) * pitch, (row - n / 2) * pitch]
        return best

    _, theta, _ = search(128, range(-180, 180, 3))
    _, theta, _ = search(256, theta + np.arange(-2, 2.01, 0.5))
    quality, theta, shift = search(512, theta + np.arange(-0.5, 0.51, 0.25))
    if not math.isfinite(quality) or quality < 10 or max(map(abs, shift)) >= ps * len(target) / 2:
        raise ValueError(
            f"Unreliable {label} registration (quality {quality:.1f}). Check illumination and field overlap."
        )
    return quality, theta, shift


def survey_geometry(scan: dict, turn: Any) -> tuple[dict, np.ndarray]:
    """Validate reported geometry before using a scan as an EDMORE reference."""
    md = dict(scan.get("metadata", {}))
    axes = np.eye(2) if turn is None else np.asarray(turn, float)
    if "pixel_xy_m" in md:
        dims = md["size_px"]
        if dims != list(scan["image"].shape[::-1]) or not np.allclose(
            np.multiply(dims, md["pixel_xy_m"]), md["fov_xy_m"], rtol=1e-5, atol=1e-15
        ):
            raise ValueError("Scan dimensions, pixel pitch and field of view disagree")
        md.update(stage_xy_m=list(scan["stage_m"]), z_m=scan["z_m"], tilt_rad=scan["tilt_rad"])
        if not md.get("timestamp") or not md.get("frame_s") or not md.get("dwell_s"):
            raise ValueError("A survey needs acquisition time, frame time and dwell time")
        if md["frame_s"] + 1e-6 < math.prod(dims) * md["dwell_s"]:
            raise ValueError("Reported frame is shorter than its pixel dwell budget")
        if not np.allclose(md["scan_area"], [0, 0, 1, 1]):
            raise ValueError("Use a full frame for the survey")
        angle = md["rotation_rad"]
        if np.array_equal(axes, np.eye(2)):
            c, s = math.cos(angle), math.sin(angle)
            axes = np.array([[c, -s], [s, c]])
    return md, axes


def frame_middle(md: dict) -> float:
    """The time of the middle of a frame, in seconds since the epoch."""
    end = time.mktime(time.strptime(md["timestamp"], "%Y-%m-%dT%H:%M:%S"))
    return end - md["frame_s"] / 2


def scan_elapsed(old: dict, new: dict) -> float:
    """The seconds between the middles of two frames. Refuse frames out of order."""
    elapsed = frame_middle(new) - frame_middle(old)
    if elapsed < 0:
        raise ValueError("Survey timestamps are out of order")
    return elapsed


def check_same_scan(old: dict, new: dict) -> None:
    """Refuse two scans whose settings differ, so that only the stage moved between them."""
    for field in (
        "detector",
        "rotation_rad",
        "beam_shift_m",
        "scan_area",
        "z_m",
        "tilt_rad",
        "dwell_s",
        "fov_xy_m",
    ):
        if field in old and field in new and old[field] != new[field]:
            raise ValueError(f"Scan {field} changed. Start a new reference.")


def note_camera(metadata: dict, survey: dict, angle: float, quality: float) -> None:
    """Add the camera image of a TEM_STEM survey, and how it matched the scan, to the scan metadata."""
    metadata.update(
        survey_mode="TEM_STEM",
        camera_rotation_deg=angle,
        camera_quality=quality,
        camera_pixel_m=survey["pixel_m"],
        camera_timestamp=survey["timestamp"],
        camera_exposure_s=survey["exposure_s"],
        camera_detector=survey["detector"],
    )


@step(
    "movement_factor",
    "Register two overlapping raw scans. Only relative motion is observable. Start with no before, then pass the returned reference.",
    {
        "before": {
            "type": "object",
            "default": None,
            "doc": "previous reference, including raw image, pixel_m, stage_m and centre_m",
        },
        "after": {
            "type": "object",
            "doc": "image, pixel_m and stage_m (readback [x,y] in metres) at the same scan settings",
        },
        "turn": items("image right/up to stage XY orientation, without scale", default=[[1, 0], [0, 1]]),
    },
    {
        "reference": {"type": "object", "doc": "current scan with estimated centre_m, for the next pair"},
        "centre_m": items("registered centre in the survey frame", "m"),
        "origin_m": items("first field readback", "m"),
        "axes": items("scan to stage orientation"),
        "local_m": items("centre relative to survey origin", "m"),
        "elapsed_s": {"type": "any", "doc": "time between frame midpoints when available"},
        "travel_m": items("signed displacement along stage axes", "m"),
        "offset_m": items("cumulative centre minus readback", "m"),
        "factor": {"type": "any", "doc": "travel / readback length, undefined without a readback change"},
        "quality": {
            "type": "any",
            "doc": "correlation peak in standard deviations for a camera pair or successive scans",
        },
    },
)
def movement_factor(before: dict | None, after: dict, turn: list[list[float]] | None = None) -> Outputs:
    """Use raw overlapping frames. Stage coordinates are in metres. The first frame anchors a local map."""
    stage = np.asarray(after["stage_m"], float)
    pixel = float(after["pixel_m"])
    if stage.shape != (2,) or not np.isfinite(stage).all() or not math.isfinite(pixel) or pixel <= 0:
        raise ValueError("Need finite stage XY and positive pixel size in metres")
    centre, travel = stage, np.zeros(2)
    factor = quality = elapsed = None
    new, axes = survey_geometry(after, turn)
    origin = stage
    survey = after.get("survey")
    if survey and before is None:
        quality, angle, displacement = align_survey(survey["image"], after["image"], survey["pixel_m"], pixel)
        centre = stage + axes @ displacement
        note_camera(new, survey, angle, quality)
    else:
        new["survey_mode"] = "STEM"
    if before is not None:
        if not math.isclose(pixel, before["pixel_m"], rel_tol=1e-6):
            raise ValueError("Use the same pixel size for both scans")
        if axes.shape != (2, 2) or not np.allclose(axes.T @ axes, np.eye(2), atol=1e-6):
            raise ValueError("Use stage_matrix.turn without scale")
        old = before.get("metadata", {})
        origin = np.asarray(before.get("origin_m", before.get("centre_m", before["stage_m"])))
        if "pixel_xy_m" in new:
            elapsed = scan_elapsed(old, new)
        check_same_scan(old, new)
        shift = image_shift(before["image"], after["image"], pixel, trust=10)
        travel = -axes @ [shift["x_m"], shift["y_m"]]
        centre = np.asarray(before.get("centre_m", before["stage_m"])) + travel
        distance = math.dist(stage, before["stage_m"])
        factor = math.hypot(*travel) / distance if distance else None
        quality = shift["quality"]
    reference = dict(
        image=after["image"],
        pixel_m=pixel,
        stage_m=stage.tolist(),
        centre_m=centre.tolist(),
        origin_m=origin.tolist(),
        metadata=new,
    )
    return dict(
        reference=reference,
        centre_m=centre.tolist(),
        travel_m=travel.tolist(),
        origin_m=origin.tolist(),
        axes=axes.tolist(),
        local_m=(centre - origin).tolist(),
        elapsed_s=elapsed,
        offset_m=(centre - stage).tolist(),
        factor=factor,
        quality=quality,
    )
