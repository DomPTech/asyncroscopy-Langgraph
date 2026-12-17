"""Camera-only positioning for the EDMORE particle survey."""

import math
from typing import Any

import numpy as np
from scipy import ndimage

from .particle_survey import register_views
from .steps import image_shift, keep, size_particles, stage_matrix


def camera_registration(
    first: np.ndarray, wide: np.ndarray, pitch: float, wide_pitch: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Match signed TEM contrast, ignoring the unilluminated rim during registration."""

    def contrast(image: np.ndarray) -> np.ndarray:
        """Signed contrast against the local mean, zero on and near the unlit rim."""
        a = image.astype(float)
        level = np.median(a)
        lit = a > 0.6 * level
        a[~lit] = level
        return (ndimage.gaussian_filter(a, 12) - a) * ndimage.minimum_filter(lit, 61)

    quality, angle, shift = register_views(contrast(first), contrast(wide), pitch, wide_pitch, "TEM/TEM")
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]]), np.asarray(shift), quality


def camera_map(
    first: np.ndarray,
    wide: np.ndarray,
    after_x: np.ndarray,
    after_y: np.ndarray,
    pitch: float,
    wide_pitch: float,
    step: float,
) -> dict[str, Any]:
    """Fit axes from two successive positive moves. Apply no stage gain to particle sizes.

    The registration rotates first into wide, so its inverse maps wide into first."""
    shifts = [image_shift(a, b, pitch, trust=10) for a, b in ((first, after_x), (after_x, after_y))]
    vectors = [[v["x_m"], v["y_m"]] for v in shifts]
    calibration = stage_matrix(step, step, *vectors)
    rotation, shift, quality = camera_registration(first, wide, pitch, wide_pitch)
    axes = np.asarray(calibration["turn"]) @ rotation.T
    return dict(
        axes=axes,
        offset_m=axes @ shift,
        quality=quality,
        shift_quality=[v["quality"] for v in shifts],
        turn=calibration["turn"],
    )


def central_contrast(image: np.ndarray) -> float:
    """How far the strongest fine detail of the central quarter stands above its noise.

    A small central sample is enough to reject blank or featureless views."""
    r = min(image.shape) // 4
    patch = image[
        len(image) // 2 - r : len(image) // 2 + r, image.shape[1] // 2 - r : image.shape[1] // 2 + r
    ].astype(float)
    detail = ndimage.gaussian_filter(patch, 1) - ndimage.gaussian_filter(patch, 5)
    detail -= np.median(detail)
    noise = 1.4826 * np.median(np.abs(detail))
    return float(np.percentile(np.abs(detail), 99.9) / noise) if noise > 0 else 0.0


def camera_light(frame: dict, mapping: dict | None = None) -> dict[str, float]:
    """Estimate illuminated area and feature contrast in the requested six-micron square.

    Small blocks are averaged first, to tell the beam edge from isolated dark particles."""
    image = frame["image"]
    pitch = frame["pixel_m"]
    stride = max(1, len(image) // 256)
    a = ndimage.uniform_filter(image.astype(float), stride)[stride // 2 :: stride, stride // 2 :: stride]
    level = float(np.percentile(a, 95))
    if not np.isfinite(level) or level <= 0:
        return {"coverage": 0.0, "contrast": 0.0}
    y, x = np.indices(a.shape, dtype=float)
    x = (x - (a.shape[1] - 1) / 2) * pitch * stride
    y = ((a.shape[0] - 1) / 2 - y) * pitch * stride
    axes = np.eye(2) if mapping is None else mapping["axes"]
    offset = (0.0, 0.0) if mapping is None else mapping["offset_m"]
    target = np.ones_like(x, dtype=bool)
    for row, delta in zip(axes, offset):
        target &= np.abs(row[0] * x + row[1] * y + delta) <= 3e-6
    lit = ndimage.binary_fill_holes(a > level / 2) & target
    corners = np.array([[x, y] for x in (-3e-6, 3e-6) for y in (-3e-6, 3e-6)])
    fits = np.all(np.abs((corners - offset) @ axes) <= np.array(image.shape[::-1]) * pitch / 2)
    coverage = float(lit.sum() / target.sum()) if fits and target.any() else 0.0
    return {"coverage": coverage, "contrast": central_contrast(image)}


def usable_light(stats: dict) -> bool:
    """Whether the beam lights the whole square and the view shows features."""
    return stats["coverage"] >= 0.99 and stats["contrast"] >= 4


def wide_camera(scope: Any, initial: float) -> tuple[dict, dict]:
    """On EDMORE, increasing C2 spreads the beam. Stop at the first usable view."""
    setting = initial
    for _ in range(8):
        scope.act("optics.intensity", intensity=setting)
        preview = scope.act("acquire.image", size=512, exposure_s=0.8)
        stats = camera_light(preview)
        if stats["coverage"] >= 0.99:
            frame = scope.act("acquire.image", size=2048, exposure_s=0.8)
            stats = camera_light(frame)
            if usable_light(stats):
                return frame, dict(stats, intensity=setting)
        if setting >= 1:
            break
        setting = min(1.0, setting + 0.05)
    raise ValueError(f"No usable TEM illumination after the preview sweep: {stats}")


def camera_survey(scope: Any, wide_mag: float = 9000) -> tuple[dict, np.ndarray, dict]:
    """Acquire both views before calibration. A return command restores nominal XY only.

    The three calibration frames keep identical settings."""
    home = scope.read("stage.move")
    mag = scope.read("optics.magnification")
    light = scope.read("optics.intensity")
    x, y = home["x_m"], home["y_m"]

    try:
        first = scope.tem_survey()
        try:
            scope.act("optics.magnification", magnification=wide_mag)
            wide, light_stats = wide_camera(scope, light["intensity"])
        finally:
            scope.act("optics.magnification", **mag)
        step = first["pixel_m"] * len(first["image"]) / 5
        try:
            scope.act("stage.move", x_m=x + step, y_m=y)
            after_x = scope.tem_survey()
            scope.act("stage.move", x_m=x + step, y_m=y + step)
            after_y = scope.tem_survey()
        finally:
            scope.act("stage.move", x_m=x, y_m=y)
    finally:
        scope.act("optics.intensity", **light)
    mapping = camera_map(
        first["image"],
        wide["image"],
        after_x["image"],
        after_y["image"],
        first["pixel_m"],
        wide["pixel_m"],
        step,
    )
    stats = camera_light(wide, mapping)
    if not usable_light(stats):
        raise ValueError(f"Insufficient illumination of the registered TEM square: {stats}")
    mapping["illumination"] = dict(stats, intensity=light_stats["intensity"])
    return wide, np.array([x, y]), mapping


def camera_candidates(frame: dict, params: dict, *, diagnostics: dict | None = None) -> np.ndarray:
    """The original dark TEM segmentation and aspect filter, in image coordinates."""
    if not usable_light(camera_light(frame)):
        raise ValueError("Insufficient TEM illumination or contrast. Reacquire before segmentation.")
    lo, hi = [nm * 1e-9 for nm in params["size_nm"]]
    low, high = params["aspect"]
    measured = size_particles(frame["image"], frame["pixel_m"], lo, hi, "dark", 5, low)
    spots = measured["found"]
    aspect = [low if low <= 1.6 else max(1.6, 0.55 * low), high]
    spots = keep(spots, {"aspect": aspect})["found"]
    if diagnostics is not None:
        diagnostics.update(measured=measured["everything"], accepted=spots)
    return np.array([[p["x_m"], p["y_m"]] for p in spots]).reshape(-1, 2)


def camera_positions(points: np.ndarray, origin: np.ndarray, mapping: dict) -> dict[str, list]:
    """Transform every candidate once. Only the challenge square limits the output."""
    local = points @ mapping["axes"].T + mapping["offset_m"]
    inside = np.all(np.abs(local) <= 3e-6, axis=1)
    return {"positions_nm": ((origin + local[inside]) * 1e9).tolist()}


def camera_particles(
    scope: Any, smallest_m: float, largest_m: float, aspect_low: float, aspect_high: float
) -> dict[str, Any]:
    """Survey with the camera and give the stage position of each particle in the size and aspect ranges."""
    frame, origin, mapping = camera_survey(scope)
    params = dict(size_nm=[smallest_m * 1e9, largest_m * 1e9], aspect=[aspect_low, aspect_high])
    points = camera_candidates(frame, params)
    positions = camera_positions(points, origin, mapping)["positions_nm"]
    found = [dict(stage_x_m=x * 1e-9, stage_y_m=y * 1e-9) for x, y in positions]
    return dict(found=found, count=len(found), illumination=mapping["illumination"])
