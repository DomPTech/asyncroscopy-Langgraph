"""A small, deterministic stand-in for AutoScript's TemMicroscopeClient, for export parity tests.

It is not a model to tune skills on. Its pictures hold particles that blur with defocus and move with beam tilt
times defocus, and it logs every setting and acquisition, so two runs can be compared call for call.
"""

import enum
import math
import sys
import types
from typing import Any

import numpy as np
import pytest
from scipy import ndimage


class Point:
    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self.x, self.y = float(x), float(y)


class StagePosition:
    def __init__(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        a: float | None = None,
        b: float | None = None,
    ) -> None:
        self.x, self.y, self.z, self.a, self.b = x, y, z, a, b


CameraType = enum.Enum("CameraType", "BM_CETA")
DetectorType = enum.Enum("DetectorType", "HAADF")
OpticalMode = enum.Enum("OpticalMode", "TEM STEM")


def install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put fake autoscript_tem_microscope_client modules into sys.modules for one test."""
    structures = types.ModuleType("autoscript_tem_microscope_client.structures")
    structures.Point, structures.StagePosition = Point, StagePosition
    enumerations = types.ModuleType("autoscript_tem_microscope_client.enumerations")
    enumerations.CameraType, enumerations.DetectorType, enumerations.OpticalMode = (
        CameraType,
        DetectorType,
        OpticalMode,
    )
    package = types.ModuleType("autoscript_tem_microscope_client")
    package.structures, package.enumerations = structures, enumerations
    for module in (package, structures, enumerations):
        monkeypatch.setitem(sys.modules, module.__name__, module)


class Bag:
    """Plain attributes."""


class Step:
    def __init__(self, nominal: float) -> None:
        self.nominal = nominal


class Frame:
    def __init__(self, data: np.ndarray, pixel_m: float) -> None:
        self.data = data
        self.metadata = Bag()
        self.metadata.binary_result = Bag()
        self.metadata.binary_result.pixel_size = Point(pixel_m, pixel_m)


class Logged:
    """Attributes whose every assignment is logged by the microscope."""

    def __init__(self, log: list, path: str, **values: Any) -> None:
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_path", path)
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        shown = (
            (value.x, value.y)
            if isinstance(value, Point)
            else value.nominal
            if isinstance(value, Step)
            else str(value)
            if isinstance(value, enum.Enum)
            else value
        )
        self._log.append(("set", f"{self._path}.{name}", shown))
        object.__setattr__(self, name, value)


class FakeMicroscope:
    def __init__(self, seed: int = 1, version: str = "Talos Twin 1.0") -> None:
        self.rng = np.random.default_rng(seed)
        self.log: list[tuple] = []
        self.eucentric_z = float(self.rng.uniform(-4e-6, 4e-6))
        self.c2_centre = Point(*self.rng.uniform(-3e-6, 3e-6, 2))
        self.particles = np.column_stack(
            [self.rng.uniform(-8e-6, 8e-6, (40000, 2)), self.rng.uniform(8e-9, 60e-9, 40000)]
        )
        self.service = Bag()
        self.service.autoscript = Bag()
        self.service.autoscript.server = Bag()
        self.service.autoscript.server.version = version
        log = self.log
        mags = [Step(v) for v in (2000, 5000, 10000, 20000, 46000, 100000, 200000, 400000)]
        self.optics = Logged(
            log,
            "optics",
            optical_mode=OpticalMode.TEM,
            intensity=0.5,
            spot_size_index=3,
            scan_field_of_view=2e-6,
            paused_scan_beam_position=Point(0.5, 0.5),
            magnification=Logged(log, "optics.magnification", value=mags[5], available_values=mags),
            focusing=Bag(),
            deflectors=Logged(
                log, "optics.deflectors", beam_tilt=Point(), beam_shift=Point(), image_shift=Point()
            ),
            aperture_mechanisms=Bag(),
            blanker=Bag(),
            acceleration_voltage=Bag(),
            camera_length=Logged(
                log,
                "optics.camera_length",
                value=Step(0.1),
                available_values=[Step(v) for v in (0.05, 0.1, 0.2, 0.5)],
            ),
        )
        self.optics.focusing.tem = Logged(log, "optics.focusing.tem", defocus=1.5e-6)
        self.optics.aperture_mechanisms.C2 = Logged(log, "optics.aperture_mechanisms.C2", position=Point())
        self.optics.blanker.is_beam_blanked = False
        self.optics.blanker.blank = lambda: self.blank(True)
        self.optics.blanker.unblank = lambda: self.blank(False)
        self.optics.acceleration_voltage.value = 200e3
        self.specimen = Bag()
        self.specimen.stage = Bag()
        self.specimen.stage.position = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        self.specimen.stage.absolute_move = self.move
        self.acquisition = Bag()
        self.acquisition.acquire_camera_image = self.camera
        self.acquisition.acquire_stem_image = self.scan

    def blank(self, blanked: bool) -> None:
        self.log.append(("blank", blanked))
        self.optics.blanker.is_beam_blanked = blanked

    def move(self, target: StagePosition) -> None:
        self.log.append(("move", target.x, target.y, target.z, target.a, target.b))
        now = self.specimen.stage.position
        old, new = (now.x, now.y, now.z, now.a, now.b), (target.x, target.y, target.z, target.a, target.b)
        self.specimen.stage.position = StagePosition(
            *[was if wanted is None else float(wanted) for was, wanted in zip(old, new)]
        )

    def render(
        self, size: int, pixel_m: float, centre: tuple[float, float], blur_m: float, dark: bool, level: float
    ) -> np.ndarray:
        image = np.zeros((size, size))
        half = size * pixel_m / 2
        near = self.particles[
            (np.abs(self.particles[:, 0] - centre[0]) < half + 1e-7)
            & (np.abs(self.particles[:, 1] - centre[1]) < half + 1e-7)
        ]
        rows, cols = np.ogrid[:size, :size]
        for x, y, d in near:
            c, r, radius = (x - centre[0] + half) / pixel_m, (y - centre[1] + half) / pixel_m, d / 2 / pixel_m
            r0, r1, c0, c1 = (
                max(int(r - radius - 1), 0),
                min(int(r + radius) + 2, size),
                max(int(c - radius - 1), 0),
                min(int(c + radius) + 2, size),
            )
            if r0 < r1 and c0 < c1:
                image[r0:r1, c0:c1] = np.maximum(
                    image[r0:r1, c0:c1], (rows[r0:r1] - r) ** 2 + (cols[:, c0:c1] - c) ** 2 <= radius**2
                )
        image = ndimage.gaussian_filter(image, max(blur_m / pixel_m, 0.3))
        signal = level * ((1 - 0.3 * image) if dark else (0.05 + image))
        return self.rng.poisson(np.maximum(signal, 0)).astype(np.uint16)

    def camera(self, camera: CameraType, size: int, exposure: float) -> Frame:
        self.log.append(("camera", size, exposure))
        optics, stage = self.optics, self.specimen.stage.position
        pixel = 2.0e-5 / optics.magnification.value.nominal * 1024 / size
        tilt, shift, height = (
            optics.deflectors.beam_tilt,
            optics.deflectors.image_shift,
            stage.z - self.eucentric_z,
        )
        defocus = optics.focusing.tem.defocus + height
        centre = (
            stage.x + shift.x - 2 * defocus * tilt.x,
            stage.y + shift.y - 2 * defocus * tilt.y + height * math.sin(stage.a or 0.0),
        )
        aperture = optics.aperture_mechanisms.C2.position
        miss = math.hypot(aperture.x - self.c2_centre.x, aperture.y - self.c2_centre.y)
        level = (
            0.0
            if optics.blanker.is_beam_blanked
            else 400 * exposure * (0.3 + optics.intensity) * math.exp(-((miss / 2e-5) ** 2))
        )
        return Frame(
            self.render(size, pixel, centre, 0.5e-9 + 0.003 * abs(defocus), True, max(level, 1.0)), pixel
        )

    def scan(self, detector: DetectorType, size: int, dwell: float) -> Frame:
        self.log.append(("scan", str(detector), size, dwell))
        pixel, stage = self.optics.scan_field_of_view / size, self.specimen.stage.position
        level = 0.0 if self.optics.blanker.is_beam_blanked else 2e6 * dwell
        return Frame(self.render(size, pixel, (stage.x, stage.y), 1e-9, False, max(level, 1.0)), pixel)
