import json
import os
import time

import numpy as np
import pytest
from conftest import workbench

from workflow_server.core.scope import Scope, connect
from workflow_server.core.steps import steps

names = """calibrate_stage find_particles find_particles_reference focus_sweep map_region particle_spectra raster_count
raster_count_tiled spectrum_at_best_region spectrum_at_point spectrum_on_feature""".split()


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    book = workbench(tmp_path_factory.mktemp("survey") / "library.db")
    yield book
    book.close()


class WanderingScope(Scope):
    kind = "bench"
    angle = 0.3

    def __init__(self, spots, scales=(0.84,)):
        super().__init__()
        self.spots, self.scales, self.moves = spots, scales, 0
        self.read_at, self.true = np.zeros(2), np.zeros(2)
        self.state = {"optics.fov": {"fov_m": 1e-6}, "beam.blank": {"blanked": True}}

    def available(self):
        return {"stage.move", "acquire.scan", *self.state}

    def _do(self, role, args):
        if role == "stage.move":
            wanted = np.array(
                [old if new is None else new for old, new in zip(self.read_at, (args["x_m"], args["y_m"]))]
            )
            self.true = self.true + (wanted - self.read_at) * self.scales[self.moves % len(self.scales)]
            self.read_at, self.moves = wanted, self.moves + 1
        elif role == "acquire.scan":
            return self.scan(args["size"], args["fov_m"] or self.state["optics.fov"]["fov_m"])
        elif role in self.state:
            self.state[role].update(args)
        return {}

    def scan(self, size, fov):
        if self.state["beam.blank"]["blanked"]:
            return {"image": np.zeros((size, size)), "pixel_m": fov / size, "key": "dark"}
        pixel = fov / size
        c, s = np.cos(self.angle), np.sin(self.angle)
        across = (self.spots[:, :2] - self.true) @ np.array([[c, -s], [s, c]])
        image = np.random.default_rng(self.moves).normal(1000, 40, (size, size))
        yy, xx = np.mgrid[:size, :size]
        for (x, y), width in zip(across, self.spots[:, 2]):
            column, row, r = x / pixel + (size - 1) / 2, (size - 1) / 2 - y / pixel, width / 2 / pixel
            if -r < column < size + r and -r < row < size + r:
                image[(yy - row) ** 2 + (xx - column) ** 2 <= r * r] = 3000
        return {"image": image, "pixel_m": pixel, "key": "scan"}

    def _get(self, role):
        if role == "stage.move":
            return {"x_m": self.read_at[0], "y_m": self.read_at[1], "z_m": 0.0, "a_rad": 0.0, "b_rad": 0.0}
        return dict(self.state[role])


def scattered(count, half, seed=3, apart=8e-8):
    rng, spots = np.random.default_rng(seed), []
    while len(spots) < count:
        x, y = rng.uniform(-half, half, 2)
        if all(np.hypot(x - a, y - b) > apart for a, b, _ in spots):
            spots.append((x, y, rng.uniform(2e-8, 4e-8)))
    return np.array(spots)


def test_every_shipped_workflow_is_sound_and_has_a_guide(shipped):
    for name in names:
        assert shipped.workflow(name).problems() == [], name
        guide = shipped.latest(name)["guide"]
        for heading in ("## When to use", "## Settings", "## Pitfalls", "## Verification"):
            assert heading in guide, (name, heading)


def test_find_particles_follows_rotated_scans_and_learns_the_movement_factor(shipped):
    scope = WanderingScope(scattered(75, 0.85e-6), scales=(0.68, 0.91))
    scope.read_at = np.array([2e-6, -3e-6])
    anchor = scope.read_at.copy()  # deliberately unrelated to the physical origin
    c, s = np.cos(scope.angle), np.sin(scope.angle)
    options = dict(smallest_m=15e-9, largest_m=60e-9, half_m=0.91e-6, size=512, turn=[[c, -s], [s, c]])
    wf = shipped.workflow("find_particles_reference")
    for axis, expected in [(None, None), ("x_m", 0.68), ("y_m", 0.91)]:
        if axis:
            scope.act("stage.move", **{axis: scope.read("stage.move")[axis] + 200e-9})
        record = wf.run(scope, options)
        assert record["status"] == "done", record["error"]
        out = record["outputs"]
        assert out["centre_m"] == pytest.approx(anchor + scope.true, abs=2e-9)
        assert out["offset_m"] == pytest.approx(anchor + scope.true - scope.read_at, abs=2e-9)
        if expected is None:
            assert out["factor"] is None and out["quality"] is None
        else:
            assert out["factor"] == pytest.approx(expected, abs=0.01)
            assert out["quality"] >= 10
        assert out["count"] > 25
        for particle in out["found"]:
            xy = [particle["stage_x_m"], particle["stage_y_m"]]
            assert np.min(np.linalg.norm(scope.spots[:, :2] + anchor - xy, axis=1)) < 5e-9
        options["reference"] = out["reference"]


def test_map_is_placed_from_images_and_a_raster_counts_each_particle_once(shipped):
    scope = WanderingScope(scattered(500, 2.6e-6), scales=(0.84, 0.95, 0.7, 1.1))
    true = []
    record = shipped.workflow("map_region").run(
        scope,
        {"width_m": 2.5e-6, "height_m": 2.5e-6, "fov_m": 1.2e-6, "size": 512},
        on_event=lambda entry: true.append(scope.true.copy()) if entry["node"] == "scan" else None,
    )
    assert record["status"] == "done", record["error"]
    tiles = record["outputs"]["tiles"]
    places = np.array([[tile["x_m"], tile["y_m"]] for tile in tiles])
    off = (places - places[0]) - (np.array(true) - true[0])
    placed = np.array([tile["quality"] > 0 for tile in tiles])
    assert record["outputs"]["missed"] <= 1 and placed.sum() >= 9
    assert np.abs(off[placed]).max() < 2e-8
    stage = np.array([[tile["stage_x_m"], tile["stage_y_m"]] for tile in tiles])
    assert np.abs((stage - stage[0]) - (np.array(true) - true[0])).max() > 1e-7
    assert scope.read_at == pytest.approx([0, 0], abs=1e-12) and scope.state["beam.blank"]["blanked"]

    spots = scattered(400, 2.2e-6)
    scope = WanderingScope(spots, scales=(1.0,))
    scope.angle = 0.0
    tile = {"width_m": 2.5e-6, "height_m": 2.5e-6, "fov_m": 1.2e-6, "size": 512}
    record = shipped.workflow("raster_count_tiled").run(
        scope, {**tile, "x_m": 0.0, "y_m": 0.0, "smallest_m": 1e-8, "largest_m": 6e-8}
    )
    assert record["status"] == "done", record["error"]
    inside = int((np.abs(spots[:, :2]) <= 1.25e-6).all(1).sum())
    assert record["outputs"]["tiles"] >= 9 and abs(record["outputs"]["count"] - inside) <= 2


def test_movement_factor_refuses_mismatched_scans_and_drops_private_metadata():
    from types import SimpleNamespace

    from workflow_server.core.particle_scope import scan_metadata
    from workflow_server.core.particle_survey import movement_factor

    rng = np.random.default_rng(92)
    a = dict(stage_m=[0, 0], image=rng.normal(size=(256, 256)), pixel_m=1e-9)
    b = dict(a, image=rng.normal(size=(256, 256)), stage_m=[30e-9, 0])
    with pytest.raises(ValueError, match="same pixel size"):
        movement_factor(a, dict(b, pixel_m=2e-9))
    with pytest.raises(ValueError, match="do not match"):
        movement_factor(a, b)
    settings = SimpleNamespace(scan_rotation=0.0, dwell_time=2e-6, frame_time=8.4)
    result = SimpleNamespace(pixel_size=SimpleNamespace(x=3e-9, y=3e-9), detector="HAADF")
    md = scan_metadata(SimpleNamespace(binary_result=result, scan_settings=settings, private_truth="secret"))
    assert md == dict(detector="HAADF", rotation_rad=0.0, dwell_s=2e-6, frame_s=8.4)
    a = dict(stage_m=[0, 0], image=np.ones((32, 32)), pixel_m=3e-9, metadata=md)
    with pytest.raises(ValueError, match="rotation_rad"):
        movement_factor(a, dict(a, metadata=dict(md, rotation_rad=0.3)))


@pytest.mark.twin
def test_twin_calibration_and_map(shipped):
    address = os.environ.get("WORKFLOW_SERVER_TWIN")
    if not address:
        pytest.skip("set WORKFLOW_SERVER_TWIN to the host:port of a running twin")
    scope = connect(address)
    microscope = scope.m
    configuration = microscope.service.autoscript.server.configuration
    configuration.get_value("twin.holder=in")
    deadline = time.monotonic() + 180
    while microscope.vacuum.state != "Ready" and time.monotonic() < deadline:
        time.sleep(1)
    configuration.get_value("twin.msample=Au_on_holey_carbon")
    microscope.vacuum.column_valves.open()
    scope.act("stage.move", x_m=1e-6, y_m=5e-7, z_m=0.0, a_rad=0.0)
    learned = shipped.workflow("calibrate_stage").run(scope)
    assert learned["status"] == "done", learned["error"]
    assert learned["outputs"]["quality"] > 10 and 0.4 < learned["outputs"]["scale"] < 1.4
    true = []
    record = shipped.workflow("map_region").run(
        scope,
        {"width_m": 4e-6, "height_m": 2e-6, "fov_m": 2e-6, "size": 1024},
        on_event=lambda entry: (
            true.append(json.loads(configuration.get_value("twin.mtruth"))["last"]["centre_nm"])
            if entry["node"] == "scan"
            else None
        ),
    )
    assert record["status"] == "done", record["error"]
    places = np.array([[tile["x_m"], tile["y_m"]] for tile in record["outputs"]["tiles"]]) * 1e9
    placed = [tile["quality"] > 0 for tile in record["outputs"]["tiles"]]
    assert sum(placed) >= len(placed) - 1 >= 1
    assert np.abs((places - places[0]) - (np.array(true) - true[0]))[placed].max() < 10
    scope.close()



def test_survey_sizing_preserves_coarsely_sampled_images():
    image = np.random.default_rng(7).normal(50, 2, (128, 128))
    image[40:52, 70:82] += 80
    args = dict(image=image, pixel_m=2e-9, smallest_m=10e-9, largest_m=40e-9, tone="bright", least_aspect=1)
    expected = steps["size_particles"].run(dict(args, strength=5))
    assert expected["count"] == 1
    assert steps["size_survey_particles"].run(dict(args, strength=None)) == expected
    assert steps["size_particles"].inputs["strength"]["default"] == 5


def test_survey_sizing_recovers_textured_particles_and_respects_override():
    y, x = np.indices((256, 256))
    blank = np.random.default_rng(34).normal(50, 1, x.shape)
    texture = (1 + np.cos(x * np.pi / 3)) * (1 + np.cos(y * np.pi / 3))
    image = blank.copy()
    for col, brightness in [(86, 12), (155, 4)]:
        image += brightness * texture * ((x - col) ** 2 + (y - 128) ** 2 < 28**2)

    def measure(frame, strength=None):
        return steps["size_survey_particles"].run(
            dict(
                image=frame,
                pixel_m=4e-11,
                smallest_m=1e-9,
                largest_m=4e-9,
                tone="bright",
                strength=strength,
                least_aspect=1,
            )
        )

    automatic = measure(image)
    assert automatic == measure(image, 3)
    assert automatic["count"] == 2
    assert sorted(p["x"] * 256 for p in automatic["found"]) == pytest.approx([86.5, 155.5], abs=1)
    assert measure(blank)["count"] == 0


@pytest.mark.parametrize("tone", ["bright", "dark"])
def test_survey_keeps_dim_neighbors_and_recovers_diameters(tone):
    y, x = np.indices((256, 256))
    image = np.random.default_rng(0).normal(50, 2, x.shape)
    centers = range(34, 244, 62)
    for col in centers:
        for row in centers:
            image += (2 if col == 96 else 23) * ((x - col) ** 2 + (y - row) ** 2 < 22**2)
    result = steps["size_survey_particles"].run(
        dict(
            image=image if tone == "bright" else 100 - image,
            pixel_m=4e-11,
            smallest_m=1e-9,
            largest_m=4e-9,
            tone=tone,
            strength=None,
            least_aspect=1,
        )
    )
    assert result["count"] == 16
    for row in centers:
        for col in centers:
            near = [
                p
                for p in result["found"]
                if abs(p["x"] * 256 - 0.5 - col) < 2 and abs(p["y"] * 256 - 0.5 - row) < 2
            ]
            assert len(near) == 1
            assert near[0]["size_m"] * 1e9 == pytest.approx(1.76, abs=0.12)


def test_survey_weak_bridge_does_not_hide_a_dim_neighbor():
    # The smoothed gap joins at the growth threshold, above which two peaks remain.
    y, x = np.indices((192, 192))
    image = np.random.default_rng(7).normal(50, 2, x.shape)
    for center, signal in [(58, 5), (119, 22)]:
        image += signal * ((x - center) ** 2 + (y - 96) ** 2 < 25**2)
    result = steps["size_survey_particles"].run(
        dict(
            image=image,
            pixel_m=4e-11,
            smallest_m=1e-9,
            largest_m=4e-9,
            tone="bright",
            strength=None,
            least_aspect=1,
        )
    )
    assert result["count"] == 2
    assert sorted(p["x"] * 192 for p in result["found"]) == pytest.approx([58.5, 119.5], abs=1)
    assert all(abs(p["size_m"] * 1e9 - 2) < 0.1 for p in result["found"])


def test_a_map_over_a_blank_area_goes_on_without_the_calibration(shipped):
    scope = WanderingScope(np.array([[5e-5, 5e-5, 3e-8]]))
    learned = shipped.workflow("calibrate_stage").run(scope, {"fov_m": 1e-6, "size": 512, "must_match": False})
    assert learned["status"] == "done" and learned["outputs"]["matched"] is False and learned["outputs"]["turn"] is None
    record = shipped.workflow("map_region").run(
        scope, {"width_m": 1.6e-6, "height_m": 1e-6, "fov_m": 1e-6, "size": 512, "scale": 0.9}
    )
    assert record["status"] == "done", record["error"]
    assert record["outputs"]["calibrated"] is False and record["outputs"]["scale"] == 0.9
