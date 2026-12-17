import numpy as np
import pytest
from scipy import ndimage

from workflow_server.core.tem_camera import camera_map, camera_positions, camera_survey


def test_camera_axes_and_cross_magnification():
    # A quarter-turn between views and a separate quarter-turn to the stage.
    rng = np.random.default_rng(66)
    wide = 1000 + 100 * ndimage.gaussian_filter(rng.normal(size=(512, 512)), 1)
    first = np.rot90(wide[104:360, 145:401])
    x = np.roll(first, -32, axis=0)
    y = np.roll(x, -32, axis=1)
    mapping = camera_map(first, wide, x, y, 1e-9, 1e-9, 40e-9)
    np.testing.assert_allclose(mapping["axes"], -np.eye(2), atol=0.01)
    np.testing.assert_allclose(mapping["offset_m"], [17e-9, 24e-9], atol=1e-9)


def test_nearby_particles_are_not_merged():
    points = np.array([[0.0, 0.0], [1e-9, 0.0], [3.1e-6, 0.0]])
    out = camera_positions(points, np.zeros(2), dict(axes=np.eye(2), offset_m=np.zeros(2)))
    assert out["positions_nm"] == [[0.0, 0.0], [1.0, 0.0]]


def test_restore_on_failed_calibration():
    class Scope:
        state = {
            "stage.move": {"x_m": 0.0, "y_m": 0.0},
            "optics.magnification": {"magnification": 20000},
            "optics.intensity": {"intensity": 0.4},
        }

        def tem_survey(self):
            return self.act("acquire.image")

        def read(self, role):
            return self.state[role].copy()

        def act(self, role, **args):
            if role == "acquire.image":
                if self.state["stage.move"]["x_m"]:
                    raise RuntimeError("camera unavailable")
                image = np.full((512, 512), 500.0, dtype=float)
                image[::16, ::16] += 100
                image += np.random.default_rng(1).normal(size=image.shape)
                return dict(image=image, pixel_m=14e-9)
            self.state[role] = args

    scope = Scope()
    start = scope.state.copy()
    with pytest.raises(RuntimeError, match="camera unavailable"):
        camera_survey(scope)
    assert scope.state == start


def test_rejects_dark_or_flat_frames_before_sizing(monkeypatch):
    from workflow_server.core import tem_camera

    monkeypatch.setattr(tem_camera, "size_particles", lambda *a, **kw: pytest.fail("sizing started"))
    a = np.zeros((512, 512))
    for level in (0.0, 100.0):
        a[140:370, 140:370] = level
        with pytest.raises(ValueError, match="illumination"):
            tem_camera.camera_candidates(dict(image=a, pixel_m=14e-9), {})


@pytest.mark.parametrize("first,usable", [(0.35, 0.45), (0.72, 0.72)])
def test_camera_illumination_depends_on_the_image(first, usable):
    from workflow_server.core.tem_camera import wide_camera

    class Preview:
        def act(self, role, **args):
            if role == "optics.intensity":
                self.setting = args["intensity"]
                return {}
            size = args["size"]
            a = np.full((size, size), 500.0)
            if self.setting + 1e-6 < usable:
                a[: size // 3] = 0
            a += np.random.default_rng(3).normal(size=a.shape)
            a[::16, ::16] += 100
            return dict(image=a, pixel_m=7.15e-6 / size)

    _, stats = wide_camera(Preview(), first)
    assert stats["intensity"] == pytest.approx(usable)


@pytest.mark.parametrize("mode", ["STEM", "TEM_STEM", "TEM"])
def test_notebook_choice_survives_export(mode):
    from workflow_server import Drafts, Library
    from workflow_server.authoring.notebook import select_particle_mode
    from workflow_server.export.export import assemble

    lib = Drafts(Library(":memory:"), shipped=True)
    try:
        select_particle_mode(lib, mode)
        source, _ = assemble("find_particles", lib, "find_particles_reference")
        spec = lib.spec("find_particles_reference")
        assert spec["inputs"]["mode"]["choices"] == [mode]
        assert 'inputs["mode"] = "TEM_STEM"' not in source
        actions = [n.get("act") for n in spec["nodes"].values()]
        assert ("acquire.tem_particles" in actions) == (mode == "TEM")
        assert ("acquire.scan" in actions) == (mode != "TEM")
    finally:
        lib.close()


def test_unrelated_camera_and_scan_rejected():
    from workflow_server.core.particle_survey import align_survey

    rng = np.random.default_rng(71)
    with pytest.raises(ValueError, match="Unreliable TEM/STEM"):
        align_survey(rng.normal(size=(256, 256)), rng.normal(size=(512, 512)), 2e-9, 2e-9)


def test_four_input_wrapper_preserves_choice():
    from workflow_server import Drafts, Library
    from workflow_server.authoring.notebook import select_particle_mode
    from workflow_server.export.export import assemble

    lib = Drafts(Library(":memory:"), shipped=True)
    try:
        select_particle_mode(lib, "TEM")
        keys = ["smallest_m", "largest_m", "aspect_low", "aspect_high"]
        inner = lib.spec("find_particles_reference")
        lib.create(
            dict(
                name="agent_find_particles",
                description="Camera-only wrapper",
                inputs={k: inner["inputs"][k] for k in keys},
                nodes={
                    "measure": {
                        "workflow": "find_particles_reference",
                        "with": {k: "{inputs." + k + "}" for k in keys},
                    }
                },
                edges=[["start", "measure"], ["measure", "end"]],
                outputs={"found": "{measure.found}", "count": "{measure.count}"},
            ),
            "",
        )
        source, _ = assemble("find_particles", lib, "agent_find_particles")
        assert 'inputs["mode"] = "TEM_STEM"' not in source
        assert '"act": "acquire.tem_particles"' in source
    finally:
        lib.close()
