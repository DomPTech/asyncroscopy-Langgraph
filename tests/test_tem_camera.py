import numpy as np
import pytest
from scipy import ndimage

from workflow_server.core.particle_survey import align_survey
from workflow_server.core.tem_camera import camera_map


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


def test_tem_survey_recovers_rotation_and_centre_and_rejects_unrelated_images():
    rng = np.random.default_rng(76)
    scan = np.zeros((512, 512))
    scan[tuple(rng.integers(0, 512, (2, 360)))] = 1
    scan = ndimage.gaussian_filter(scan, 2)
    camera = -np.rot90(scan[104:360, 145:401])
    quality, angle, shift = align_survey(camera, scan, 2e-9, 2e-9)
    assert quality >= 10 and angle == pytest.approx(-90, abs=0.5)
    assert shift == pytest.approx([-34e-9, -48e-9], abs=2e-9)
    with pytest.raises(ValueError, match="Unreliable TEM/STEM"):
        align_survey(rng.normal(size=(256, 256)), rng.normal(size=(512, 512)), 2e-9, 2e-9)


def test_four_input_wrapper_preserves_the_tem_choice():
    from workflow_server import Drafts, Library
    from workflow_server.authoring.notebook import select_particle_mode
    from workflow_server.export.export import assemble

    lib = Drafts(Library(":memory:"), shipped=True)
    try:
        select_particle_mode(lib, "TEM")
        keys = ["smallest_m", "largest_m", "aspect_low", "aspect_high"]
        inner = lib.spec("find_particles_reference")
        assert inner["inputs"]["mode"]["choices"] == ["TEM"]
        lib.create(
            dict(
                name="agent_find_particles",
                description="Camera-only wrapper",
                inputs={k: inner["inputs"][k] for k in keys},
                nodes={
                    "measure": {"workflow": "find_particles_reference", "with": {k: "{inputs." + k + "}" for k in keys}}
                },
                edges=[["start", "measure"], ["measure", "end"]],
                outputs={"found": "{measure.found}", "count": "{measure.count}"},
            ),
            "",
        )
        source, _ = assemble("find_particles", lib, "agent_find_particles")
        assert 'inputs["mode"] = "TEM_STEM"' not in source
        assert "NodeKind.ACT, 'acquire.tem_particles'" in source
    finally:
        lib.close()
