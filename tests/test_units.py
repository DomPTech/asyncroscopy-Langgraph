import pytest

from workflow_server.library.units import fill


@pytest.mark.parametrize(
    "text, want",
    [
        ("Locate particles between 20 and 60 nm across.", {"smallest_m": 2e-8, "largest_m": 6e-8}),
        (
            "Count particles over 3 um x 1 um around stage (5 um, -2 um).",
            {"x_m": 5e-6, "y_m": -2e-6, "width_m": 3e-6, "height_m": 1e-6},
        ),
        ("Build a tiled overview 3 mm by 2 mm.", {"width_m": 3e-3, "height_m": 2e-3}),
        ("Park the beam at (0.5 micrometres, 0.25 micrometres).", {"x_m": 5e-7, "y_m": 2.5e-7}),
        ("X-ray spectrum at y = 2e-6 m, x = 7e-6 m.", {"x_m": 7e-6, "y_m": 2e-6}),
    ],
)
def test_lengths_in_a_request_land_in_metres(text, want):
    assert fill(text, list(want)) == pytest.approx(want, rel=1e-9, abs=1e-15)
