"""Each retry of the coarse search lowers the magnification."""

import numpy as np
import pytest
from test_optics_workflows import OpticsScope

from workflow_server.library.library import Drafts, Library


def test_each_retry_lowers_the_magnification():
    shelf = Drafts(Library(":memory:", seed=False), shipped=True)
    scope = OpticsScope()
    scope.spots = np.empty((0, 2))
    scope.state["optics.intensity"]["intensity"] = 0.65
    shelf.workflow("tem_autofocus_two_axes").run(scope)
    shelf.close()
    tries = [
        c["args"]["magnification"]
        for c in scope.calls
        if c["role"] == "optics.magnification" and c["how"] == "act"
    ][:3]
    assert tries == pytest.approx([46000, 23000, 46000 / 3])
