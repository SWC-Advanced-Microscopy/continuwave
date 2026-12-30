"""Fixtures for the unit and the integration tests."""

import pytest


@pytest.fixture
def raycrafter_window(tmp_path):
    """RayCrafter's own link, as its window runs it, around a design without a window."""
    pytest.importorskip("raycrafter")
    from raycrafter.control.link import LinkServer
    from raycrafter.control.tools import DesignTools
    from raycrafter.core.model import OpticalModel

    tools = DesignTools(OpticalModel(empty=True))
    endpoint = tmp_path / "link.json"
    server = LinkServer(lambda name, arguments: getattr(tools, name)(**arguments), endpoint)
    server.start()
    yield tools, endpoint
    server.stop()
