import socket

import pytest


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """Fail any test that tries to open a real network connection."""

    def blocked(*args, **kwargs):
        raise RuntimeError("Tests must not use the network; mock the HTTP call.")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
