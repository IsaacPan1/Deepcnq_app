"""Tests for the Google Cloud Workstations link printed at startup.

Cloud Workstations sets WEB_HOST to the workstation's hostname and serves each
port at https://<port>-<WEB_HOST>/. `server.workstation_url` builds that link;
off a workstation (no WEB_HOST) it returns None and nothing extra is printed.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from server import workstation_url  # noqa: E402

HOST = "my-ws.cluster-abc123.cloudworkstations.dev"


def test_builds_port_prefixed_link():
    assert workstation_url(8000, {"WEB_HOST": HOST}) == f"https://8000-{HOST}/"


def test_uses_the_chosen_port():
    assert workstation_url(8001, {"WEB_HOST": HOST}) == f"https://8001-{HOST}/"


def test_tolerates_scheme_slash_and_existing_port_prefix():
    assert (workstation_url(8000, {"WEB_HOST": f"https://80-{HOST}/"})
            == f"https://8000-{HOST}/")


def test_none_off_workstation():
    assert workstation_url(8000, {}) is None
    assert workstation_url(8000, {"WEB_HOST": "   "}) is None
