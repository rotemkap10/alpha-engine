from datetime import date, datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import socket

import pytest

from alpha_engine.data.models import Security, Source
from alpha_engine.data.storage import Store

FIXTURES = Path(__file__).parent / "fixtures"
AT = datetime(2025, 1, 10, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def guard_network(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        return
    def blocked(*args, **kwargs):
        raise AssertionError("Unexpected network access in offline tests")
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path, batch_size=2) as database:
        yield database


@pytest.fixture
def security():
    return Security("fixture-security", "DEMO", "Demo Analytics Inc.", "XNAS", "fixture://securities", AT, 42,
                    "Technology", "common_stock", "listed_observed", False, "DEMO", date(2024, 1, 1))


@pytest.fixture
def market_source():
    return Source("yahoo", "fixture://chart/DEMO", AT)


@pytest.fixture
def fixture_dir():
    return FIXTURES


@pytest.fixture
def sec_archives(tmp_path):
    filings = tmp_path / "submissions.zip"
    facts = tmp_path / "companyfacts.zip"
    with ZipFile(filings, "w", ZIP_DEFLATED) as archive:
        archive.write(FIXTURES / "sec_submissions.json", "CIK0000000042.json")
        archive.write(FIXTURES / "sec_submissions_shard.json", "CIK0000000042-submissions-001.json")
    with ZipFile(facts, "w", ZIP_DEFLATED) as archive:
        archive.write(FIXTURES / "sec_facts.json", "CIK0000000042.json")
    return filings, facts
