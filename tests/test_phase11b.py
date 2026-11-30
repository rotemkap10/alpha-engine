from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from io import BytesIO
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def research_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_transfer_ceiling_reserves_oversize_detection_and_stops_transport(tmp_path):
    from alpha_engine.config import HttpSettings
    from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
    from phase11_sec_budget import TransferCeiling

    class Response(BytesIO):
        def read(self, amount):
            requests.append(amount)
            return super().read(amount)

    class Opener:
        def open(self, request, timeout):
            return Response(b"oversized")

    requests = []
    cap = TransferCeiling(tmp_path / "cap.jsonl", ceiling=5, max_body=4)
    budget = RequestBudget(rate=10, limit=1)
    client = HttpClient("fixture", "fixture", HttpSettings(attempts=1), budget,
                        DiskCache(tmp_path, 0, budget), max_bytes=4)
    client.opener = Opener()
    assert cap.reserve()
    with pytest.raises(ProviderError, match="Response exceeded"):
        client.get("https://example.test/filing")
    assert requests == [5]
    assert budget.counters.download_bytes == 5
    assert cap.reserve() is None
    assert budget.counters.requests == 1


def test_transfer_ceiling_is_shared_by_parallel_workers_and_survives_restart(tmp_path):
    from phase11_sec_budget import DOCUMENT_LIMIT, TRANSFER_CEILING, TransferCeiling

    file = tmp_path / "transfers.jsonl"
    budget = TransferCeiling(file)
    with ThreadPoolExecutor(max_workers=6) as pool:
        accepted = [key for key in pool.map(lambda _: budget.reserve(), range(40)) if key]
    assert len(accepted) == TRANSFER_CEILING // (DOCUMENT_LIMIT + 1) == 23
    resumed = TransferCeiling(file)
    assert resumed.reserve() is None
    resumed.settle_success(accepted[0], 1_000_000)
    assert resumed.reserve()
    assert resumed.reserve() is None


def test_transfer_ceiling_accounts_for_legacy_spend_and_overrun(tmp_path):
    from phase11_sec_budget import TransferCeiling

    assert TransferCeiling(tmp_path / "legacy.jsonl", legacy_bytes=1_458_864_953).reserve() is None
    cap = TransferCeiling(tmp_path / "small.jsonl", ceiling=10, max_body=4)
    first = cap.reserve()
    with pytest.raises(ValueError, match="exceeds"):
        cap.settle_success(first, 6)
    assert cap.reserve()
    assert cap.reserve() is None


def test_disk_guard_reserves_requested_headroom(tmp_path, monkeypatch):
    from collections import namedtuple
    import phase11_data as phase

    df = namedtuple("Disk", "total used free")
    monkeypatch.setattr(phase, "ROOT", tmp_path / "reports")
    monkeypatch.setattr(phase, "RAW", tmp_path / "raw")
    monkeypatch.setattr(phase.shutil, "disk_usage", lambda _: df(0, 0, 20 * 2**30))
    assert phase.guard()[1] == 20 * 2**30
    with pytest.raises(RuntimeError, match="free-space reserve"):
        phase.guard(extra=1)


def test_dependence_power_uses_real_quarter_gaps_and_overlap():
    from phase11b_coverage import power, structure

    rows = [{"session": day, "t": t, "cik": cik, "path_status": "compatible"}
            for day, t, cik in ((date(2020, 3, 2), 10, 1), (date(2020, 3, 3), 11, 2),
                                (date(2020, 5, 3), 45, 1), (date(2021, 1, 4), 75, 3))]
    summary = structure(rows)
    assert summary["quarters"]["distinct"] == 3
    assert summary["quarters"]["largest_share"] == .5
    assert summary["max_simultaneous_cohorts"] == 2
    assert summary["repeated_focal_triggers"] == 1
    separate = power(rows, summary)["trigger_weighted_quarters_rho_0"]
    adjacent = power(rows, summary)["trigger_weighted_quarters_rho_0.5"]
    assert separate["effective_clusters"] == pytest.approx(8 / 3)
    assert adjacent["effective_clusters"] < separate["effective_clusters"]
    assert adjacent["mde_bps"]["0.025"]["0.05"] > adjacent["mde_bps"]["0.05"]["0.05"]


def test_refresh_calendar_converts_israel_dates_and_expires():
    from phase11b_refresh_schedule import NY, SLOTS, configuration, dispatch_window, readiness

    assert configuration()["StartCalendarInterval"] == [
        {"Month":12,"Day":day,"Hour":hour,"Minute":7}
        for day,hour in ((10,1),(10,9),(25,1),(25,9),(26,20),(26,23))
    ]
    assert dispatch_window(datetime(2026, 11, 27, 14, tzinfo=NY)) is None
    assert dispatch_window(datetime(2026, 12, 27, 0, tzinfo=NY)) is None
    first = SLOTS[0][1]
    assert dispatch_window(first)[0] == "nov30_release"
    assert [item["due"] for item in readiness(first)["short_interest_releases"]] == [True, False]
    assert dispatch_window(SLOTS[2][1])[2] == "short_interest"
    final = readiness(SLOTS[4][1])
    assert len(final["due_daily_dates"]) == 20
    assert final["due_daily_dates"][-1] == "2026-12-24"
    assert not final["outcome_access"]
