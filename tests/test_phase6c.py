from datetime import UTC, date, datetime
from pathlib import Path
import importlib.util
import json

import pytest

from alpha_engine.features.prospective_momentum import json_write, missing_sessions
from alpha_engine.insider.operation_sync import publication_root, pull

DAY = date(2026,11,25)
FIRST = "prospective_momentum/2026-11-25/daily_bars.parquet"
NEXT = "prospective_momentum/2026-11-27/daily_bars.parquet"
RAW = "prospective_momentum/payloads/"+"d"*64+".gz"


def put(root, name, payload):
    path=root/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(payload)
    return path


def test_sync_resumes_after_missing_item_and_only_pulls_optional_raw_on_request(tmp_path):
    producer=tmp_path/"producer"
    local=tmp_path/"local"
    index=tmp_path/"manifests"
    put(producer,FIRST,b"first")
    second=put(producer,NEXT,b"next")
    put(producer,RAW,b"raw")
    assert publication_root(producer,index,DAY,[FIRST,RAW])["published"]
    assert not publication_root(producer,index,DAY,[FIRST])["published"]
    publication_root(producer,index,date(2026,11,27),[NEXT])
    with pytest.raises(FileNotFoundError):
        stage=tmp_path/"incomplete_transport"
        put(stage,FIRST,b"first")
        pull(stage,index,local)
    assert not (local/".receipts").exists()
    assert (local/FIRST).read_bytes()==b"first"
    plan=pull(producer,index,local,dry_run=True)
    assert plan["missing"]==[NEXT] and plan["bytes_planned"]==4
    assert pull(producer,index,local)["copied_bytes"]==4
    assert pull(producer,index,local)["copied_bytes"]==0
    assert not (local/RAW).exists()
    assert pull(producer,index,local,originals=[RAW])["copied_bytes"]==3
    second.write_bytes(b"fork")
    with pytest.raises(ValueError,match="immutable observation changed"):
        publication_root(producer,index,DAY,[NEXT])


def test_sync_rejects_missing_manifest_local_conflicts_and_unsafe_paths(tmp_path):
    producer=tmp_path/"producer"
    local=tmp_path/"local"
    index=tmp_path/"manifests"
    put(producer,FIRST,b"first")
    put(producer,NEXT,b"next")
    with pytest.raises(ValueError,match="outside"):
        publication_root(producer,index,DAY,["../.env"])
    publication_root(producer,index,DAY,[FIRST]);publication_root(producer,index,date(2026,11,27),[NEXT])
    put(local,FIRST,b"wrong")
    with pytest.raises(ValueError,match="differs"):
        pull(producer,index,local)
    (index/"0000000001.json").rename(tmp_path/"removed.json")
    with pytest.raises(ValueError,match="sequence"):
        pull(producer,index,local)


def test_recovery_inventories_exchange_gaps_and_respects_activation(tmp_path):
    now=datetime(2026,12,1,12,30,tzinfo=UTC)
    p=tmp_path/str(DAY)
    p.mkdir()
    json_write(p/"daily_summary.json",{"bar_collection_complete":True})
    (p/"daily_bars.parquet").touch()
    assert missing_sessions(tmp_path,now)==[date(2026,11,27),date(2026,11,30)]
    with pytest.raises(ValueError,match="operational"):
        missing_sessions(tmp_path,now,since=date(2022,1,3))
    with pytest.raises(ValueError,match="completed"):
        missing_sessions(tmp_path,now,through=date(2026,12,1))
    assert not (tmp_path/"decisions").exists()


def test_late_collection_slot_is_separate_from_the_opening_decision_window():
    path=Path(__file__).resolve().parents[1]/"scripts/shadow_launchd.py"
    spec=importlib.util.spec_from_file_location("shadow_launchd",path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.dispatch_job(datetime(2026,11,27,22,0,tzinfo=UTC))=="recover"
    assert not m.eligible(datetime(2026,11,27,22,0,tzinfo=UTC))
    assert m.dispatch_job(datetime(2026,11,26,22,0,tzinfo=UTC)) is None


def test_catchup_writes_late_evidence_only_and_reuses_completed_partition(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from alpha_engine.features import prospective_momentum as p

    now=datetime(2026,12,1,17,0,tzinfo=UTC)
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):
            return now
    calls=[]
    monkeypatch.setattr(p,"datetime",Clock)
    monkeypatch.setattr(p,"resolve_targets",lambda *_:([],{}))
    def fetch(raw,work,targets,day,observed):
        calls.append(day)
        return ([{"security_id":"x","session":day,"retrieved_at":observed}],
                {"requested_groups":1,"observed_group_count":1,"network":{"requests":1}})
    monkeypatch.setattr(p,"fetch_bars",fetch)
    monkeypatch.setattr(p,"fetch_actions",lambda *a:pytest.fail("Catch-up acquired formation evidence"))
    monkeypatch.setattr(p,"snapshots",lambda *a,**k:pytest.fail("Catch-up created a feature snapshot"))
    monkeypatch.setattr(p,"parquet_write",lambda target,rows:target.touch())
    day=date(2026,11,27)
    first=p.capture_day(SimpleNamespace(data_dir=tmp_path),None,tmp_path,recover_day=day)
    assert first["collection_kind"]=="catchup" and first["observed_at"]==now and first["snapshots_written"]==0
    assert p.capture_day(SimpleNamespace(data_dir=tmp_path),None,tmp_path,recover_day=day)["already_recorded"]
    assert calls==[day] and not (tmp_path/"decisions").exists()
