"""Local publication and pull of immutable, checksum-verified operational batches."""
from contextlib import contextmanager
from datetime import date, datetime, UTC
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import fcntl
import json
import os
import re

VERSION="alpha-engine.operational-batch.v1"
DIGEST=re.compile(r"[0-9a-f]{64}\Z")
DAY = r"\d{4}-\d{2}-\d{2}"
FILES = (
    re.compile(fr"prospective_momentum/{DAY}/(?:daily_bars\.parquet|bar_receipts\.json|daily_summary\.json|feature_snapshot\.parquet|action_evidence\.json)\Z"),
    re.compile(fr"prospective_momentum/decisions/{DAY}/(?:decision\.json|cohorts\.parquet|outcomes\.json)\Z"),
    re.compile(fr"events/{DAY}/(?:filings|owners|transactions|text_observations|discovery|followups|receipt_index)_[a-f0-9]{{16}}\.(?:parquet|jsonl\.gz)\Z"),
    re.compile(fr"reports/{DAY}/[a-z0-9_.-]+\.json\Z"),
)
PAYLOADS=re.compile(r"(?:prospective_momentum/payloads|raw/sec_insider_live|raw/phase4c_identity|raw/phase4c_market|raw/phase4d_text)/[0-9a-f]{64}\.gz\Z")
MAX_FILE=64*1024**2
MAX_ENTRIES=5000


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode()


def content(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def checked_path(root, name):
    if not isinstance(name,str) or "\\" in name or name!=PurePosixPath(name).as_posix():
        raise ValueError("Noncanonical operation path")
    if not (any(pattern.fullmatch(name) for pattern in FILES) or PAYLOADS.fullmatch(name)):
        raise ValueError("File is outside the operational synchronization scope")
    for segment in PurePosixPath(name).parts:
        root=root/segment
        if root.is_symlink():
            raise ValueError("Symlinks are outside the operational export")
    return root


@contextmanager
def exclusive(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/".sync.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def atomic(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as handle:
        staging=Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def inspect_manifest(manifest):
    try:
        count=manifest["sequence"]
        entries=manifest["files"]
        prev=manifest["previous_sha256"]
        day=date.fromisoformat(manifest["observed_session"])
        observed=datetime.fromisoformat(manifest["published_at_utc"])
        if (manifest["version"]!=VERSION or type(count) is not int or count<1 or day.isoformat()!=manifest["observed_session"]
            or observed.utcoffset()!=UTC.utcoffset(None) or (count==1 and prev is not None) or
            (count>1 and (not isinstance(prev,str) or not DIGEST.fullmatch(prev))) or not 1<=len(entries)<=MAX_ENTRIES):
            raise ValueError("Unsupported sync manifest")
        seen=set()
        for entry in entries:
            name=entry["path"]
            if (name in seen or not isinstance(entry["sha256"],str) or not DIGEST.fullmatch(entry["sha256"])
                or type(entry["bytes"]) is not int or not 0<=entry["bytes"]<=MAX_FILE
                or entry["optional"] is not bool(PAYLOADS.fullmatch(name))):
                raise ValueError("Invalid or conflicting manifest entry")
            seen.add(name)
    except (TypeError,KeyError,AttributeError) as error:
        raise ValueError("Invalid operational manifest") from error
    return manifest


def manifests(directory):
    previous=None
    result=[]
    for i,path in enumerate(sorted(directory.glob("*.json")),1):
        if path.name!=f"{i:010}.json" or path.is_symlink() or path.stat().st_size>4*1024**2:
            raise ValueError("Broken or missing operational manifest sequence")
        raw=path.read_bytes()
        payload=inspect_manifest(json.loads(raw))
        if payload["sequence"]!=i or payload["previous_sha256"]!=previous:
            raise ValueError("Manifest chain is incomplete or conflicting")
        previous=sha256(raw).hexdigest()
        result.append((path,payload,previous))
    return result


def publication_root(source, outbox, day, paths):
    if not paths:
        raise ValueError("Supply committed artifact paths")
    with exclusive(outbox):
        chain=manifests(outbox)
        known={entry["path"]:entry for _,manifest,_ in chain for entry in manifest["files"]}
        entries=[]
        for name in sorted(set(paths)):
            path=checked_path(source,name)
            if not path.is_file() or path.stat().st_size>MAX_FILE:
                raise ValueError(f"Missing or oversized committed object {name}")
            item={"path":name,"sha256":content(path),"bytes":path.stat().st_size,
                  "optional":bool(PAYLOADS.fullmatch(name))}
            if name in known and known[name]!=item:
                raise ValueError(f"Previously published immutable observation changed: {name}")
            if name not in known:
                entries.append(item)
        if not entries:
            return {"published":False,"new_files":0}
        manifest=inspect_manifest({"version":VERSION,"sequence":len(chain)+1,"observed_session":str(day),
            "published_at_utc":datetime.now(UTC).isoformat(),"previous_sha256":chain[-1][2] if chain else None,"files":entries})
        dest=outbox/f'{manifest["sequence"]:010}.json'
        atomic(dest,canonical(manifest))
        return {"published":True,"new_files":len(entries),"manifest":dest.name}


def plan(outbox, destination, wanted):
    chain=manifests(outbox)
    receipt_dir=destination/".receipts"
    if receipt_dir.is_symlink():
        raise ValueError("Local receipt directory cannot be a symlink")
    known=manifests(receipt_dir)
    if len(known)>len(chain) or any(a[2]!=b[2] for a,b in zip(known,chain)):
        raise ValueError("Remote manifest fork or missing published batches")
    required={}
    optional=set()
    all_files={}
    for path,batch,_ in chain:
        for entry in batch["files"]:
            name=entry["path"]
            target=checked_path(destination,name)
            if name in all_files and all_files[name]!=entry:
                raise ValueError(f"Conflicting immutable observation {name}")
            all_files[name]=entry
            if entry["optional"] and name not in wanted:
                optional.add(name)
                continue
            if target.exists():
                if not target.is_file() or target.stat().st_size!=entry["bytes"] or content(target)!=entry["sha256"]:
                    raise ValueError(f"Local observation differs from immutable export: {name}")
            else:
                required[name]=entry
    if wanted- all_files.keys():
        raise ValueError("Requested originals are not present in any published batch")
    return chain,known,required,len(optional)


def copy_object(source, destination, entry):
    name=entry["path"]
    src=checked_path(source,name)
    dest=checked_path(destination,name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent,delete=False) as stage:
        tmp=Path(stage.name)
        done=0
        hasher=sha256()
        try:
            with src.open("rb") as stream:
                while chunk:=stream.read(256*1024):
                    done+=len(chunk)
                    if done>entry["bytes"]:
                        raise ValueError(f"Source observation exceeds its manifest: {name}")
                    stage.write(chunk)
                    hasher.update(chunk)
            if done!=entry["bytes"] or hasher.hexdigest()!=entry["sha256"]:
                raise ValueError(f"Source observation fails checksum: {name}")
            stage.flush()
            os.fsync(stage.fileno())
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return done


def pull(source, outbox, destination, *, originals=(), dry_run=False):
    if source.resolve()==destination.resolve() or outbox.resolve()==(destination/".receipts").resolve():
        raise ValueError("Use separate producer, manifest and consumer roots")
    with exclusive(destination):
        chain,known,required,optional=plan(outbox,destination,set(originals))
        measure={"manifests":len(chain),"already_acknowledged":len(known),"optional_files_skipped":optional,
                 "missing":sorted(required),"bytes_planned":sum(x["bytes"] for x in required.values()),"copied_bytes":0}
        if not dry_run:
            for name,entry in sorted(required.items()):
                measure["copied_bytes"]+=copy_object(source,destination,entry)
            for path,_,_ in chain[len(known):]:
                atomic(destination/".receipts"/path.name,path.read_bytes())
        return measure
