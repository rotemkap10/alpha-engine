"""Append-only local evidence journal with ordered digests and a retained head."""
from datetime import UTC,datetime
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os

from alpha_engine.features.conditional_paths import save_json


def canonical(value):
    return json.dumps(value,default=str,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


class Journal:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.path=self.root/"journal.jsonl"
        self.head=self.root/"journal-head.json"

    def __enter__(self):
        self.lock=(self.root/"workflow.lock").open("a+")
        fcntl.flock(self.lock,fcntl.LOCK_EX)
        try:
            self.rows=self.verify()
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self,*exc):
        self.lock.close()

    def verify(self):
        previous=None
        rows=[]
        if self.path.exists():
            with self.path.open("rb") as f:
                for position,line in enumerate(f,1):
                    entry=json.loads(line)
                    signed={k:v for k,v in entry.items() if k!="digest"}
                    if entry["seq"]!=position or entry["previous"]!=previous or entry["digest"]!=digest(signed):
                        raise ValueError("Disclosure journal has a changed entry, sequence or digest")
                    previous=entry["digest"]
                    rows.append(entry)
        if self.head.exists():
            head=json.loads(self.head.read_text())
            seq=head["seq"]
            if seq<1 or seq>len(rows) or rows[seq-1]["digest"]!=head["digest"]:
                raise ValueError("Disclosure journal is shorter than its retained head or diverged")
        return rows

    def values(self,action=None):
        return [r["value"] for r in self.rows if action is None or r["action"]==action]

    def append(self,entries,*,before=None):
        previous=self.rows[-1]["digest"] if self.rows else None
        fresh=[]
        seen={r["key"] for r in self.rows}
        for action,key,value in entries:
            if key in seen:
                continue
            indexed=datetime.now(UTC)
            if before is not None and indexed>=before:
                raise ValueError("The journal receipt missed its prospective deadline")
            content={"seq":len(self.rows)+len(fresh)+1,"previous":previous,"indexed_at":indexed.isoformat(),
                     "key":key,"action":action,"value":json.loads(canonical(value))}
            previous=digest(content)
            fresh.append({**content,"digest":previous})
            seen.add(key)
        if not fresh:
            return 0
        with self.path.open("ab") as f:
            for entry in fresh:
                f.write(canonical(entry)+b"\n")
            f.flush(); os.fsync(f.fileno())
        self.rows.extend(fresh)
        save_json(self.head,{"seq":self.rows[-1]["seq"],"digest":self.rows[-1]["digest"]})
        return len(fresh)

    def latest_candidate(self,event_id):
        return next((r for r in reversed(self.values("candidate")) if r.get("event_id")==event_id),None)
