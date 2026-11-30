"""Persistent payload reservations for the bounded SEC collector."""
from pathlib import Path
from uuid import uuid4
import fcntl
import json
import os

TRANSFER_CEILING=220_000_000
DOCUMENT_LIMIT=9*1024**2


class TransferCeiling:
    """Charge the worst case before I/O, including parallel and interrupted responses."""

    def __init__(self, path: Path, *, ceiling=TRANSFER_CEILING, max_body=DOCUMENT_LIMIT, legacy_bytes=0):
        self.path=path
        self.ceiling=ceiling
        self.reservation=max_body+1
        self.legacy_bytes=legacy_bytes

    def _append(self, request_id, amount, *, new):
        with self.path.open("a+") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.seek(0)
            charges={}
            for line in f:
                record=json.loads(line)
                charges[record["request_id"]]=record["bytes"]
            if new and self.legacy_bytes+sum(charges.values())+amount>self.ceiling:
                return False
            if not new and (charges.get(request_id)!=self.reservation or not 0<=amount<=self.reservation):
                raise ValueError("SEC transfer settlement exceeds its durable reservation")
            f.write(json.dumps({"request_id":request_id,"bytes":amount})+"\n")
            f.flush()
            os.fsync(f.fileno())
            return True

    def reserve(self):
        request_id=uuid4().hex
        return request_id if self._append(request_id,self.reservation,new=True) else None

    def settle_success(self, request_id, received_bytes):
        if received_bytes!=self.reservation:
            self._append(request_id,received_bytes,new=False)
