"""Bounded SEC original requests with a common start-rate budget."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import batched

from alpha_engine.data.providers.transport import ProviderError


def receipts(client, attempts, may_send, *, workers):
    """Keep at most one wave in flight and return responses in the priority order."""
    def fetch(item):
        started = datetime.now(UTC)
        try:
            body,identity = client.get(item["url"])
            return started,body,identity,None
        except ProviderError as error:
            return started,None,None,error.code

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in batched(attempts,workers):
            if not may_send() or client.budget.halted:
                break
            futures = [pool.submit(fetch,item) for item,_ in group]
            for (item,lane),future in zip(group,futures):
                yield item,lane,*future.result()


def recover_originals(settings,path,*,limit=10):
    """Parse previously observed failure receipts without changing their first-seen clock."""
    from hashlib import sha256
    import gzip
    from xml.etree.ElementTree import ParseError

    from alpha_engine.insider.ledger import database,query
    from alpha_engine.insider.ownership_xml import ingest_live,parse_original

    if not 1<=limit<=20:
        raise ValueError("Choose a recovery limit between one and twenty")
    results = []
    with database(path,settings.storage) as db:
        rows = query(db,"""
            SELECT r.* FROM shadow_failed_document_receipts r WHERE NOT EXISTS (
              SELECT 1 FROM filings f WHERE f.accession=r.accession AND starts_with(f.source_id,'live:'))
            QUALIFY row_number() OVER(PARTITION BY r.accession ORDER BY r.retrieved_at)=1
            ORDER BY r.retrieved_at LIMIT ?
        """,[limit])
        for row in rows:
            digest = row["payload_sha256"]
            file = settings.data_dir/"raw/sec_insider_live"/(digest+".gz")
            with gzip.open(file,"rb") as body:
                raw = body.read(5*1024**2+1)
            if len(raw)>5*1024**2 or sha256(raw).hexdigest()!=digest:
                raise ValueError("The original failure receipt could not be verified")
            try:
                evidence = parse_original(raw,row["accession"])
            except (ParseError,ValueError):
                results.append({"accession":row["accession"],"status":"still_unresolved"})
                continue
            recovered_at = datetime.now(UTC)
            sid,_ = ingest_live(db,*evidence,sha=digest,path=file,url=row["source_url"],
                                seen=row["retrieved_at"],recovered_at=recovered_at)
            results.append({"accession":row["accession"],"status":"recovered","first_seen_at":row["retrieved_at"],
                            "parsed_at":recovered_at,"source_id":sid,"issuer_cik":evidence[0]["issuer_cik"]})
    return {"receipts":results,"additional_requests":0,"retroactive_decision_created":False,"cost_usd":0}
