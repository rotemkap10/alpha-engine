# Phase 6C · Oracle deployment assessment and staging plan

Phase 6C prepared the architecture and rehearsed local synchronization. The existing OCI instance's address, authorized SSH target, actual shape, spare resources, personal-agent usage, backups, and billing eligibility were unavailable. There was no remote login, service change, data transfer or deployment. Keep the workstation LaunchAgent active through acceptance of any future authorized replacement.

## Read-only host and tenancy diagnostics

Run these under the existing authorized host login. Enter the known SSH alias or user and hostname. The personal service name is optional and can be set to the existing system unit. These commands exclude process arguments, credential files and service environment values.

```sh
export ALPHA_ORACLE_HOST='your-existing-ssh-alias'
ssh -o BatchMode=yes -o ConnectTimeout=5 "$ALPHA_ORACLE_HOST" 'bash -s' <<'HOST'
printf 'Kernel and architecture\n'; uname -srm
printf '\nCPU\n'; nproc; lscpu | sed -n '1,18p'; uptime
printf '\nMemory, swap, pressure\n'; free -h; swapon --show; vmstat 1 5
for signal in cpu memory io; do [ ! -r "/proc/pressure/$signal" ] || cat "/proc/pressure/$signal"; done
printf '\nFilesystems and devices\n'; df -hT; lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS / /srv /var/lib 2>/dev/null || true
printf '\nCurrent resource consumers\n'; ps -e -o pid,comm,pcpu,rss --sort=-rss | head -20
printf '\nCurrent scheduling and log capacity\n'; systemctl list-timers --all --no-pager; systemctl --user list-timers --all --no-pager 2>/dev/null || true
systemctl list-units --type=service --state=running --no-pager; journalctl --disk-usage
HOST
```

For the already identified agent unit, use `ssh "$ALPHA_ORACLE_HOST" systemctl show EXISTING_AGENT.service -p MainPID -p MemoryCurrent -p MemoryPeak -p CPUUsageNSec -p TasksCurrent -p ControlGroup`. For a user unit, add `--user` after `systemctl`. Repeat during the agent's busiest normal period and during a future trial batch. On OCI Console, read Instance details for shape, OCPU and memory, Boot/Block Volumes for attachment and free-tier tags, Block Volume Backups for existing restore points, and Tenancy Limits, Quotas and Usage and Cost Analysis for remaining no-cost headroom. The current Oracle documentation describes 1,500 OCPU-hours and 9,000 GB-hours per month for Always Free A1, 200 GB combined eligible block and boot storage in the home region, up to five eligible volume backups, a 1 GB E2.1.Micro and idle-instance reclamation. These are published allowances, not measurements of this existing host. [Oracle Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

## Explicit Alpaca clearance

Request written confirmation for the specific Paper Only Basic account before sending or storing provider data on OCI. The user previously reported local historical SIP collection and retention permission. Paper Trading documentation describes IEX entitlement for Paper Only, while the market-data FAQ describes delayed historical SIP query access and the local account technically returned SIP. Ask Alpaca to reconcile these for the account. API success establishes technical access. [Paper Trading documentation](https://docs.alpaca.markets/us/docs/paper-trading) · [Market Data FAQ](https://docs.alpaca.markets/us/docs/market-data-faq) · [Alpaca terms and exchange agreements index](https://alpaca.markets/disclosures)

Suggested support inquiry for the user to send through their account:

> Please confirm that my Paper Only Basic account may use delayed historical consolidated SIP for automated, personal non-display research at no additional charge. May I collect approximately 3,000 US equities plus SPY and IWM at daily frequency on one private OCI VM in [actual OCI region and country], and keep the original response data, OHLCV, actions, and auction evidence there, including encrypted backups? May I keep the rolling predictor store and longer-lived immutable observations, sync my own raw or derived batches to my Mac over SSH, and retain these archives if access ends? I am the only user and there is no external distribution, trading, or commercial use. Please identify any applicable license, retention duration, exchange declaration, plan, non-display or hosted-use restriction and fee.

Supply no API secret. If written permission excludes hosted SIP or adds a recurring fee, keep market collection local. Public SEC access and reuse have separate rules and fair-access limits. [Alpaca support](https://alpaca.markets/contact) · [SEC developer and fair access policy](https://www.sec.gov/about/developer-resources)

## Minimal operating layout

Use the existing volume and a separate `alpha-engine` Linux UID following approval. Use `/srv/alpha-engine/{code,venv}` for pinned Python 3.12 and project code, `/var/lib/alpha-engine/{processed,event_intelligence,raw,outbox}` for persistent state, and `/etc/alpha-engine/credentials` for an owner-only service environment. Keep the existing personal service and directories separate. Use the tested dependency versions and privately provision only the SEC contact and Alpaca data credential after approval. Run batch jobs without a listening service. Keep the existing clock policies and service locks. Record missed runs as collection-only, with original and observed clocks separate.

- The local Phase 4C seed is a restore point for the small Form 4 ledger. The later measured seed is 16.06 MB and includes 118 AAPL/IWM predictor records, not full OHLCV or SPY. It excludes the historical insider archive and all historical fundamental data. A current authorized cloud seed must include the operational ledger and source provenance, cohort manifest and current date-stamped universe, all 3,002 issue/benchmark mappings with identifier bounds, quarantine and action flags, and up to 253 prior session rows per issue. Use the existing operational DuckDB schema with scoped inserts in a scratch staging database. Copy raw evidence only under the licensed retention scope and preserve source URL, SHA, country/region and retrieved clocks. Keep the 253-session query window distinct from the retained immutable outbox. The ten-year database stays local.
- **253 sessions** cover the longest nonrecursive selected window and 252/21 momentum denominator with an anchor. SPY and IWM have the same warm-up. There are 759,506 potential issue-session rows, 738,093 in the authoritative window and 3,002 additional in the live sidecar at this audit, for 741,095 before per-name gates. This existing sample verified a 12.09 MB ZSTD-3 predictor slice before auxiliaries. Use the current database interface for day-to-day reads in bounded issue batches. An export is a feasible interchange format, not a requirement to change the database engine. Retain exact decision-day snapshots even after a state change.
- The Form 4 operational screen uses **60 previous sessions** with positive-volume price evidence for each separately approved issue plus IWM. Carry watched issue approvals, SEC source receipts, archive/source identities, prior issuer evidence, and original/amendment lineage. A strict historical behavioral classification needs **three complete prior calendar years** of admissible owner/issuer P and S transactions with original dated availability. The 2026 calendar therefore requires 2023–2025 and January 1-anchored classifications. The existing seed does not meet this gate. The operational Shadow screen can still run with that arm deferred. Follow-ups require persistence through 60 exchange sessions plus maturity for momentum and up to 90 sessions plus the review/censor grace for Form 4.
- Initially keep Form 4 and 4/A discovery and deterministic ownership parsing, manual review, and observation tracking. The original jobs currently do not refresh quarterly statements or textual financial features. A later SEC periodic-filings lane can reuse the official index and accession cache and fetch approved 10-K/Q targets only. Keep that separate from live Form 4 and from experimental historical text. Add no blind investor feed, broad XBRL archive, or unattended LLM.

| Resource | Planning gate on existing host |
| --- | --- |
| Memory | At least 2 GiB additional normally available while the agent is busy. Start each Alpha unit with `MemoryHigh=1G`, `MemoryMax=1536M`, `TasksMax=32`, and a single DuckDB/Arrow/BLAS thread. DuckDB 768 MiB and no more than 1 GiB spill. Cap total concurrent Alpha workers at one. The measured local run was 528 MB market and 830 MB at the high end of the live SEC controls. Verify Linux RSS and agent headroom before service cutover. |
| CPU | Borrow at most one logical core with `CPUWeight=25`, `Nice=10` and initial `CPUQuota=60%`. `IOWeight=25` where cgroups support it. Use `RuntimeMaxSec=15min` and sequential jobs. Measure actual longest run on host. Accept only if timing stays ahead of its decision cutoff without impacting the agent. |
| Disk | 5 GiB existing free space as an initial operating gate, including a compatible venv, curated seed and first-year spool, up to 1 GiB spill, diagnostics and an approved restore point. Require extra headroom for anticipated Mac offline intervals. Alert below 2 GiB spare and stop new capture before saturation while preserving published observations. The Mac environment alone is 498 MB. No new OCI resource or optional billable backup is assumed. |
| Network and growth | The measured inputs were 0.34 MB market plus 1.28 MB on a bounded SEC holiday control. Estimate about 1.6 MB per trading day with that mix, plus action-auction, retry and manifest overhead, or 0.41 GB/year of inbound bodies using 252 sessions. Plan 0.25–0.65 GB/year for persisted research operation until a real month sizes SEC, action, outcomes and log variability. A month offline should therefore require one ordinary sync of roughly 20–55 MB including optional archive bytes on request. |

Use 07:30 market, 08:30 Shadow, 09:30 first-session-of-month, and 17:00 collection-only recovery slots in `America/New_York`. Use systemd `OnCalendar` with testing under `systemd-analyze calendar`. On outage, use the bounded reconciliation lane. A persistent timer firing late supplies only current eligible clocks or late collection, never an earlier decision. Use a single shared `flock` for all unit invocations. Keep separate capped Alpha logs and daily receipts. Make backup/checksum reads against quiescent operational snapshots or committed manifests. Test restoration to a separate existing directory before any switch. Do not delete unsynced batches or rely on a sole free instance as the only backup. Check OCI cost reports and remaining capacity before using any volume backup allowance. [Existing local staging templates](../phase4c/README.md)

## Incremental synchronization

The local implementation separates the producer's operational files from a sequenced `outbox` of immutable manifests. Each manifest has a schema version, actual publication time, market session, sequence, previous SHA-256 and relative paths, content hashes and byte sizes. A required market/decision file is immutable at its canonical path; differing bytes trigger reconciliation. Revisions to raw or normalized data need distinct immutable vintage records and a reference to what they supersede. Normalize future SEC/insider rows using the existing ledger's stable `(source_id, accession, row)` keys. Ship versioned Parquet/JSONL batches plus exact source references. The current local rehearsal verifies file/partition identity. Exporting SEC tables from a running remote service and semantic reconciliation of provider revisions still require approval and integration tests.

On demand over an already authorized SSH connection, download new manifests to an isolated Mac staging directory. Verify sequence, hashes and local acknowledgments, then use the `missing` list as the allow-list for rsync or SFTP from a read-only share. Never use `--delete`. Keep any interrupted download in staging, compare sizes and SHAs, and retry only missing or invalid staged bytes. `pull` installs each checked file atomically and acknowledges manifests only after all required files are present. Workspace application readers must resolve only acknowledged manifests and ignore unacknowledged staged paths. A single file writer lock protects each durable destination. Segregate `data/operational_sync` from the live Mac collector and historical DuckDB. Contents are queryable in DuckDB as a separate operational overlay. Keep discovered source, received, published and imported clocks distinct. Queue deletion on the server requires a separately authorized verified durable copy or the approved archive policy. The Mac can be offline while the server retains the unacknowledged outbox.

The user can choose specific originals with `--original`, using the relative digest path. Default sync downloads only normalized and frozen decision/source-pointer data. A local study that needs exact raw evidence requests only its referenced digests. The data necessary for historical ML remains the authoritative DuckDB, frozen feature/prediction matrices and protocols, prior SEC originals and financial archive receipts, dated identity/action evidence and all historical observation or censor manifests. There is no recurring transfer of a whole DuckDB file. [Local sync implementation](../../scripts/sync_operations.py) · [Actual local rehearsal](../../data/reports/phase6c/sync_rehearsal.json)

After the host, transport and paths are approved, the Mac can dry-run the scoped pull before transferring any observations. The example requires an existing read-only SSH alias and `jq`. It stages transport separately from verified durable observations.

```sh
mkdir -p data/operational_staging/{outbox,objects} data/operational_sync
rsync -rt --include='*.json' --exclude='*' \
  "$ALPHA_ORACLE_HOST:/var/lib/alpha-engine/outbox/" data/operational_staging/outbox/
.venv/bin/python scripts/sync_operations.py pull --dry-run \
  --source data/operational_staging/objects --outbox data/operational_staging/outbox \
  --destination data/operational_sync > data/operational_staging/plan.json
jq -r '.missing[]' data/operational_staging/plan.json > data/operational_staging/files.txt
rsync -rtc --partial --files-from=data/operational_staging/files.txt \
  "$ALPHA_ORACLE_HOST:/var/lib/alpha-engine/export/" data/operational_staging/objects/
.venv/bin/python scripts/sync_operations.py pull \
  --source data/operational_staging/objects --outbox data/operational_staging/outbox \
  --destination data/operational_sync
```

Apply the same `--original` selection to both Python invocations for an audited raw lookup. The exchange of normalized SEC event batches will start only once the future output mount and producer schema are tested. Do not point staging or consumer paths at an active database.

## Cutover approval

Confirm existing host permissions and billing headroom, written Alpaca clearance, a verified backup/restore point, and explicit deployment approval. Run a timed shadow trial with the Mac retained as recovery and only one canonical publisher. Compare expected trading dates, remote and local source digests, decision timeliness, independently reconciled counts and the other agent's resource metrics. Ask for approval before redirecting or disabling the Mac collector. Keep the distinct historical research track closed to holdout outcomes.
