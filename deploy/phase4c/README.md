# Phase 4C Oracle Cloud staging package

These are local deployment templates. The existing Oracle host can be reused after authorization and after validating its remaining capacity and market-data retention rights. Use a separate Linux service account and directories for this workload. Keep the personal agent in its existing service and directories.

## Layout

- Place a checkout of the source and policy under /srv/alpha-engine-phase4c/code. Use Python 3.12 and build its virtual environment with requirements-tested.txt, then install the local package without resolving additional dependencies.
- Place settings.yaml at /srv/alpha-engine-phase4c/settings.yaml. Keep the locally built seed under /srv/alpha-engine-phase4c/operational. The application needs write access only to the operational directory.
- Give the service account read access to /etc/alpha-engine-phase4c/credentials. Store owner-only SEC_USER_AGENT, ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in the environment file and quote the SEC value in systemd syntax. Do not copy the workstation .env. No trading, brokerage, OCI API or LLM credential is needed.
- Validate the systemd unit and timer against the host version. The timer is New York time with DST and a missed-run trigger. The job checks XNYS sessions and records late trading-day starts as collection-only. Configure no inbound network service. The existing service account has no reason to share the data directory.

## Operational scope

The seed carries live filings, dispositions, source receipts, the discovery and retry queue, stable issue references, up to 60 predictor-only market sessions for each enrolled issue and IWM, and the separate observation register. It excludes all historical ownership archives, fundamentals and prior model artifacts. Issuer behavior under the frozen A rule would require three completed calendar years of individually attributable, admissible P/S observations by issuer and owner, with original availability and correction evidence. There is no verified behavior seed today. The operational screen can run without that history. Keep the hypotheses deferred as recorded in the Phase 4A protocol.

Allow one shared CPU, 2 GiB of job RAM and 5 GiB of available job disk for runtime, spill, evidence and one local backup. These are initial estimates. The low-resource template allows 768 MiB of DuckDB buffers, one thread and at most 1.5 GiB of spill. Count existing host workloads against available capacity. Use the existing persistent volume. Check actual free capacity before copying. Avoid paid volume growth or a new instance. Current Oracle allowances vary by tenancy and region. [Oracle Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

## Recovery and logs

The service prints JSON to its own journal unit and archives JSON and Markdown under operational/reports. Inspect the journal and compare the ten-session report against the source receipts, fresh queue, stale inputs and actual decision timestamps. An interrupted run may leave an unreferenced digest-addressed payload or an unfinished source receipt. The next serialized invocation can fetch a missing original and keep prior discovery timestamps. No action is taken on a past opening. Use the separate backfill command after the morning cutoff. Pause on SEC throttling, a provider stop or storage exhaustion.

For backups, stop the timer and wait for the service and any manual writer to finish. Save both operational DuckDB files, source and identity evidence, the issue registry and the seed manifest as one private snapshot. Keep protected configuration and credentials separately. Restore to a new directory and validate with the monitor before switching paths. Never discard the only evidence attached to existing decisions or reviews. Account for backups within the existing volume policy.
