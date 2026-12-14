# Workbench MLflow pilot
This optional adapter accepts one explicitly prepared, non-sensitive JSON summary per experiment. It does not import owner conversations, raw datasets, checkpoints, or production state. All twelve tracks and Workbench have distinct experiment names.

Install in an isolated Python 3.11 environment:
    python -m pip install 'mlflow==3.18.1'

Example schema (synthetic only):
    {"track":"genesis-eden","version":"V1","commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","benchmark_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","seed":42,"metrics":{"accuracy":0.75}}

    python research_tracking/track.py summary.json --directory /private/local/research-tracking
    mlflow server --host 127.0.0.1 --backend-store-uri sqlite:////private/local/research-tracking/mlflow.db

Use a persistent private directory, not a public repository or shared artifact. Review all metric names and values before logging. The schema blocks free-text fields, but does not guarantee anonymization. Use actual commit and benchmark hashes; compare only matching benchmark versions, units and seeds. The adapter does not validate provenance. V2 deduplicates identical normalized records in the same local store. Keep a separate durable backup of the database and existing checkpoints. Never expose the server to the internet without authenticated access.

Pilot is deliberately serial and local. GitHub Actions runners are ephemeral: the smoke test database is temporary and synthetic. A persistent local directory supports separate invocations; CI runners remain ephemeral. Full dependency locking, central storage deployment, and regression gates remain future steps; no automation or production changes are included.

References: https://mlflow.org/docs/latest/tracking/ and https://mlflow.org/docs/latest/tracking/backend-stores/

## V2
Linux/POSIX local-only pilot. Run import_report.py import --help for the exact interface.
Reviewed source formats: genesis/train_v46.py per-suite correct/total JSON (short, length, phrasing, two_objects), and experiments/relational-action-run.mjs compact JSON stdout summary (overall policy correct/total). Use the summary object, not the raw summary.json file or trace line. Supply the real source commit, experiment version, exact benchmark fingerprint, seed, phase and variant. The relational result aggregates seeds; supply the documented evaluation seed/protocol identifier, not an invented seed; if unavailable, do not import. The adapter never writes raw examples. Extra report fields are ignored; review aggregates before import.

Backup: python research_tracking/import_report.py backup --directory /private/local/research-tracking --destination /private/backup/mlflow-001.db
Backup contains only the database, not artifacts. Destination must not exist. Store outside the repo; use restricted permissions and durable disk. Identical normalized records are deduplicated for cooperating local writers; changed records create new runs. Failed runs are not reused. No cross-machine persistence is deployed.

## V3 all-track evidence bridge
cycle-v34.json preserves reviewed numerical excerpts and run IDs from the 13 completed workflows. This is a durable Git snapshot of already reported synthetic benchmark aggregates and CI counts; no raw conversations, checkpoints or data are added. Do not interpret CI status as capability accuracy. The Core V14 log labels its numerical outputs V13; the snapshot preserves that distinction. The snapshot is partial, not a full export of every metric. Source links: https://github.com/sentiencebridge/SentienceBridge/actions/runs/{source_run}.
Import: python research_tracking/cycle_evidence.py research_tracking/cycle-v34.json --directory /private/local/research-tracking
The separate ci-evidence namespace deliberately avoids fabricating a seed or benchmark fingerprint. compare() requires explicitly normalized, same-track, same-benchmark, same-seed records and declared tolerances; it is not a significance test and never promotes models automatically. No live scheduler or external store is changed.

## V4 history replay
cycle-v35.json adds reviewed Genesis V19 and Prometheus V20 evidence, plus additional V14 Neural Core metrics from the existing run. Other track rows are carried forward, not new experiments. The history test reconstructs both cycles from Git in a fresh local MLflow database and verifies deduplication (16 distinct records, including one corrected/enriched observation). These snapshots are reviewed numerical excerpts, not authoritative full benchmark exports; never use CI evidence as a model promotion gate. No production, live scheduler or remote database change.

## V5 durable cycle replay
cycle-v36.json adds reviewed completed evidence for all 12 tracks, carrying forward Workbench V34. Prometheus V21 is retained while the V22 fresh-seed run is unverified at snapshot creation. CI counts reflect the specific test suite, not readiness or comparative ability. Rebuild explicitly from immutable snapshots with: python research_tracking/replay_history.py --directory /private/local/research-tracking research_tracking/cycle-v34.json research_tracking/cycle-v35.json research_tracking/cycle-v36.json. This is a reproducible Git-backed evidence ledger; it is not a deployed remote database. No private prompts, traces, model weights or credentials are stored. All snapshots are validated before importing; each individual MLflow run is finalized separately.

## V6 four-cycle replay and digest validation
cycle-v37.json records the completed V21–V174 priority cycle and Workbench V35. Cognitive V146 initially failed because its one-group positive fixture violated the existing two-group calibration contract; the repaired run 49207123455 passed all 53 tests. Failed run 49207027367 remains available as provenance; snapshot records the repaired run. evidence_manifest.py computes a deterministic SHA-256 manifest and can verify it against an independently trusted digest map. Hashes alone do not authenticate evidence. CI checks four-cycle replay and tampering. No live ingestion or external storage.

## V7 cross-cycle provenance coverage
cycle-v38.json contains reviewed V22–V175 results and Workbench V36. coverage_history.py summarizes distinct source runs and latest reviewed evidence per track, refusing conflicting track/version/commit/conclusion labels for the same source run. Enrichment of a reviewed run's metrics remains permitted. A source identity is not a cryptographic proof or verification against GitHub. The five-cycle replay test expects 65 observations and 54 unique MLflow records. No live hourly ingestion, remote database or model promotion is enabled.

## V8 descriptive comparison and six-cycle replay
cycle-v39.json records verified V23–V176 experiments and Workbench V37. paired_metrics.py validates counts from a single reviewed observation and computes a descriptive percentage-point difference. It does not establish case-level pairing, statistical significance, or automatic promotion. Six-cycle replay expects 78 observations and 67 unique MLflow records. No remote database, scheduler change or private data.

## V9 seven-cycle replay
cycle-v40.json records V24–V177 verified runs and Workbench V38. The replay test checks 91 observations, 80 unique records, and the descriptive question-conditioned comparison. Ethos initial failed run 49209464537 remains in GitHub history; the snapshot points to the repaired run. Negative model results and abstentions are retained. No remote database or scheduler changes.

## Neural Core V21 focused evidence
neural-core-v21-reviewed.json contains only the twelve numeric summary rows from successful GitHub run 49210454637, commit 26def407023f377514ddf837e049d5d73daf61bb. The per-seed importer logs two separate MLflow runs with the experiment's protocol fingerprint and 42 metrics each. The fingerprint hashes the declared protocol, not all dataset or model bytes. The source run is recorded in the Git snapshot. Repeated scene/phrase evaluations are descriptive, not independent statistical trials. Test verifies database readback and deduplication. No scheduler, production or private data changes.

## Overnight handoff
cycle-v41.json records verified Genesis V25 (negative result; preserve V23), Neural Core V21 and Workbench V39. Ten unchanged track rows are carried forward, not new experiments. V22 audit run 49211966303 was pending when this snapshot was prepared. Genesis V25 is a metric-only run; it does not publish a new checkpoint. No remote tracking service or production change.

## V10 fresh-text audit evidence
cycle-v42.json records the completed frozen Neural Core V22 audit; the twelve other track rows are carried forward unchanged. Known-word scene/phrase evaluations: 719/720; unfamiliar words: 552/720 raw, zero accepted by the lexical guard. Repeated scene and wording evaluations are descriptive. The regression test distinguishes a new result from carried-forward rows and replays nine cycles (117 observations, 84 unique records). No production, private data, checkpoints, scheduler, or remote database changes.
