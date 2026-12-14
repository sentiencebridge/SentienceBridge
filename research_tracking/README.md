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
