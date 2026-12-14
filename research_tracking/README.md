# Workbench MLflow pilot
This optional adapter accepts one explicitly prepared, non-sensitive JSON summary per experiment. It does not import owner conversations, raw datasets, checkpoints, or production state. All twelve tracks and Workbench have distinct experiment names.

Install in an isolated Python 3.11 environment:
    python -m pip install 'mlflow>=3.7,<4'

Example schema (synthetic only):
    {"track":"genesis-eden","version":"V1","commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","benchmark_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","seed":42,"metrics":{"accuracy":0.75}}

    python research_tracking/track.py summary.json --directory /private/local/research-tracking
    mlflow server --host 127.0.0.1 --backend-store-uri sqlite:////private/local/research-tracking/mlflow.db

Use a persistent private directory, not a public repository or shared artifact. Review all metric names and values before logging. The schema blocks free-text fields, but does not guarantee anonymization. Use actual commit and benchmark hashes; compare only matching benchmark versions, units and seeds. The adapter does not validate provenance or deduplicate runs. Keep a separate durable backup of the database and existing checkpoints. Never expose the server to the internet without authenticated access.

Pilot is deliberately serial and local. GitHub Actions runners are ephemeral: the smoke test database is temporary and synthetic. Cross-run persistence, mapping real result formats, dependency locking, and regression gates are subsequent steps; no automation or production changes are included.

References: https://mlflow.org/docs/latest/tracking/ and https://mlflow.org/docs/latest/tracking/backend-stores/
