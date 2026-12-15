"""Preserve the complete matched results, including negative outcomes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cycle_evidence import validate_snapshot, import_snapshot

root = Path(__file__).parent
rows = validate_snapshot(json.loads((root / 'cycle-v97.json').read_text()))
supp = json.loads((root / 'cycle-v97-supplement.json').read_text())
assert len(rows) == 19 and len(supp['supplemental_results']) == 3
all_rows = rows + supp['supplemental_results']
assert len(set(row['source_run'] for row in all_rows)) == len(all_rows)
for row in all_rows:
    assert row['conclusion'] == 'success'
    assert any(all(pin[k] == row[k] for k in ('source_run','commit','conclusion'))
               for pin in supp['provenance'].values())
    if row['track']=='genesis-eden':
        validate_snapshot([row if r['track']=='genesis-eden' else r for r in rows])
by = {row['track']:row['metrics'] for row in rows}
e = by['eden']
assert e['mixed_sparse_correct'] == e['sparse_present'] and not e['mixed_sparse_false_accept']
assert e['base_sparse_false_accept'] == 1233 and e['base_full_absence_brier'] < e['mixed_full_absence_brier']
g = by['genesis']
assert g['contrastive_main'] < g['retrieval_main'] and g['contrastive_shuffle'] > g['retrieval_shuffle']
b = by['genesis-eden']
assert b['recent_correct'] == 744 and b['selected_latest'] == 768 and b['false_accept'] == 0
assert by['omega']['native_phi'] < by['omega']['guarded_consensus']
assert by['kronos']['native_brier'] > by['kronos']['base_brier']
assert not by['integrated-reasoning']['confirmed'] and not supp['promotions'] and not supp['production_writes']
assert by['athena']['staging_ui_pass'] and not by['athena']['live_server_test']
assert by['ashgrove']['mark_switch_pass'] and by['enterprise-inventory']['offline_location_recount_pass']
if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        ids = import_snapshot(rows, tmp)
        assert ids == import_snapshot(rows, tmp) and len(set(ids)) == 19
        # Import the three earlier bridge comparisons under distinct record hashes.
        for extra in supp['supplemental_results']:
            partial = [extra if r['track']=='genesis-eden' else r for r in rows]
            again = import_snapshot(partial, tmp)
            assert len(set(again)-set(ids)) == 1
            assert again == import_snapshot(partial, tmp)
            ids.extend(set(again)-set(ids))
        assert len(set(ids)) == 22
        print(json.dumps(dict(protocol='mlflow-v97',tracks=19,unique_records=len(ids),idempotent=True)))
