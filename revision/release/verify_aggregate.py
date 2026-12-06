"""Verify candidate aggregate distribution; never performs fitting. Requires pandas and numpy."""
from pathlib import Path
import json, hashlib, argparse
from pathlib import PurePosixPath
if not __debug__:
    raise SystemExit("Refusing optimized Python: assertions must be enabled")
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--strict",action="store_true",help="Reject all unlisted files, including generated figures")
args=ap.parse_args()
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
M=json.loads((ROOT/'release/manifest_sha256.json').read_text())
assert isinstance(M,dict) and M, "Missing manifest entries"
for p,h in M.items():
    q=PurePosixPath(p)
    assert not q.is_absolute() and '..' not in q.parts and '\\' not in p, p
    f=ROOT/p
    assert f.is_file() and not f.is_symlink(), p
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,p
assert not any(f.is_symlink() for f in ROOT.rglob('*')), "Symlink present"
actual={f.relative_to(ROOT).as_posix() for f in ROOT.rglob('*') if f.is_file()}
expected=set(M)|{'release/manifest_sha256.json'}
assert expected<=actual, "Missing files"
allowed=set() if args.strict else {f'publication/supplement/figure_source/figures/{name}.{ext}' for name in ['F1_incremental','F2_subsets','F3_sufficiency','F4_threshold_errors'] for ext in ['pdf','png']}
assert not (actual-expected-allowed), f'Unexpected files: {sorted(actual-expected-allowed)}'
index=pd.read_csv(ROOT/'publication/supplement/aggregate_table_index.csv')
assert len(index)==31 and index.table_id.is_unique and index.path.is_unique
for row in index.itertuples():
    f=ROOT/'publication/supplement'/row.path
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256 and len(pd.read_csv(f))==row.rows,row.table_id
assert set(index.path)=={f'tables/{p.name}' for p in (ROOT/'publication/supplement/tables').glob('*.csv')}
# Plotting inputs must reconcile with the published numerical tables.
for src,dst in [('S02_all_paired_contrasts','C3_paired_contrasts'),('T02_fixed_subsets','C1_fixed_subsets'),('T05_sufficiency','C4_sufficiency'),('T08_error_strata','E5_error_profiles_mean')]:
    f=ROOT/'publication/supplement/figure_source/tables'/(src+'.csv')
    g=ROOT/'publication/supplement/tables'/(dst+'.csv')
    pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(g))
T=ROOT/'publication/supplement/tables'
read=lambda n:pd.read_csv(T/(n+'.csv'))
s=read('C1_fixed_subsets'); assert len(s)==31 and s.has_position.sum()==16 and s['mask'].nunique()==31
c=read('C3_paired_contrasts'); assert len(c)==168 and c.contrast.nunique()==56
m=read('C6_metrics_by_repeat'); assert len(m)==358 and np.max(abs(m.ba-(m.sensitivity+m.specificity)/2))<1e-12
q=read('C4_sufficiency'); assert q.sufficiency.value_counts().to_dict()=={'WITHIN_CANDIDATE_TOLERANCES_CONDITIONAL':16,'INCONCLUSIVE':2}
for r in q.itertuples():
    if r.sufficiency.startswith('WITHIN'): assert r.ba<=r.BA_margin and r.sensitivity<=r.sensitivity_margin and r.specificity<=r.specificity_margin
assert len(read('D7_A01_training_diagnostics'))==500
assert len(read('D5_A01_metrics_by_repeat'))==30 and len(read('D6_A01_paired_contrasts'))==12
assert not read('E5_error_profiles_mean').kind.eq('group').any() and not read('E6_error_profiles_by_repeat').kind.eq('group').any()
r=read('F2_runtime_by_fit'); assert len(r)==45 and r.label_disagreements.sum()==0 and r.n_test.sum()==16767
print(f'PASS {len(M)} fingerprints; aggregate invariants; no training or checkpoint replay')
