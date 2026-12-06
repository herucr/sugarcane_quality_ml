"""Optional local synthetic-only backend check (no access to real data)."""
from lab import *
from test_lab import synthetic
import traceback

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('deep_smoke_report.json'));a=ap.parse_args();req(not a.out.exists(),'Output already exists')
    d,_,_=synthetic();tr=d[d.Group_ID_safe<25];te=d[d.Group_ID_safe>=25];X,y,g=arrays(tr,F,15,'Group_ID_safe');Xte=te[list(F)].to_numpy(float);report={'synthetic_only':True,'versions':versions(),'code':codehashes(),'backends':{}}
    for name in ['DCN','TabNet']:
        try:
            c=grids(name)[0];m=fit_model(name,c,F,X,y,g);p=m.predict_proba(Xte)[:,1];m2=fit_model(name,c,F,X,y,g);q=m2.predict_proba(Xte)[:,1];req(np.isfinite(p).all() and len(p)==len(te) and np.all((p>=0)&(p<=1)),'Invalid probabilities');np.testing.assert_allclose(p,q,atol=1e-6,rtol=1e-5);report['backends'][name]={'status':'PASS','config':c,'max_abs_seed_repeat_difference':float(np.max(abs(p-q))),'synthetic_test_n':len(te)}
        except Exception:report['backends'][name]={'status':'HOLD','error':traceback.format_exc()}
    dump(a.out,report);print(json.dumps(report,indent=2));return 0 if all(x['status']=='PASS' for x in report['backends'].values()) else 1
if __name__=='__main__':raise SystemExit(main())
