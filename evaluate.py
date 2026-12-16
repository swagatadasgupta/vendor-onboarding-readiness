"""Same ten labeled cases and eight-section evidence budget for both arms."""
from argparse import ArgumentParser
from datetime import date
import json
from pathlib import Path
from engine import Readiness, load

def evaluate(backend='local'):
    r=Readiness(backend)
    rows=[]
    for case,day,q,status,checks in load('eval_cases.json'):
        result=r.compare(case,date.fromisoformat(day),q)
        row=dict(vendor=case,as_of=day,question=q,expected_status=status,expected_checks=checks)
        for mode in ('vector','graph'):
            a=result[mode];states=[c['state'] for c in a['checks']]
            row[mode]=dict(status=a['status'],checks=states,status_correct=a['status']==status,
                           exact=a['status']==status and states==checks,evidence=a['retrieved'])
        if q=='Can this vendor move forward with the pilot?':
            assert len(result['vector']['retrieved'])<=8 and len(result['graph']['retrieved'])<=8
        rows.append(row)
    return dict(backend=backend,count=len(rows),
        scores={m:{'status_exact':sum(x[m]['status_correct'] for x in rows),'case_exact':sum(x[m]['exact'] for x in rows)} for m in ('vector','graph')},
        cases=rows)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--pinecone',action='store_true');a=p.parse_args()
    try:
        backend='pinecone' if a.pinecone else 'local';out=evaluate(backend)
        path=Path(__file__).parent/'data'/f'eval_results_{backend}.json'
        path.write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
    except Exception:
        raise SystemExit('Evaluation could not complete. Check mode, index setup, and connectivity without sharing credentials.') from None
