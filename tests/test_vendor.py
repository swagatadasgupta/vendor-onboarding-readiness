import unittest
from datetime import date
from fastapi.testclient import TestClient
from app import app
from engine import Readiness
from evaluate import evaluate
from pinecone_store import PineconeStore

class ReadinessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=Readiness()
    def review(self,id,day):
        return self.r.compare(id,date.fromisoformat(day),'Can we go live with this vendor?')['graph']
    def test_future_evidence_not_retrieved(self):
        x=self.review('V-101','2026-12-16')
        self.assertEqual(x['status'],'needs_evidence')
        self.assertFalse(any('2026-12-19' in id for id in x['retrieved']))
        self.assertEqual(x['checks'][1]['owner'],'Privacy Office')
    def test_after_record(self):
        self.assertEqual(self.review('V-101','2026-12-20')['status'],'ready_for_final_review')
    def test_fail_is_blocked(self):
        self.assertEqual(self.review('V-103','2026-12-16')['status'],'blocked')
    def test_expiry_exclusive(self):
        self.assertEqual(self.review('V-105','2026-12-14')['status'],'ready_for_final_review')
        self.assertEqual(self.review('V-105','2026-12-15')['status'],'needs_evidence')
    def test_incomplete_intake(self):
        self.assertEqual(self.review('V-106','2026-12-16')['status'],'insufficient_evidence')
    def test_scope_and_budget(self):
        day=date(2026,12,16);x=self.r.compare('V-101',day,'Can we proceed?')
        for a in ('graph','vector'):
            ids=x[a]['retrieved']
            self.assertLessEqual(len(ids),8)
            self.assertTrue(all(self.r.allowed(i,'V-101',day) for i in ids))
            self.assertTrue(all(c in ids for k in x[a]['checks'] for c in k['citations']))
        self.assertGreaterEqual(len(self.r.nodes),20)
    def test_dataset(self):
        results=evaluate()
        self.assertEqual(results['count'],10)
        self.assertEqual(results['scores']['graph']['case_exact'],10)
    def test_http(self):
        client=TestClient(app)
        self.assertIn('Check readiness',client.get('/').text)
        self.assertEqual(client.get('/vendors').status_code,200)
        response=client.post('/review',json=dict(vendor='V-101',as_of='2026-12-16'))
        self.assertEqual(response.json()['graph']['status'],'needs_evidence')
        self.assertEqual(client.post('/review',json=dict(vendor='V-999',as_of='2026-12-16')).status_code,404)
    def test_pinecone_protocol(self):
        class Mock:
            def upsert(self,**kw):
                assert kw['namespace'].startswith('vor-')
                assert all(len(v['values'])==256 and 'text' not in v['metadata'] for v in kw['vectors'])
                return {'upserted_count':len(kw['vectors'])}
            def query(self,**kw):
                assert kw['filter']['$and'][0]['valid_from']['$lte']==date(2026,12,16).toordinal()
                assert kw['filter']['$and'][1]['valid_to']['$gt']==date(2026,12,16).toordinal()
                return {'matches':[{'id':'intake-V-101','score':1.0}]}
        s=PineconeStore(Mock(),self.r.namespace)
        self.assertEqual(s.seed(self.r.ids,self.r.docs,self.r.vectors),37)
        self.assertEqual(s.query(self.r.vectors[0],date(2026,12,16),8),['intake-V-101'])
if __name__=='__main__':
    unittest.main()
