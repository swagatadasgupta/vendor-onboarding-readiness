import unittest
from datetime import date
import os
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import app
from assessment_agent import AGENT_INSTRUCTIONS, AssessmentTools, AskAnswer, ask_about_assessment, validate_answer
from engine import Readiness
from evaluate import evaluate
from pinecone_store import PineconeStore


class StubAgent:
    def __init__(self, tools, responses):
        self.tools = tools
        self.responses = iter(responses)
        self.prompts = []

    def run_sync(self, prompt, deps):
        self.prompts.append(prompt)
        return SimpleNamespace(output=next(self.responses)(deps))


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

    def test_agent_tool_sequence_is_date_scoped(self):
        source='record-V-101-privacy-2026-12-19'
        after=AssessmentTools(self.r,'V-101',date(2026,12,20))
        self.assertIn(source,{item['id'] for item in after.get_assessment()['sources']})
        self.assertIn('passed and signed',after.fetch_source(source)['text'])
        before=AssessmentTools(self.r,'V-101',date(2026,12,16))
        self.assertNotIn(source,{item['id'] for item in before.get_assessment()['sources']})
        with self.assertRaises(ValueError):
            before.fetch_source(source)

    def test_agent_instructions_focus_missing_evidence(self):
        for phrase in (
            'two or three short sentences',
            'was not found as of the selected date',
            'Do not expose internal status codes',
            'recap verified checks unless asked',
            'only fetched sources that directly support the answer',
        ):
            self.assertIn(phrase, AGENT_INSTRUCTIONS)

    def test_agent_tools_are_isolated_and_citations_are_fetched(self):
        source='record-V-101-privacy-2026-12-19'
        northline=AssessmentTools(self.r,'V-103',date(2026,12,20))
        with self.assertRaises(ValueError):
            northline.fetch_source(source)
        brightpath=AssessmentTools(self.r,'V-101',date(2026,12,20))
        self.assertEqual(validate_answer(AskAnswer(answer='record claim',citations=[source]),brightpath).citations,[])
        brightpath.fetch_source(source)
        self.assertEqual(validate_answer(AskAnswer(answer='record claim',citations=[source]),brightpath).citations,[source])

    def test_agent_returns_valid_first_answer_without_correction(self):
        source='policy-privacy'
        agents=[]

        def factory(tools):
            def valid_answer(deps):
                deps.fetch_source(source)
                return AskAnswer(answer='Privacy evidence is missing.', citations=[source])

            agent=StubAgent(tools, [valid_answer])
            agents.append(agent)
            return agent

        with patch.dict(os.environ, {'OPENAI_API_KEY':'test'}, clear=True):
            result=ask_about_assessment(
                self.r, 'V-101', date(2026,12,16), 'What is missing?', agent_factory=factory)
        self.assertEqual(result['citations'][0]['id'],source)
        self.assertEqual(len(agents[0].prompts),1)

    def test_agent_corrects_unfetched_citation_once(self):
        invalid='policy-privacy'
        agents=[]

        def factory(tools):
            def first(_):
                return AskAnswer(answer='Privacy evidence is missing.', citations=[invalid])

            def corrected(deps):
                return AskAnswer(answer='The signed privacy review is missing as of this date.',
                                 citations=[deps.fetch_source(invalid)['id']])

            agent=StubAgent(tools, [first, corrected])
            agents.append(agent)
            return agent

        with patch.dict(os.environ, {'OPENAI_API_KEY':'test'}, clear=True):
            result=ask_about_assessment(
                self.r, 'V-101', date(2026,12,16), 'What is missing?', agent_factory=factory)
        self.assertEqual(result['citations'][0]['id'],invalid)
        self.assertEqual(len(agents[0].prompts),2)
        self.assertIn('Correction required', agents[0].prompts[1])

    def test_agent_failed_correction_keeps_safe_fallback(self):
        invalid='policy-privacy'
        agents=[]

        def factory(tools):
            def invalid_answer(_):
                return AskAnswer(answer='Unverified claim.', citations=[invalid])

            agent=StubAgent(tools, [invalid_answer, invalid_answer])
            agents.append(agent)
            return agent

        with patch.dict(os.environ, {'OPENAI_API_KEY':'test'}, clear=True):
            result=ask_about_assessment(
                self.r, 'V-101', date(2026,12,16), 'What is missing?', agent_factory=factory)
        self.assertEqual(result, {'answer':'I could not verify that answer from the available assessment sources.', 'citations':[]})
        self.assertEqual(len(agents[0].prompts),2)

    def test_agent_empty_correction_citations_keep_safe_fallback(self):
        invalid='policy-privacy'
        agents=[]

        def factory(tools):
            def first(_):
                return AskAnswer(answer='Unverified claim.', citations=[invalid])

            def empty_correction(_):
                return AskAnswer(answer='No citations this time.', citations=[])

            agent=StubAgent(tools, [first, empty_correction])
            agents.append(agent)
            return agent

        with patch.dict(os.environ, {'OPENAI_API_KEY':'test'}, clear=True):
            result=ask_about_assessment(
                self.r, 'V-101', date(2026,12,16), 'What is missing?', agent_factory=factory)
        self.assertEqual(result, {'answer':'I could not verify that answer from the available assessment sources.', 'citations':[]})
        self.assertEqual(len(agents[0].prompts),2)
        self.assertIn('fetch a supporting source with fetch_source', agents[0].prompts[1])

    def test_agent_missing_key_does_not_break_readiness(self):
        client=TestClient(app)
        with patch.dict(os.environ,{},clear=True):
            response=client.post('/ask',json={'vendor':'V-101','as_of':'2026-12-20','question':'What happened?'})
        self.assertEqual(response.status_code,503)
        self.assertEqual(client.post('/review',json={'vendor':'V-101','as_of':'2026-12-20'}).status_code,200)
if __name__=='__main__':
    unittest.main()
