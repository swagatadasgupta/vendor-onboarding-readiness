"""Evidence-first vendor readiness checks for a bounded, fictional corpus."""
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import json, os, re
from sklearn.feature_extraction.text import HashingVectorizer
from pinecone_store import PineconeStore, fingerprint

ROOT=Path(__file__).parent
BUDGET=8
DIM=256

def load(name):
    return json.loads((ROOT/'data'/name).read_text())

@dataclass(frozen=True)
class Doc:
    id:str
    title:str
    text:str
    case:str|None
    start:date
    end:date|None

    def active(self,day):
        return self.start<=day and (self.end is None or day<self.end)

def normalize(s):
    for pattern,alias in {
        r'\b(personal information|pii|customer records|customer information)\b':'customer data privacy',
        r'\b(go live|clearance|proceed|can we start)\b':'onboarding readiness approval',
        r'\b(disaster recovery|fallback|fail over)\b':'continuity recovery',
        r'\b(overseas|offshore|foreign region)\b':'processing location',
        r'\b(prod|production account|api credentials)\b':'production access security',
    }.items():
        s=re.sub(pattern,alias,s,flags=re.I)
    return s

class Readiness:
    def __init__(self,backend='local'):
        self.docs={}
        for d in load('docs.json'):
            entry=Doc(**{**d,'start':date.fromisoformat(d['start']),
                         'end':date.fromisoformat(d['end']) if d['end'] else None})
            self.docs[entry.id]=entry
        self.cases=load('cases.json')
        graph=load('graph.json')
        self.nodes={n['id']:n['label'] for n in graph['nodes']}
        self.edges=graph['edges']
        self.by_src={}
        for e in self.edges:
            assert e['src'] in self.nodes and e['dst'] in self.nodes and e['ref'] in self.docs
            self.by_src.setdefault((e['src'],e['rel']),[]).append(e)
        self.ids=list(self.docs)
        self.encoder=HashingVectorizer(n_features=DIM,ngram_range=(1,2),stop_words='english',
                                       alternate_sign=False,norm='l2')
        self.vectors=self.encoder.transform([normalize(d.title+' '+d.text) for d in self.docs.values()]).toarray()
        self.namespace=fingerprint(self.ids,self.docs,self.vectors)
        self.backend=backend
        if backend not in {'local','pinecone'}:
            raise ValueError('Unknown vector backend.')
        self.store=PineconeStore.from_env(DIM,self.namespace) if backend=='pinecone' else None

    def outgoing(self,node,rel):
        return self.by_src.get((node,rel),[])

    def allowed(self,id,case,day):
        return id in self.docs and self.docs[id].active(day) and self.docs[id].case in (None,case)

    def vector(self,case,query,day):
        phrase=normalize(case+' '+self.cases[case]['name']+' '+query)
        q=self.encoder.transform([phrase]).toarray()[0]
        if self.store:
            # Fetch at most the fictional corpus size; drop other cases before applying
            # the shared eight-section budget. An empty live namespace is not a fallback.
            ids=self.store.query(q,day,len(self.ids))
            if not ids and any(self.allowed(i,case,day) for i in self.ids):
                raise ValueError('The Pinecone namespace has no matching data. Run setup_pinecone.py --upload.')
        else:
            scores=self.vectors @ q
            ids=[self.ids[i] for i in sorted(range(len(self.ids)),key=lambda i:(-float(scores[i]),self.ids[i]))]
        return list(dict.fromkeys(i for i in ids if self.allowed(i,case,day)))[:BUDGET]

    def checks(self,case):
        chains={}
        for scope in self.outgoing(case,'has_scope'):
            for check in self.outgoing(scope['dst'],'requires'):
                owner=self.outgoing(check['dst'],'owned_by')[0]
                chains[check['dst']]=(scope,check,owner)
        return chains

    def records(self,case,check,day):
        out=[]
        for record in self.outgoing(case,'has_record'):
            id=record['ref']
            if self.docs[id].start>day:
                continue  # No future knowledge, including record existence.
            if any(e['dst']==check for e in self.outgoing(id,'documents')):
                out.append(id)
        return sorted(out,key=lambda i:(self.docs[i].start,i),reverse=True)

    def connected(self,case,day,baseline):
        selected=['intake-'+case]
        for scope,check,owner in self.checks(case).values():
            selected += [scope['ref'],check['ref'],owner['ref']]
            records=self.records(case,check['dst'],day)
            if records and self.docs[records[0]].active(day):
                selected.append(records[0])
        return list(dict.fromkeys(i for i in selected+baseline if self.allowed(i,case,day)))[:BUDGET]

    def decide(self,case,day,evidence):
        have=set(evidence);intake='intake-'+case
        checks=[]
        if intake not in have:
            return dict(status='insufficient_evidence',summary='The vendor intake was not found in the retrieved evidence.',checks=checks)
        for check,(scope,rule,owner) in self.checks(case).items():
            if rule['ref'] not in have:
                checks.append(dict(name=self.nodes[check],state='unverified',owner=None,citations=[intake],why='The applicable policy was not found.'))
                continue
            cite=[intake,rule['ref']]
            records=self.records(case,check,day)
            latest=records[0] if records else None
            state,why='unverified','A review is required, but no current signed evidence was retrieved for this check.'
            # No assumption that a missing document proves a review was never performed.
            if latest and latest in have and self.docs[latest].active(day):
                cite.append(latest)
                failed=self.nodes[latest].endswith(' fail')
                state,why=('failed','The review record marks this check failed.') if failed else ('verified','A current signed review is on file.')
            if latest and not self.docs[latest].active(day):
                why='No current signed review was found for this date. Ask the owning team to reconfirm.'
            checks.append(dict(name=self.nodes[check],owner=self.nodes[owner['dst']],state=state,citations=cite,
                               why=why,path=[self.nodes[scope['dst']],self.nodes[check],self.nodes[owner['dst']]]))
        if not self.cases[case]['complete']:
            status,summary='insufficient_evidence','Confirm the vendor scope before making a readiness decision.'
        elif any(c['state']=='failed' for c in checks):
            status,summary='blocked','Resolve the failed check before sending this case for final approval.'
        elif not checks or any(c['owner'] is None for c in checks):
            status,summary='insufficient_evidence','Some policy evidence is missing. Do not treat this case as ready.'
        elif any(c['state']!='verified' for c in checks):
            status,summary='needs_evidence','Request current review evidence from the teams listed below.'
        else:
            status,summary='ready_for_final_review','The listed checks have valid evidence. A human still makes the final decision.'
        return dict(status=status,summary=summary,checks=checks)

    def compare(self,case,day,question):
        base=self.vector(case,question,day)
        graph=self.connected(case,day,base)
        def arm(ids):
            out=self.decide(case,day,ids)
            cite=set(i for c in out['checks'] for i in c['citations'])
            if 'intake-'+case in ids:
                cite.add('intake-'+case)
            return {**out,'retrieved':ids,'evidence':[dict(id=i,title=self.docs[i].title,text=self.docs[i].text) for i in ids if i in cite]}
        return dict(case=case,vendor=self.cases[case],as_of=day.isoformat(),backend=self.backend,
                    vector=arm(base),graph=arm(graph),budget=BUDGET)
