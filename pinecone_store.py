"""Opt-in Pinecone vector retrieval. Corpus text and graph stay in the repo."""
from __future__ import annotations
import hashlib
import json
import os
from collections.abc import Mapping
from datetime import date

OPEN_ENDED = date.max.toordinal()

def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj,key,default)

def fingerprint(ids, sections, vectors):
    # Keep a new fixture or projection from accidentally querying old embeddings.
    signature=[(i, sections[i].title, sections[i].text, sections[i].start.isoformat(),
                sections[i].end.isoformat() if sections[i].end else None,
                [round(float(value),7) for value in v]) for i,v in zip(ids,vectors)]
    return "vor-"+hashlib.sha256(json.dumps(signature,separators=(",",":")).encode()).hexdigest()[:16]


class PineconeStore:
    def __init__(self, index, namespace):
        self.index=index
        self.namespace=namespace

    @classmethod
    def from_env(cls, dimension, namespace):
        key,name=os.environ.get("PINECONE_API_KEY"),os.environ.get("VOR_PINECONE_INDEX")
        if not key or not name:
            raise ValueError("Set PINECONE_API_KEY and VOR_PINECONE_INDEX in your local shell.")
        try:
            from pinecone import Pinecone
        except ImportError as e:
            raise ValueError("Install requirements-pinecone.txt first.") from e
        client=Pinecone(api_key=key)
        target=client.describe_index(name)
        if field(target,"dimension") != dimension or field(target,"metric") != "cosine":
            raise ValueError(f"Use a dense {dimension}-dimensional Pinecone index with cosine similarity.")
        if not field(field(target,"status",{}),"ready",False):
            raise ValueError("The Pinecone index isn't ready yet.")
        return cls(client.Index(host=field(target,"host")),namespace)

    def seed(self, ids, sections, vectors):
        records=[
            {"id": i, "values": [float(x) for x in v], "metadata":{
                "section_id":i,
                "valid_from":sections[i].start.toordinal(),
                "valid_to":sections[i].end.toordinal() if sections[i].end else OPEN_ENDED,
            }} for i,v in zip(ids,vectors)
        ]
        # Only vectors and minimal metadata are sent. No clear-text policies.
        answer=self.index.upsert(vectors=records,namespace=self.namespace)
        count=field(answer,"upserted_count")
        if count != len(records):
            raise ValueError(f"Pinecone acknowledged {count!r} of {len(records)} vectors.")
        return count

    def query(self, query_vector, day, top_k):
        day_number=day.toordinal()
        result=self.index.query(
            vector=[float(x) for x in query_vector],top_k=top_k,
            namespace=self.namespace,include_values=False,include_metadata=False,
            filter={"$and":[{"valid_from":{"$lte":day_number}},{"valid_to":{"$gt":day_number}}]},
        )
        matches=field(result,"matches",[])
        return [field(m,"id") for m in sorted(matches,key=lambda m:(-float(field(m,"score",0)),field(m,"id","")))]

    def seeded_ids(self, ids):
        return set(field(self.index.fetch(ids=list(ids),namespace=self.namespace),"vectors",{}))
