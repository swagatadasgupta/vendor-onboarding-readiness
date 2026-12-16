"""Check configuration or explicitly seed an Pinecone classic vector index. Creation requires a separate explicit flag and confirmation."""
import argparse
import os
import time
from datetime import date
from engine import Readiness
from pinecone_store import PineconeStore

if __name__=="__main__":
    p=argparse.ArgumentParser()
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--upload",action="store_true",help="Upsert the fictional section vectors into an existing index.")
    actions.add_argument("--create-starter-index",action="store_true",help="Explicitly create a classic serverless vector index after confirming the Starter plan.")
    arg=p.parse_args()
    try:
        r=Readiness()
        if arg.create_starter_index:
            name,key=os.environ.get("VOR_PINECONE_INDEX"),os.environ.get("PINECONE_API_KEY")
            if not key or not name:
                raise ValueError("Set PINECONE_API_KEY and VOR_PINECONE_INDEX in your local shell.")
            from pinecone import Pinecone, ServerlessSpec
            pc=Pinecone(api_key=key)
            if name in pc.list_indexes().names():
                print("Index already exists. Nothing was created. Run --upload to validate and seed it.")
                raise SystemExit(0)
            print(f"About to create {name!r}: classic dense vector, {r.vectors.shape[1]} dimensions, cosine, serverless AWS us-east-1.")
            if input("Check this key belongs to your free Starter project. Type CREATE to proceed: ").strip()!="CREATE":
                raise SystemExit("Canceled. Nothing created.")
            pc.create_index(name=name,dimension=r.vectors.shape[1],metric="cosine",
                            spec=ServerlessSpec(cloud="aws",region="us-east-1"),timeout=60)
            print("Pinecone accepted index creation. Run --upload when the index shows Ready.")
            raise SystemExit(0)
        if not arg.upload:
            print(f"Dry run: {len(r.ids)} vectors, dimension {r.vectors.shape[1]}, cosine, namespace {r.namespace}. No network calls made.")
            raise SystemExit(0)
        store=PineconeStore.from_env(r.vectors.shape[1],r.namespace)
        wanted=set(r.ids)
        print(f"Acknowledged {store.seed(r.ids,r.docs,r.vectors)} fictional vectors. Waiting for read-back…")
        for _ in range(10):
            if store.seeded_ids(r.ids)==wanted:
                first=store.query(r.vectors[0],date(2026,12,16),len(r.ids))
                if first and set(first)<=wanted and all(r.docs[s].active(date(2026,12,16)) for s in first):
                    print(f"Verified all {len(wanted)} vectors via fetch and a live Dec 16 date-filtered query.")
                    break
            time.sleep(2)
        else:
            raise SystemExit("Upload was acknowledged, but query/read-back is not ready yet. Wait and verify from the app; don't create another index.")
    except (ValueError, ImportError) as error:
        raise SystemExit(str(error)) from None
    except Exception:
        raise SystemExit("Pinecone could not be reached. Check your key, index name, and dashboard status. Do not paste the key into chat.") from None
