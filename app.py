from datetime import date
from pathlib import Path
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from engine import Readiness, load
from assessment_agent import AgentUnavailable, ask_about_assessment

app=FastAPI(title='Vendor Onboarding Readiness')
reader=None

class Query(BaseModel):
    vendor: str=Field(pattern=r'^V-\d{3}$')
    as_of: date
    question: str=Field(default='Can we move forward with this vendor?',min_length=3,max_length=300)

class AskQuery(BaseModel):
    vendor: str=Field(pattern=r'^V-\d{3}$')
    as_of: date
    question: str=Field(min_length=3,max_length=500)

@app.get('/')
def home():
    return FileResponse(Path(__file__).parent/'web'/'index.html')

@app.get('/vendors')
def vendors():
    return load('cases.json')

@app.post('/review')
def review(q:Query):
    global reader
    if q.vendor not in load('cases.json'):
        raise HTTPException(404,'Choose a vendor in the fictional casebook.')
    try:
        if reader is None:
            reader=Readiness(os.getenv('VOR_VECTOR_BACKEND','local'))
        return reader.compare(q.vendor,q.as_of,q.question)
    except ValueError as e:
        raise HTTPException(503,str(e)) from None
    except Exception:
        raise HTTPException(502,'Retrieval failed. Check the Pinecone index and setup or choose local mode.') from None

@app.post('/ask')
def ask(q:AskQuery):
    global reader
    if q.vendor not in load('cases.json'):
        raise HTTPException(404,'Choose a vendor in the fictional casebook.')
    try:
        if reader is None:
            reader=Readiness(os.getenv('VOR_VECTOR_BACKEND','local'))
        return ask_about_assessment(reader,q.vendor,q.as_of,q.question)
    except AgentUnavailable as e:
        raise HTTPException(503,str(e)) from None
    except ValueError as e:
        raise HTTPException(400,str(e)) from None
    except Exception:
        raise HTTPException(502,'The assessment explanation could not be generated. Readiness checks are still available.') from None
