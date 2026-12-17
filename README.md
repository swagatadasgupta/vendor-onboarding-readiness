# Vendor Onboarding Readiness

Can this vendor move to final human review? If not, what evidence is missing, and who owns the next step?

Procurement teams often have to piece together an answer from intake forms, internal policies, and dated review records. A vendor's intake may say what it intends to do, but it doesn't prove that the required reviews were completed. This app brings those sources together into a readiness assessment with citations, an accountable owner, and a concrete next action.

## See it in action

Open **Quick scenarios** and select **Brightpath Support**:

- **December 16, 2026:** Commercial terms and system access are verified. No current signed privacy review was retrieved, so the app directs the user to the Privacy Office.
- **December 20, 2026:** The signed privacy review dated December 19 is now eligible evidence. All three required checks are verified, and the case is **ready for final human review**. Select **View signed record** to see the evidence behind the change.

The repository uses synthetic vendor, policy, and review records. The app does not approve vendors, grant access, or certify compliance.

## Architecture

The app has two paths: **Check readiness** evaluates the evidence, and
**Ask about this assessment** explains the result. Final approval happens
outside the app.

```mermaid
flowchart TD
    UI["Browser: select vendor and assessment date"]
    UI --> REVIEW["Check readiness: POST /review"]
    UI --> ASK["Ask about this assessment: POST /ask"]

    REVIEW --> ENGINE["Readiness engine: find evidence and apply rules"]
    RECORDS["Vendor records: intake, policies, signed reviews"] --> ENGINE
    SEARCH["Vector search: local by default, Pinecone optional"] --> ENGINE
    LINKS["Policy and review links: scope, checks, owners"] --> ENGINE
    ENGINE --> RESULT["Readiness status, next action, and citations"]

    ASK --> AGENT["Read-only assistant: PydanticAI + OpenAI"]
    AGENT -.->|Requests evidence for the selected vendor and date| ENGINE
    AGENT --> ANSWER["Plain-language answer with source links"]
```

Vector search finds relevant records. The relationship graph connects
the vendor's scope to the required checks, their owners, and the
applicable review records. The engine uses the selected date and
explicit rules to determine readiness: a relevant search result
isn't proof of a current signed review.

The optional assistant uses the same engine. It can fetch only sources
from that vendor's assessment for the selected date. It explains
the evidence but cannot change the readiness status or approve a vendor.

**Implementation notes:** FastAPI serves both endpoints. Search uses
256-dimensional hashing vectors. The relationship graph is stored in
local JSON, not in Pinecone.

| Component | Role |
| --- | --- |
| `web/index.html` | Vanilla HTML, CSS, and JavaScript for readiness results plus the optional **Ask about this assessment** panel. |
| `app.py` | FastAPI routes for the UI, vendor list, `POST /review`, and optional `POST /ask`. |
| `engine.py` and `data/` | Load vendor records and policies, follow graph relationships, apply as-of dates, and determine readiness status, checks, owners, and citations. |
| `assessment_agent.py` | Optional PydanticAI agent; `get_assessment` runs the readiness engine for the selected vendor and date, and `fetch_source` returns a source from that assessment by ID for GPT to explain. |
| `pinecone_store.py` and `setup_pinecone.py` | Optional Pinecone adapter and index-seeding utility. Local search is the default. |
| `evaluate.py` and `tests/` | Run the retrieval comparison and verify application behavior. |

## Run locally

From the repository root in Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001. The default local readiness workflow requires no API key. Optional OpenAI Q&A and optional Pinecone retrieval use separate credentials and are not required for readiness checks.

Optional Pinecone mode uses a separate dense index configured for 256 dimensions and cosine similarity. Install `requirements-pinecone.txt`, set `PINECONE_API_KEY` and `VOR_PINECONE_INDEX` in your shell, and run `setup_pinecone.py --upload` once the index is ready. Set `VOR_VECTOR_BACKEND=pinecone` before starting the app. Never commit credentials.

## Optional assessment Q&A

After a readiness result is displayed, **Ask about this assessment** can explain that locked vendor/date assessment. It is a read-only PydanticAI agent with two tools: retrieve the compact GraphRAG assessment, then fetch an exact source from that assessment by ID. It cannot change readiness status, approve a vendor, or use a source from another vendor/date. The server checks that every returned citation was fetched during that request.

For a live Q&A smoke test, install the optional dependencies and enter the OpenAI key without echoing it. The temporary SecureString and pointer variables are removed before Uvicorn starts; the key remains only in this PowerShell session for the server process:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-agent.txt
$secureKey = Read-Host 'Enter OPENAI_API_KEY' -AsSecureString
$keyPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
try {
    $env:OPENAI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPtr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPtr)
    Remove-Variable secureKey, keyPtr -ErrorAction SilentlyContinue
}
$env:VOR_OPENAI_MODEL = 'gpt-4o-mini'
& .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001
```

`VOR_OPENAI_MODEL` accepts an OpenAI model name such as `gpt-4o-mini` (or a fully qualified PydanticAI model string). Without the optional package, key, or a successful model call, readiness checks continue to work and the panel reports that Q&A is unavailable. The offline tests cover Brightpath's signed privacy record on December 20 versus December 16, invalid citations, and vendor isolation.

## Evaluation

Both retrieval methods were evaluated on the same 10 synthetic cases with identical date filters, decision rules, and an eight-section evidence budget.

| Local benchmark | Vector only | Graph + vector |
| --- | ---: | ---: |
| Exact readiness status | 5/10 | 10/10 |
| Exact status and all per-check states | 3/10 | 10/10 |

**Live smoke tests:** OpenAI Q&A was verified separately on Brightpath for December 16 and December 20. The December 16 answer did not cite the December 19 signed privacy record; the December 20 answer cited it. The Pinecone-backed readiness walkthrough was verified separately. These checks were not a combined assistant-plus-Pinecone test, and the local benchmark above does not measure the assistant or establish production accuracy.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe .\evaluate.py
```
