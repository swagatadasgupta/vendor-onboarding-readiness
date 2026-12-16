# Vendor Onboarding Readiness

Can this vendor move to final human review? If not, what evidence is missing, and who owns the next step?

Procurement teams often have to piece together an answer from intake forms, internal policies, and dated review records. A vendor's intake may say what it intends to do, but it doesn't prove that the required reviews were completed. This app brings those sources together into a readiness assessment with citations, an accountable owner, and a concrete next action.

## See it in action

Open **Quick scenarios** and select **Brightpath Support**:

- **December 16, 2026:** Commercial terms and system access are verified. No current signed privacy review was retrieved, so the app directs the user to the Privacy Office.
- **December 20, 2026:** The signed privacy review dated December 19 is now eligible evidence. All three required checks are verified, and the case is **ready for final human review**. Select **View signed record** to see the evidence behind the change.

The repository uses synthetic vendor, policy, and review records. The app does not approve vendors, grant access, or certify compliance.

## Architecture

```mermaid
flowchart LR
    UI["Browser UI<br/>Vendor + as-of date"] --> API["FastAPI<br/>POST /review"]
    API --> E["Python readiness engine"]
    D["JSON corpus<br/>Intake, policies, review records"] --> E
    E --> V["256-dimensional hashing vectorizer"]
    V --> S["Vector search<br/>Local in-memory or Pinecone"]
    S --> R["Date- and vendor-scoped evidence"]
    G["Local JSON relationship graph<br/>Scope → check → owner → supporting evidence"] --> R
    R --> C["Deterministic readiness rules"]
    C --> O["Status, next action, owners, and citations"]
    O --> UI
```

| Component | Role |
| --- | --- |
| `web/index.html` | Vanilla HTML, CSS, and JavaScript for the readiness map, check details, and linked evidence. |
| `app.py` | FastAPI routes for the UI, vendor list, and readiness requests. |
| `engine.py` and `data/` | Load the corpus, follow graph relationships, apply as-of dates, and evaluate required checks. |
| `pinecone_store.py` and `setup_pinecone.py` | Optional Pinecone adapter and index-seeding utility. Local search is the default. |
| `evaluate.py` and `tests/` | Run the retrieval comparison and verify application behavior. |

Vector search retrieves relevant text. Graph traversal connects the vendor's scope to required checks, owners, and dated records. The same deterministic rules evaluate both retrieval paths, so a relevant document cannot count as a sign-off just because it ranked highly. This version uses hashing vectors rather than learned embeddings; it does not require an LLM or a separate graph database.

## Run locally

From the repository root in Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001. No account or API key is required in local mode.

Optional Pinecone mode uses a separate dense index configured for 256 dimensions and cosine similarity. Install `requirements-pinecone.txt`, set `PINECONE_API_KEY` and `VOR_PINECONE_INDEX` in your shell, and run `setup_pinecone.py --upload` once the index is ready. Set `VOR_VECTOR_BACKEND=pinecone` before starting the app. Never commit credentials.

## Evaluation

Both retrieval methods were evaluated on the same 10 synthetic cases with identical date filters, decision rules, and an eight-section evidence budget.

| Local benchmark | Vector only | Graph + vector |
| --- | ---: | ---: |
| Exact readiness status | 5/10 | 10/10 |
| Exact status and all per-check states | 3/10 | 10/10 |

The Brightpath before-and-after walkthrough was separately verified with live Pinecone retrieval. The table shows local results only and does not establish production accuracy.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe .\evaluate.py
```