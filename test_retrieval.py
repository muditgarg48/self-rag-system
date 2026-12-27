"""Checks the saved index still answers the questions that matter. Run after doc_loader.py:
    python test_retrieval.py          index and search only, no API calls
    python test_retrieval.py --live   also asks Gemini to plan each question's lookups
"""
import json, os, sys
from unittest.mock import patch

from google.api_core.exceptions import DeadlineExceeded, ResourceExhausted, RetryError

import app
import doc_loader
from doc_retrieval import MAX_LOOKUPS, SOURCE_NAMES, get_sections, list_section, parse_lookups, plan_lookups, retrieve, search
from env_loader import DATA_PATH
from langchain_loader import SECTIONS
from models_loader import get_embedding_function

# (search query, section that must be among the results)
SEARCHES = [
    ("role at General Motors", "experience"),
    ("services offered to clients", "services"),
    ("build a mobile app", "services"),
    ("feedback from people he worked with", "testimonials"),
    ("university degree", "education"),
    ("Redis", "skills"),
    ("hosting and maintenance for a client website", "works"),
    ("email and LinkedIn contact", "about"),
]

# (mode, question, sections whose entries must all be found)
QUESTIONS = [
    ("recruiter", "Where has Mudit worked?", ["experience"]),
    ("recruiter", "List all his projects", ["projects"]),
    ("recruiter", "Where did Mudit study?", ["education"]),
    ("recruiter", "What certificates does Mudit have?", ["certificates"]),
    ("freelance", "What services does Mudit offer?", ["services"]),
    ("freelance", "What do people say about working with Mudit?", ["testimonials"]),
    ("freelance", "How does working with him go, step by step?", ["process"]),
]

def check_index(db):
    docs = list(db.docstore._dict.values())
    tokenizer = get_embedding_function().embedding_model.model.tokenizer
    tokenizer.no_truncation()
    for doc in docs:
        tokens = len(tokenizer.encode(doc.page_content).ids)
        assert tokens <= 512, f"{tokens} tokens, the end is never searched: {doc.page_content[:80]}"
        assert doc.metadata["section"] == "resume" or "http" not in doc.page_content, f"URL in the searched text: {doc.page_content[:80]}"
    tokenizer.enable_truncation(512)

    assert {doc.metadata["source"] for doc in docs} == set(SECTIONS) == set(SOURCE_NAMES)

    # Every record of every list file can be listed
    for file_name, config in SECTIONS.items():
        if not file_name.endswith(".json"):
            continue
        with open(os.path.join(DATA_PATH, file_name), encoding="utf-8") as f:
            data = json.load(f)
        data.pop("_meta", None)
        records = next(iter(data.values()))
        if isinstance(records, list):
            listed = [doc for doc in list_section(db, config["section"]) if doc.metadata["source"] == file_name]
            assert len(listed) == len(records), f"{file_name}: {len(listed)} of {len(records)} listed"

    for doc in list_section(db, "testimonials"):
        relates_to = doc.page_content.split("\n")[1]
        assert relates_to.startswith(("Relates to: Work experience:", "Relates to: Client work:")), relates_to

def check_searches(db):
    for query, section in SEARCHES:
        found = [doc.metadata["section"] for doc in search(db, query)]
        assert section in found, f"'{query}' should find {section}, found {found}"
        assert {doc.metadata["section"] for doc in search(db, query, section)} == {section}

def check_parse_lookups(db):
    sections = get_sections(db)
    fallback = [{"tool": "search", "query": "q", "section": None}]
    for raw in ("", "not json", "[]", "null", '{"lookups": null}', '{"lookups": ["x"]}',
                '{"lookups": [{"tool": "list_section", "section": "nope"}]}', '{"lookups": [{"tool": "search", "query": 5}]}'):
        assert parse_lookups(raw, sections, "q") == fallback, raw
    many = json.dumps({"lookups": [{"tool": "list_section", "section": "projects"}] * 5})
    assert len(parse_lookups(many, sections, "q")) == MAX_LOOKUPS

def check_errors(db):
    """Visitors get a friendly message, never the raw error"""
    client = app.app.test_client()
    for error, status in ((ResourceExhausted("raw"), 429), (DeadlineExceeded("raw"), 504), (RetryError("raw", None), 504), (ValueError("raw"), 503)):
        with patch.object(app, "provide_ans", side_effect=error):
            response = client.post("/query", data={"user_query": "q", "site_mode": "recruiter"})
        message = response.get_json()["error"]
        assert response.status_code == status and "try again in a minute" in message and "raw" not in message, (status, message)

def check_live(db):
    for mode, question, expected in QUESTIONS:
        found = {text for text, _ in retrieve(db, plan_lookups(db, mode, question))}
        for section in expected:
            for doc in list_section(db, section):
                title = doc.page_content.split("\n")[0]
                assert any(title in text for text in found), f"'{question}' missed {title}"

if __name__ == "__main__":
    doc_loader.init_faiss_index()
    db = doc_loader.get_db()
    checks = [check_index, check_searches, check_parse_lookups, check_errors] + ([check_live] if "--live" in sys.argv else [])
    for check in checks:
        check(db)
        print(f"{check.__name__} passed")
