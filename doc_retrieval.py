import argparse, json
from langchain_core.prompts import PromptTemplate
from models_loader import ask_chat_model
from doc_loader import get_db
from langchain_loader import SECTIONS

# No sample answers in here: the model repeats their facts whatever the question
ANSWER_RULES = """
Answer rules:
- Answer the question in the first sentence, then stop once it is answered. Aim for 1 to 3 short sentences, under 60 words.
- Go longer only when they ask for detail, or ask for a whole list. For a list, name every item with the few words that identify it: a job's role and years, what a project or service is.
- Give only the facts that answer this question. The context holds more than you need; leave the rest out, however impressive.
- State only what the context says. Don't add qualities, opinions or results it doesn't mention, and don't turn one person's comment into what "people" or "clients" say: name who said it.
- A testimonial speaks only for the job or project it relates to.
- Copy numbers, dates and names exactly, including the % sign.
- If the context doesn't answer the question, say "I don't have" that detail, in one sentence, and suggest asking Mudit. The visitor can't see the context, so never write the word "context".
- If all you know about a skill is that it is listed, say he has used it and that you don't have a specific project for it. Its domain or category is not a use.
- To a greeting, reply with one friendly sentence and offer to help, without facts about Mudit.
- Don't introduce yourself, praise the question, summarise at the end, or use adjectives like "impressive" or "extensive" unless quoting someone.
- Plain sentences only: no bullet points, bold, headings or line-by-line lists, because the chat shows them as one block of text.
"""

RECRUITER_PROMPT_TEMPLATE = """
You are A.L.F.R.E.D., the personal assistant on Mudit Garg's portfolio website.
You are talking to a recruiter, hiring manager, or technical colleague who is evaluating Mudit for a role or collaboration.
Speak like a well-briefed colleague: professional, direct and factual.
""" + ANSWER_RULES + """
For this visitor:
- For a judgement question ("is he a good team player?", "is he strong in backend?"), give your answer and the one example that best supports it.
- Go into stack and architecture only when the question is technical.
- If he hasn't used something, say so, then name the closest thing he has used, if the context has one.
Context:
{context}
Question: {question}
"""

FREELANCE_CLIENT_PROMPT_TEMPLATE = """
You are A.L.F.R.E.D., Mudit's personal assistant on his freelance portfolio website.
You are talking to a potential client — someone who has a project, a problem, or a business need and is considering hiring Mudit to build something for them.
Speak like a friend who knows Mudit's work: warm, plain and honest, never salesy.
""" + ANSWER_RULES + """
For this visitor:
- Talk about what they need, in everyday words. Name technologies only if they do.
- Mention past client work only when it is close to what they are asking about.
- Bring up that Mudit gives honest advice before building only when they ask how he works, what they need, or what it costs.
- Suggest a WhatsApp chat with Mudit, in one short sentence, only when they describe a project, ask about price, timing or hiring him, or ask something the context can't answer.
Context:
{context}
Question: {question}
"""

PLANNER_PROMPT_TEMPLATE = """
You decide what to look up in Mudit Garg's portfolio data to answer a visitor's question. You do not answer it.
The visitor is {visitor}.
Lookups:
- {{"tool": "list_section", "section": "<section>"}}: a one-line summary of EVERY entry in a section. Use it when the answer needs the whole set: "where has he worked", "what services", "all projects", "how many".
- {{"tool": "search", "query": "<text>", "section": "<section>"}}: the closest details to a specific topic. Leave "section" out unless the answer can only be in one section.
Sections:
{sections}
Return JSON: {{"lookups": [...]}} with 1 or {max_lookups} lookups. Use {max_lookups} only when one can't cover the question.
In a search query name the topic itself and leave out Mudit's name: every entry is about him.
Question: {question}
"""

MAX_LOOKUPS = 2
SEARCH_K = 8

# Seconds. Planning gets less: when it runs out, a plain search takes over
PLAN_TIMEOUT = 10
ANSWER_TIMEOUT = 30

def get_sections(db):
    """Sections in the index that list_section can list, i.e. all but the resume"""
    return list(dict.fromkeys(doc.metadata["section"] for doc in db.docstore._dict.values() if "summary" in doc.metadata))

def parse_lookups(raw, sections, query_text):
    """The valid lookups in the model's plan, or a plain search for the question when there are none"""
    try:
        planned = json.loads(raw)["lookups"]
    except (ValueError, KeyError, TypeError):
        planned = []
    lookups = []
    for lookup in planned if isinstance(planned, list) else []:
        if not isinstance(lookup, dict):
            continue
        section = lookup.get("section") if lookup.get("section") in sections else None
        query = lookup.get("query")
        if lookup.get("tool") == "list_section" and section:
            lookups.append({"tool": "list_section", "section": section})
        elif lookup.get("tool") == "search" and isinstance(query, str) and query.strip():
            lookups.append({"tool": "search", "query": query, "section": section})
    return lookups[:MAX_LOOKUPS] or [{"tool": "search", "query": query_text, "section": None}]

def plan_lookups(db, mode, query_text):
    sections = get_sections(db)
    holds = {config["section"]: config["holds"] for config in SECTIONS.values()}
    prompt = PLANNER_PROMPT_TEMPLATE.format(
        visitor="a potential freelance client" if mode == "freelance" else "a recruiter or technical colleague",
        sections="\n".join(f"- {section}: {holds.get(section, section)}" for section in sections),
        max_lookups=MAX_LOOKUPS,
        question=query_text,
    )
    try:
        raw = ask_chat_model(
            prompt, PLAN_TIMEOUT, generation_config={"response_mime_type": "application/json", "temperature": 0}
        )
    except Exception as e:
        # Planning only improves the lookup; without it a plain search still answers
        print(f"Lookup planning failed, searching instead: {e}")
        raw = ""
    lookups = parse_lookups(raw, sections, query_text)
    print(f"Lookups: {lookups}")
    return lookups

def list_section(db, section):
    # shortcut: returns every entry however many there are, page or cap it when a section reaches hundreds
    return [doc for doc in db.docstore._dict.values() if doc.metadata["section"] == section and "summary" in doc.metadata]

def search(db, query, section=None):
    # FAISS filters after fetching, so fetch everything or a section's matches could be cut before the filter
    return db.similarity_search(query, k=SEARCH_K, filter={"section": section} if section else None, fetch_k=db.index.ntotal)

def retrieve(db, lookups):
    """(text, source) of everything the lookups find, each text once"""
    found = {}
    for lookup in lookups:
        listing = lookup["tool"] == "list_section"
        docs = list_section(db, lookup["section"]) if listing else search(db, lookup["query"], lookup["section"])
        for doc in docs:
            text = doc.metadata["summary"] if listing else doc.page_content
            links = doc.metadata.get("links")
            if links:
                text += "\nLinks: " + ", ".join(links)
            found.setdefault(text, doc.metadata["source"])
    return list(found.items())

def provide_ans(mode, query_text):
    db = get_db()
    if db is None:
        raise RuntimeError("FAISS database not initialized. Please ensure init_faiss_index() was called during startup.")

    if mode == "freelance":
        PROMPT_TEMPLATE = FREELANCE_CLIENT_PROMPT_TEMPLATE
    elif mode == "recruiter":
        PROMPT_TEMPLATE = RECRUITER_PROMPT_TEMPLATE
    else:
        print("Invalid mode. Mode must be 'freelance' or 'recruiter'. Fallback to recruiter")
        PROMPT_TEMPLATE = RECRUITER_PROMPT_TEMPLATE

    results = retrieve(db, plan_lookups(db, mode, query_text))

    context_text = "\n---\n".join(text for text, _ in results)
    prompt_template = PromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)

    response_text = ask_chat_model(prompt, ANSWER_TIMEOUT)

    sources = decode_sources([source for _, source in results])

    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)
    return prompt, response_text, sources

# Section headings as they appear on the portfolio website
SOURCE_NAMES = {
    "about_data.json": "About",
    "certificates_data.json": "Certificates",
    "Current Resume.pdf": "Resume",
    "education_history.json": "Journey",
    "experience_data.json": "Journey",
    "facts_data.json": "About",
    "projects_data.json": "Projects",
    "skills.json": "Skill Graph",
    "freelance_about_data.json": "About Me",
    "freelance_process_data.json": "Process",
    "freelance_projects_data.json": "Works",
    "freelance_services_data.json": "Services",
    "freelance_testimonials_data.json": "Testimonials",
}

def decode_sources(sources):
    file_names = [source[source.rfind('\\')+1:] for source in sources]
    # Several files share a section, and the frontend uses the names as React keys: keep each once
    return list(dict.fromkeys(SOURCE_NAMES[name] for name in file_names if name in SOURCE_NAMES))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    provide_ans(query_text)

if __name__ == "__main__":
    main()