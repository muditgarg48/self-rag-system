from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import json, glob, os

from env_loader import DATA_PATH

# One entry per data file: the section ALFRED looks it up by, what that section holds (the model picks a section
# from this), the label each chunk starts with, and the fields that identify a record
SECTIONS = {
    "experience_data.json": {"section": "experience", "holds": "every job and role he has had, with dates, stack and outcomes", "label": "Work experience", "title": ["role", "name"]},
    "education_history.json": {"section": "education", "holds": "degrees and universities", "label": "Education", "title": ["degree", "major", "name"]},
    "projects_data.json": {"section": "projects", "holds": "his own personal and academic projects", "label": "Project", "title": ["name", "speciality"]},
    "skills.json": {"section": "skills", "holds": "languages, frameworks, databases and tools", "label": "Skill", "title": ["name"]},
    "certificates_data.json": {"section": "certificates", "holds": "certifications and courses", "label": "Certificate", "title": ["name", "issuing_auth", "date"]},
    "about_data.json": {"section": "about", "holds": "intro, work status, location, relocation, contact links, what he is doing now", "label": "About"},
    "facts_data.json": {"section": "facts", "holds": "personal trivia and stories", "label": "Fun fact"},
    "freelance_about_data.json": {"section": "freelance_about", "holds": "intro and credentials for clients", "label": "About, for clients"},
    "freelance_services_data.json": {"section": "services", "holds": "services he offers to clients", "label": "Service offered", "title": ["title", "subtitle"]},
    "freelance_projects_data.json": {"section": "works", "holds": "websites and software delivered for paying clients, with results and phases", "label": "Client work", "title": ["name", "status"]},
    "freelance_testimonials_data.json": {"section": "testimonials", "holds": "quotes from clients and colleagues", "label": "Testimonial from", "title": ["name", "designation", "business"]},
    "freelance_process_data.json": {"section": "process", "holds": "the steps of working with him as a client", "label": "Process step", "title": ["step", "title", "duration_hint"]},
    "Current Resume.pdf": {"section": "resume", "holds": "text of his resume"},
}

# Parts of a record that stand on their own: each gets its own chunk pointing back to the record,
# e.g. a testimonial speaks for something done within a job, not for the whole job
CHILD_FIELDS = {"testimonials", "phases", "kpi_wins"}

# Only meaningful to the website
NOISE_FIELDS = {
    "id", "icon", "logo", "project_logo", "image", "gallery", "avatar", "portrait_link", "geo", "team_geo",
    "file_name", "repo_owner", "repo_branch", "visual_type", "color", "metric_type", "cta_footer", "project_code", "project_ref",
}

FIELD_LABELS = {"leads_to": "built on or used with"}

# The embedding model reads 512 tokens and silently ignores the rest
MAX_CHUNK_CHARS = 1200

def get_pdf_loader():
    pdf_loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    return pdf_loader

def get_txt_loader():
    text_loader = DirectoryLoader(DATA_PATH, glob="*.txt", loader_cls=TextLoader)
    return text_loader

def get_section(file_name: str) -> dict:
    """A file's SECTIONS entry; a file without one still gets indexed under its own name"""
    name = os.path.splitext(file_name)[0]
    return SECTIONS.get(file_name, {"section": name, "holds": name.replace("_", " "), "label": name.replace("_", " ")})

def _clean(val, links: list, key: str = "") -> str:
    """Readable text for a value. URLs go to `links` instead: embedded, they drown out the meaning"""
    if val is None:
        return ""
    if isinstance(val, dict):
        parts = []
        for k, v in val.items():
            if k in NOISE_FIELDS:
                continue
            url_label = val.get("title") or val.get("text") or k if k in ("link", "url") else k
            text = _clean(v, links, url_label)
            if text:
                parts.append(f"{FIELD_LABELS.get(k, k.replace('_', ' '))}: {text}")
        return "\n".join(parts) if not key else ", ".join(parts)
    if isinstance(val, list):
        return "; ".join(text for text in (_clean(v, links, key or "item") for v in val) if text)
    if isinstance(val, str) and val.startswith(("http://", "https://", "mailto:")):
        links.append(f"{key.replace('_', ' ')}: {val}")
        return ""
    return str(val).strip()

def _title(label: str, item: dict, fields: list) -> str:
    parts = [_clean(item.get(field), [], field) for field in fields]
    if item.get("start"):
        parts.append(f"{item['start']} to {item.get('end') or 'Present'}")
    return f"{label}: {', '.join(part for part in parts if part)}"

def _make_docs(title: str, body, source: str, section: str, relates_to: str = "", listed: bool = True) -> list[Document]:
    """Chunks for one record, each starting with its title. The first one carries the summary list_section shows"""
    links = []
    text = _clean(body, links)
    header = f"{title}\nRelates to: {relates_to}" if relates_to else title
    pieces = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK_CHARS, chunk_overlap=0).split_text(text) or [""]
    docs = [
        Document(page_content=f"{header}\n{piece}".strip(), metadata={"source": source, "section": section, "links": links})
        for piece in pieces
    ]
    if listed:
        gist = text
        if isinstance(body, dict):
            gist = next((_clean(body[k], [], k) for k in ("desc", "description", "quote", "testimonial") if body.get(k)), text)
        gist = gist if len(gist) <= 300 else gist[:300].rsplit(" ", 1)[0] + "..."
        docs[0].metadata["summary"] = f"{header}\n{gist}".strip()
    return docs

def _record_docs(item: dict, source: str, config: dict, label: str, relates_to: str) -> list[Document]:
    fields = config.get("title", ["name", "title"])
    title = _title(label, item, fields)
    body = {k: v for k, v in item.items() if k not in CHILD_FIELDS and k not in fields and k not in ("start", "end")}
    docs = _make_docs(title, body, source, config["section"], relates_to)
    for field in CHILD_FIELDS & item.keys():
        for child in item[field] or []:
            if field == "testimonials":
                by = child.get("by", {})
                child_title = _title("Testimonial from", by, ["name", "role"])
                docs += _make_docs(child_title, {k: v for k, v in child.items() if k != "by"}, source, "testimonials", title)
            else:
                child_title = _title("Phase" if field == "phases" else "Result", child, ["title", "metric_title"])
                docs += _make_docs(child_title, child, source, config["section"], title, listed=False)
    return docs

def get_json_semantic_docs():
    files = {}
    for filepath in sorted(glob.glob(os.path.join(DATA_PATH, "*.json"))):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta = data.pop("_meta", {})
        # The value of the single data key
        files[os.path.basename(filepath)] = (meta, next(iter(data.values())))

    # What a project_ref can point to: a client project by its code or name, or a job by its company
    ref_targets = {}
    for file_name in ("experience_data.json", "freelance_projects_data.json"):
        config = get_section(file_name)
        for item in files.get(file_name, ({}, []))[1]:
            for ref in {str(item.get(k) or "").lower() for k in ("name", "project_code")} - {""}:
                ref_targets.setdefault(ref, []).append(_title(config["label"], item, config["title"]))

    docs = []
    for file_name, (meta, items) in files.items():
        config = get_section(file_name)
        section, label = config["section"], config["label"]
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    ref = str(item.get("project_ref") or "")
                    relates_to = " | ".join(ref_targets.get(ref.lower(), [ref]))
                    docs += _record_docs(item, file_name, config, label, relates_to)
                else:
                    docs += _make_docs(label, str(item), file_name, section)
        elif meta.get("categories"):
            # Records grouped by category: skills.json
            for category, records in items.items():
                for item in records:
                    docs += _record_docs(item, file_name, config, f"{label}, {category}", "")
        else:
            # One record made of fields: about_data.json
            for field, val in items.items():
                if field not in NOISE_FIELDS:
                    docs += _make_docs(f"{label}: {field.replace('_', ' ')}", val, file_name, section)

    print(f"{len(files)} found ({len(docs)} chunks made)")
    return docs

def get_text_splitter():
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        add_start_index=True,
    )
    return text_splitter