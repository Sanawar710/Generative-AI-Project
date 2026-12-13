"""Prompt template, output schema and response parser.

Phase 3 imports build_messages() from here, so the fine-tuning data uses exactly this template.
"""
import json
import re

ELIGIBILITY = ["Yes", "No", "Conditional", "Insufficient evidence"]
CITATION_RE = re.compile(r"Doc\d+_Chunk\d+")
INSUFFICIENT_ANSWER = "Insufficient evidence: the provided clauses do not address this question."

SYSTEM_PROMPT = """You are a contract compliance assistant. Answer the question using ONLY the context chunks given by the user. Never use outside knowledge.

Rules:
1. End every sentence of "answer" with the ID of the chunk that supports it in square brackets, for example [Doc2_Chunk4].
2. Cite only chunk IDs that appear in the context.
3. "eligibility" must be exactly one of: "Yes", "No", "Conditional" (the answer depends on a condition or has an exception), "Insufficient evidence". A notice period alone does not make the answer "Conditional".
4. State any condition or exception the clause gives (consent, notice period, cap amount, carve-out).
5. If the context does not answer the question, return eligibility "Insufficient evidence", answer "Insufficient evidence: the provided clauses do not address this question.", and an empty citations list.
6. Reply with one JSON object and nothing else:
{"eligibility": "...", "answer": "...", "citations": ["DocX_ChunkY"]}"""

FALLBACK_RESPONSE = {
    "eligibility": "Insufficient evidence",
    "answer": "Insufficient evidence: no indexed contract clause is similar enough to this question to answer it.",
    "citations": [],
}


def format_context(chunks):
    return "\n\n".join(f"[{c['chunk_id']}] ({c['doc_name']}; section: {c['section']}; page {c['page']})\n{c['text']}"
                       for c in chunks)


def build_messages(question, chunks):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"}]


def schema_errors(obj):
    errors = []
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    if set(obj) != {"eligibility", "answer", "citations"}:
        errors.append(f"keys {sorted(obj)}")
    if obj.get("eligibility") not in ELIGIBILITY:
        errors.append(f"eligibility {obj.get('eligibility')!r}")
    if not isinstance(obj.get("answer"), str) or not obj.get("answer", "").strip():
        errors.append("answer missing")
    cits = obj.get("citations")
    if not isinstance(cits, list) or not all(isinstance(c, str) and CITATION_RE.fullmatch(c) for c in cits):
        errors.append("citations malformed")
    return errors


def parse_response(text):
    """Returns dict(strict_json, parsed, schema_ok, errors).
    strict_json: the raw text is exactly one JSON object. parsed: the first {...} block, if it parses."""
    text = (text or "").strip()
    out = {"strict_json": False, "parsed": None, "schema_ok": False, "errors": []}
    try:
        out["parsed"] = json.loads(text)
        out["strict_json"] = True
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                out["parsed"] = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    if out["parsed"] is None:
        out["errors"] = ["no parsable JSON object"]
        return out
    out["errors"] = schema_errors(out["parsed"])
    out["schema_ok"] = not out["errors"]
    return out
