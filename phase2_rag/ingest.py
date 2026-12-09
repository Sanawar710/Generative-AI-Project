"""Ingestion: select contracts, clean artifacts, detect sections and pages, chunk with overlap.

Every word keeps its character offsets in the ORIGINAL CUAD text, so each chunk knows the
exact [char_start, char_end) range it covers. This is what lets build_eval_set.py map a CUAD
answer span to the chunk(s) that contain it without any fuzzy matching.
"""
import json
import random
import re
from dataclasses import dataclass

from phase2_rag import config as C

FOOTER_RE = re.compile(r"^Source:\s.+$")                      # EDGAR footer: "Source: LOHA CO. LTD., F-1, 12/9/2019"
PAGE_RE = re.compile(r"^(?:-\s*\d{1,3}\s*-|[Pp]age\s+\d{1,3}(?:\s+of\s+\d{1,3})?|\d{1,3})$")   # "- 3 -", "Page 3 of 9", "3"
NUMBERED_HEADING_RE = re.compile(r"^(?:ARTICLE|Article|SECTION|Section)\s+[0-9IVXLC]+\b|^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z]")
CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 ,&/'()-]{3,60}$")                # "RECITALS", "TERMINATION"


@dataclass
class Word:
    text: str
    start: int        # char offset in the original CUAD context
    end: int
    page: int
    section: str
    line_end: bool    # last word on its line (needed for de-hyphenation)


def display_name(title):
    """'LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT' -> 'LIMEENERGYCO Distributor Agreement'."""
    if "_" not in title:                                       # e.g. 'LECLANCHÉ S.A. - JOINT DEVELOPMENT ... AGREEMENT'
        company, _, kind = title.partition(" - ")
    else:
        company, last = title.split("_")[0], title.split("_")[-1]
        kind = last.rsplit("-", 1)[-1] if "EX" in last else last   # drop the exhibit code 'EX-10.(XIV)-'
    return f"{company.strip()} {kind.strip().title()}"


def heading_label(line):
    if NUMBERED_HEADING_RE.match(line) or (CAPS_HEADING_RE.match(line) and len(line.split()) <= 8):
        return " ".join(line.split()[:8])[:60]
    return None


def count_page_markers(context):
    return sum(bool(PAGE_RE.match(line.strip())) for line in context.split("\n"))


def parse_words(context):
    """Clean one contract and return its words with offsets, page and section. Also returns artifact counts."""
    words, page, section = [], 1, "Preamble"
    stats = {"footer_lines": 0, "page_lines": 0, "dehyphenated": 0}
    for m in re.finditer(r"[^\n]*", context):                 # one match per line, with offsets
        line = m.group(0).strip()
        if not line:
            continue
        if FOOTER_RE.match(line):
            stats["footer_lines"] += 1
            continue
        if PAGE_RE.match(line):                                # a page-number line closes the current page
            stats["page_lines"] += 1
            page += 1
            continue
        section = heading_label(line) or section
        tokens = list(re.finditer(r"\S+", m.group(0)))
        for j, t in enumerate(tokens):
            words.append(Word(t.group(), m.start() + t.start(), m.start() + t.end(), page, section,
                              line_end=(j == len(tokens) - 1)))
    # de-hyphenate words split across lines: "agree-" + "ment" -> "agreement"
    merged = []
    for w in words:
        prev = merged[-1] if merged else None
        if prev and prev.line_end and prev.text.endswith("-") and len(prev.text) > 1 and w.text[:1].islower():
            prev.text, prev.end, prev.line_end = prev.text[:-1] + w.text, w.end, w.line_end
            stats["dehyphenated"] += 1
        else:
            merged.append(w)
    return merged, stats


def group_sections(words, min_section_words):
    """Consecutive words with the same section label; tiny sections are merged into the next one."""
    sections = []
    for w in words:
        if sections and sections[-1][0] == w.section:
            sections[-1][1].append(w)
        else:
            sections.append((w.section, [w]))
    merged, carry = [], None
    for label, ws in sections:
        if carry:
            label, ws = carry[0], carry[1] + ws
            carry = None
        if len(ws) < min_section_words:
            carry = (label, ws)
        else:
            merged.append((label, ws))
    if carry:
        if merged:
            merged[-1] = (merged[-1][0], merged[-1][1] + carry[1])
        else:
            merged.append(carry)
    return merged


def chunk_contract(doc_num, title, words, chunk_words, overlap, min_section_words):
    """Sliding window inside each section: windows of `chunk_words`, consecutive windows share `overlap` words."""
    doc_id, name, chunks = f"Doc{doc_num}", display_name(title), []
    step = chunk_words - overlap
    for label, ws in group_sections(words, min_section_words):
        start = 0
        while True:
            piece = ws[start:start + chunk_words]
            pages = (piece[0].page, piece[-1].page)
            chunks.append({
                "chunk_id": f"{doc_id}_Chunk{len(chunks) + 1}", "doc_id": doc_id, "doc_name": name, "title": title,
                "section": label, "page": str(pages[0]) if pages[0] == pages[1] else f"{pages[0]}-{pages[1]}",
                "char_start": piece[0].start, "char_end": piece[-1].end,
                "text": " ".join(w.text for w in piece),
            })
            if start + chunk_words >= len(ws):
                break
            start += step
    return chunks


def embed_text(chunk):
    """Text that is embedded / BM25-indexed: a contextual header (contract + section) plus the chunk."""
    return f"{chunk['doc_name']} | {chunk['section']}\n{chunk['text']}"


def positive_categories(contract):
    return {qa["id"].split("__")[-1] for qa in contract["paragraphs"][0]["qas"] if qa["answers"]}


def load_cuad():
    with open(C.CUAD_JSON, encoding="utf-8") as f:
        return json.load(f)["data"]


def select_contracts(data):
    """Deterministic choice of the RAG corpus (sorted by title so Doc numbering is stable)."""
    candidates = []
    for c in data:
        ctx = c["paragraphs"][0]["context"]
        if (C.MIN_WORDS <= len(ctx.split()) <= C.MAX_WORDS and count_page_markers(ctx) >= C.MIN_PAGE_MARKERS
                and len(positive_categories(c) & set(C.EVAL_CATEGORIES)) >= C.MIN_EVAL_CATEGORIES):
            candidates.append(c)
    candidates.sort(key=lambda c: c["title"])
    chosen = random.Random(C.SELECTION_SEED).sample(candidates, C.N_CONTRACTS)
    return sorted(chosen, key=lambda c: c["title"])


def build_corpus(contracts, chunk_words=C.CHUNK_WORDS, overlap=C.CHUNK_OVERLAP, first_doc_num=1):
    """Returns (docs, chunks). docs: one metadata dict per contract; chunks: list of chunk dicts."""
    docs, chunks = [], []
    for i, c in enumerate(contracts):
        ctx = c["paragraphs"][0]["context"]
        words, stats = parse_words(ctx)
        doc_chunks = chunk_contract(first_doc_num + i, c["title"], words, chunk_words, overlap, C.MIN_SECTION_WORDS)
        chunks += doc_chunks
        docs.append({"doc_id": f"Doc{first_doc_num + i}", "title": c["title"], "doc_name": display_name(c["title"]),
                     "words": len(ctx.split()), "pages": words[-1].page, "chunks": len(doc_chunks),
                     "sections": len({ch["section"] for ch in doc_chunks}), **stats})
    return docs, chunks
