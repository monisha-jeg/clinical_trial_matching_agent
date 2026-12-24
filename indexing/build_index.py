"""Build the BM25 (keyword) and embedding indexes from data/trials.db.

Each trial becomes one summary chunk plus one chunk per eligibility criterion,
with inclusion and exclusion criteria labelled separately. The indexes are saved
to data/bm25 and data/vectors. Run put_data_in_sqlite.py first.
"""
import re
import sqlite3
from pathlib import Path

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever

# Build paths from this file's location (repo root is one level above indexing/)
# so the script works from any directory
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

MAX_TRIALS = 500  # start small, raise later

# A section heading, with any text that follows it on the same line. Matches
# "Inclusion Criteria", "Key Exclusion Criteria:", "Inclusion Criteria for Step 1:"
# and "Inclusion Criteria: age 18 or older", but not "Inclusion/exclusion criteria".
HEADING = re.compile(
    r"^\W*(?:(?!(?:and|or|inclusion|exclusion)\b)[\w-]+\s+){0,3}?(inclusion|exclusion)"
    r"(?:\s+criteria)?(?:\s*$|\s*:+\s*(.*)$"
    r"|(?<=criteria)\s*(?:[-(]|for\b|at\b|include\b|will\b|assessed\b)[^:.]{0,80}(?::+\s*(.*))?$)",
    re.I,
)
# The same headings in the middle of a paragraph, right after a sentence ends
INLINE_HEADING = re.compile(r"(?<=[.;)])\s+(?=(?:Inclusion|Exclusion) Criteria\s*:)", re.I)

# Older cancer trials use a fixed template with these headings instead of
# inclusion/exclusion. Its lines are all requirements the patient must meet
# ("No prior chemotherapy"), so they count as inclusion criteria.
TEMPLATE_MARK = "DISEASE CHARACTERISTICS:"
TEMPLATE_HEADING = re.compile(
    r"\s*\b((?:DISEASE|PATIENT) CHARACTERISTICS|PRIOR CONCURRENT THERAPY"
    r"|(?:Age|Sex|Menopausal status|Performance status|Life expectancy|Hematopoietic"
    r"|Hepatic|Renal|Cardiovascular|Pulmonary|Other|Biologic therapy|Chemotherapy"
    r"|Endocrine therapy|Radiotherapy|Surgery)(?=:)):?\s*"
)
# Template lines that say nothing about eligibility
FILLER = re.compile(r"(?:not specified|see (?:\w+ ){1,2}(?:characteristics|therapy))\.?", re.I)

def split_criteria(text):
    """Return (section, category, criterion) tuples from raw eligibility text.

    category is the template sub-heading ("Renal", "Age"), or "" if there is none.
    """
    is_template = TEMPLATE_MARK in text
    # Criteria that appear before any heading stay "unspecified"
    section, category, out = "inclusion" if is_template else "unspecified", "", []
    text = INLINE_HEADING.sub("\n\n", text)
    if is_template:
        # Put each template heading in its own block
        text = TEMPLATE_HEADING.sub(r"\n\n\1:\n\n", text)
    # Put a break before each bullet, then split on blank lines
    text = re.sub(r"\n\s*(?=(?:[-*•]|\d+[.)])\s)", "\n\n", text)
    for block in re.split(r"\n\s*\n", text):
        # Collapse the line wrapping and indentation inside a block
        line = " ".join(block.split())
        heading = HEADING.match(line)
        if heading:
            section, category = heading.group(1).lower(), ""
            line = heading.group(2) or heading.group(3) or ""
            # "Subjects must:" only introduces the list below it
            if line.endswith(":"):
                continue
        elif is_template and TEMPLATE_HEADING.fullmatch(line):
            category = line.rstrip(":").capitalize()
            continue
        # Drop the bullet or number, keeping only the criterion text
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)
        # Skip filler and blocks with no letters or digits
        if re.search(r"\w", line) and not FILLER.fullmatch(line):
            out.append((section, category, line))
    return out

def make_node(nct_id, title, section, category, index, text):
    """Wrap one chunk in a TextNode whose metadata points back to its trial."""
    return TextNode(
        id_=f"{nct_id}-{section}-{index}",
        text=text,
        metadata={
            "nct_id": nct_id,
            "title": title,
            "section_type": section,
            "category": category,
            "criterion_index": index,
        },
        # Search on the title, category and text only, not on IDs and labels
        excluded_embed_metadata_keys=["nct_id", "section_type", "criterion_index"],
    )

# Index only trials that have judgments, since only those can be evaluated
db = sqlite3.connect(DATA_DIR / "trials.db")
rows = db.execute("""
    SELECT nct_id, brief_title, condition, summary, eligibility_criteria
    FROM trials
    WHERE nct_id IN (SELECT nct_id FROM judgments)
    ORDER BY nct_id LIMIT ?
""", (MAX_TRIALS,)).fetchall()

# One summary chunk per trial, then one chunk per criterion
nodes = []
for nct_id, title, condition, summary, eligibility in rows:
    overview = f"Conditions: {condition}\n{' '.join(summary.split())}"
    nodes.append(make_node(nct_id, title, "summary", "", 0, overview))
    for i, (section, category, text) in enumerate(split_criteria(eligibility)):
        nodes.append(make_node(nct_id, title, section, category, i, text))

# Chunk counts per section; a high "unspecified" count means headings were missed
print("Trials:", len(rows), "Chunks:", len(nodes))
for section in ("summary", "inclusion", "exclusion", "unspecified"):
    print(" ", section, sum(n.metadata["section_type"] == section for n in nodes))

# Keyword index
BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=10).persist(str(DATA_DIR / "bm25"))

# Embedding index (search_trials.py must use the same model)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
index = VectorStoreIndex(nodes, show_progress=True)
index.storage_context.persist(str(DATA_DIR / "vectors"))
print("Saved both indexes")
