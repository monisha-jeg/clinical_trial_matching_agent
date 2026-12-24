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

# Matches a line that is only a section heading, such as "Inclusion Criteria:" or
# "Key Exclusion Criteria", allowing up to three words before the keyword
HEADING = re.compile(
    r"^\W*(?:[\w/-]+\s+){0,3}?(inclusion|exclusion)(?:\s+criteria)?\s*:?\s*$", re.I
)

def split_criteria(text):
    """Return (section, criterion) pairs from raw eligibility text."""
    # Criteria that appear before any heading stay "unspecified"
    section, out = "unspecified", []
    # Put a break before each bullet, then split on blank lines
    text = re.sub(r"\n\s*(?=(?:[-*•]|\d+[.)])\s)", "\n\n", text)
    for block in re.split(r"\n\s*\n", text):
        # Collapse the line wrapping and indentation inside a block
        line = " ".join(block.split())
        heading = HEADING.match(line)
        if heading:
            section = heading.group(1).lower()
            continue
        # Drop the bullet or number, keeping only the criterion text
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)
        if line:
            out.append((section, line))
    return out

def make_node(nct_id, title, section, index, text):
    """Wrap one chunk in a TextNode whose metadata points back to its trial."""
    return TextNode(
        id_=f"{nct_id}-{section}-{index}",
        text=text,
        metadata={
            "nct_id": nct_id,
            "title": title,
            "section_type": section,
            "criterion_index": index,
        },
        # Search on the title and text only, not on IDs and labels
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
    nodes.append(make_node(nct_id, title, "summary", 0, overview))
    for i, (section, text) in enumerate(split_criteria(eligibility)):
        nodes.append(make_node(nct_id, title, section, i, text))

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
