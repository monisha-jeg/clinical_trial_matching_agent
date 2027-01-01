"""Bring the BM25 and embedding indexes up to date with data/trials.db.

SQLite is the source of truth: this compares its trials with the index, and
embeds only the chunks that are new or whose text changed. If it is interrupted,
run it again and it carries on. It never removes a trial from the index.

To add trials, load them with put_trials_in_sqlite.py (and any new patients with
put_patients_in_sqlite.py), then run this. By default it adds only trials that
have judgments, since only those can be evaluated.

Usage:
  python indexing/update_index.py
  python indexing/update_index.py --dry-run          # only show what would change
  python indexing/update_index.py --all-trials       # also add trials without judgments
"""
import argparse
import sqlite3

import lancedb
from llama_index.core.schema import TextNode

from indexing.build_index import add_embeddings, save_bm25_index
from indexing.chunking import TrialText, make_trial_nodes
from retrieval.models import DATA_DIR, VECTOR_TABLE

# The parts of a chunk that get embedded: title, category, text
ChunkContent = tuple[str, str, str]

READ_BATCH: int = 10_000    # chunks read from LanceDB at a time
DELETE_BATCH: int = 1_000   # chunk IDs per delete, to keep each command short


def read_indexed_chunks(database: lancedb.DBConnection) -> dict[str, ChunkContent]:
    """Return {chunk_id: content} for every chunk in the embedding index."""
    indexed: dict[str, ChunkContent] = {}
    if VECTOR_TABLE not in database.list_tables().tables:
        return indexed

    # Fetch only the columns needed, as the embeddings are large
    columns = {
        "id": "id",
        "title": "metadata.title",
        "category": "metadata.category",
        "text": "text",
    }
    query = database.open_table(VECTOR_TABLE).search().select(columns)
    for batch in query.to_batches(batch_size=READ_BATCH):
        for chunk in batch.to_pylist():
            indexed[chunk["id"]] = (chunk["title"], chunk["category"], chunk["text"])
    return indexed


def get_trial_id(chunk_id: str) -> str:
    """Return the trial a chunk belongs to: "NCT001-summary-0" gives "NCT001"."""
    return chunk_id.split("-")[0]


def read_trials(
    db: sqlite3.Connection, indexed_trials: set[str], all_trials: bool
) -> list[TrialText]:
    """Return the trials that should be in the index."""
    judged_trials: set[str] = set()
    for (nct_id,) in db.execute("SELECT DISTINCT nct_id FROM judgments"):
        judged_trials.add(nct_id)

    trials: list[TrialText] = []
    rows = db.execute("""
        SELECT nct_id, brief_title, condition, summary, eligibility_criteria
        FROM trials
        ORDER BY nct_id
    """)
    for trial in rows:
        nct_id = trial[0]
        # Keep trials that are already indexed, so nothing is ever dropped
        if all_trials or nct_id in judged_trials or nct_id in indexed_trials:
            trials.append(trial)
    return trials


def delete_chunks(database: lancedb.DBConnection, chunk_ids: list[str]) -> None:
    """Delete these chunks from the embedding index."""
    table = database.open_table(VECTOR_TABLE)
    for start in range(0, len(chunk_ids), DELETE_BATCH):
        batch = chunk_ids[start : start + DELETE_BATCH]
        quoted_ids: list[str] = []
        for chunk_id in batch:
            quoted_ids.append(f"'{chunk_id}'")
        table.delete(f"id IN ({', '.join(quoted_ids)})")


def count_covered_patients(db: sqlite3.Connection, indexed_trials: set[str]) -> dict[int, int]:
    """Return {year: patients whose judged trials are all in the index}."""
    # Patients are search queries, so they are never indexed themselves. What
    # matters is whether the trials they were judged against can be found.
    missing_patients: set[str] = set()
    for patient_id, nct_id in db.execute("SELECT patient_id, nct_id FROM judgments"):
        if nct_id not in indexed_trials:
            missing_patients.add(patient_id)

    covered: dict[int, int] = {}
    for patient_id, year in db.execute("SELECT patient_id, year FROM patients ORDER BY year"):
        covered.setdefault(year, 0)
        if patient_id not in missing_patients:
            covered[year] += 1
    return covered


def main() -> None:
    """Compare SQLite with the index, then add whatever is missing or changed."""
    parser = argparse.ArgumentParser(description="Add new and changed trials to the indexes.")
    parser.add_argument("--dry-run", action="store_true", help="only show what would change")
    parser.add_argument("--all-trials", action="store_true",
                        help="also add trials without judgments")
    args = parser.parse_args()

    # 1. Read what is indexed now
    database = lancedb.connect(DATA_DIR / "lancedb")
    indexed_chunks = read_indexed_chunks(database)
    old_trials: set[str] = set()
    for chunk_id in indexed_chunks:
        old_trials.add(get_trial_id(chunk_id))
    print(f"In the index: {len(old_trials)} trials, {len(indexed_chunks)} chunks")

    # 2. Chunk every trial that should be indexed. This is quick, and BM25 needs
    # all the chunks anyway
    db = sqlite3.connect((DATA_DIR / "trials.db").as_uri() + "?mode=ro", uri=True)
    trials = read_trials(db, old_trials, args.all_trials)
    all_nodes: list[TextNode] = []
    for trial in trials:
        all_nodes.extend(make_trial_nodes(trial))

    # 3. Find the chunks that are new, and those that no longer match SQLite
    nodes_to_embed: list[TextNode] = []
    unchanged_ids: set[str] = set()
    for node in all_nodes:
        content = (node.metadata["title"], node.metadata["category"], node.text)
        if indexed_chunks.get(node.node_id) == content:
            unchanged_ids.add(node.node_id)
        else:
            nodes_to_embed.append(node)

    stale_ids: list[str] = []
    for chunk_id in indexed_chunks:
        if chunk_id not in unchanged_ids:
            stale_ids.append(chunk_id)

    # A trial that was already indexed counts as changed if any chunk differs
    new_trials: set[str] = set()
    changed_trials: set[str] = set()
    for node in nodes_to_embed:
        nct_id = node.metadata["nct_id"]
        if nct_id in old_trials:
            changed_trials.add(nct_id)
        else:
            new_trials.add(nct_id)
    for chunk_id in stale_ids:
        changed_trials.add(get_trial_id(chunk_id))

    print(f"New trials: {len(new_trials)}")
    print(f"Changed or incomplete trials: {len(changed_trials)}")
    print(f"Chunks to embed: {len(nodes_to_embed)}, chunks to delete: {len(stale_ids)}")
    if args.dry_run:
        print("Dry run: nothing was changed")
        return

    # 4. Update the embeddings. Old versions go first, so no chunk is in there twice
    if stale_ids:
        delete_chunks(database, stale_ids)
    if nodes_to_embed:
        add_embeddings(nodes_to_embed, database)
        # Merge the many small files that adding in batches leaves behind
        database.open_table(VECTOR_TABLE).optimize()

    # 5. Rebuild BM25 in full, because its scores depend on word counts across all
    # chunks. Do it even if no embeddings changed, in case an earlier run stopped here
    save_bm25_index(all_nodes)

    # 6. Check the result and report it
    chunk_count = database.open_table(VECTOR_TABLE).count_rows()
    if chunk_count != len(all_nodes):
        raise SystemExit(f"Expected {len(all_nodes)} chunks but found {chunk_count}. Run this again.")

    print(f"\nTrials added: {len(new_trials)}, updated: {len(changed_trials)}")
    print(f"Now in the index: {len(trials)} trials, {chunk_count} chunks")

    trials_now: set[str] = set()
    for trial in trials:
        trials_now.add(trial[0])
    covered_before = count_covered_patients(db, old_trials)
    covered_now = count_covered_patients(db, trials_now)
    print("Patients with all their judged trials indexed:")
    for year, count in covered_now.items():
        print(f"  {year}: {count} (added: {count - covered_before[year]})")
    db.close()


if __name__ == "__main__":
    main()
