"""Split trials into the chunks that get indexed.

Each trial becomes one summary chunk plus one chunk per eligibility criterion,
with inclusion and exclusion criteria labelled separately. Shared by
build_index.py and update_index.py, so both split a trial the same way. This is
not a script to run on its own.
"""
import re
from typing import NamedTuple

from llama_index.core.schema import TextNode

# The columns of the trials table that end up in the index, in this order:
# nct_id, brief_title, condition, summary, eligibility_criteria
TrialText = tuple[str, str, str, str, str]

# A bullet or list number at the start of a line, such as "-", "*", "1." or "2)"
BULLET: str = r"(?:[-*•]|\d+[.)])"

# A section heading, with any text that follows it on the same line. Matches
# "Inclusion Criteria", "Key Exclusion Criteria:", "Inclusion Criteria for Step 1:"
# and "Inclusion Criteria: age 18 or older", but not "Inclusion/exclusion criteria".
# re.VERBOSE ignores the spaces and comments inside the pattern.
HEADING: re.Pattern[str] = re.compile(
    r"""
    ^\W*                                              # bullets or other symbols
    (?: (?!(?:and|or|inclusion|exclusion)\b) [\w-]+\s+ ){0,3}?   # up to 3 words ("Key")
    (?P<section> inclusion | exclusion )
    (?: \s+criteria )?
    (?:
        \s*$                                          # nothing else on the line
        |
        \s*:+\s* (?P<text_after_colon> .* )$          # "Inclusion Criteria: age 18"
        |
        (?<=criteria)\s*                              # "Inclusion Criteria for Step 1: ..."
        (?: [-(] | for\b | at\b | include\b | will\b | assessed\b )
        [^:.]{0,80}
        (?: :+\s* (?P<text_after_qualifier> .* ) )?$
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# The space before a heading that sits in the middle of a paragraph, right after
# a sentence ends: "...informed consent. Exclusion Criteria: ..."
SPACE_BEFORE_INLINE_HEADING: re.Pattern[str] = re.compile(
    r"(?<=[.;)])\s+(?=(?:Inclusion|Exclusion) Criteria\s*:)", re.IGNORECASE
)

# Older cancer trials use a fixed template with these headings instead of
# inclusion/exclusion. Its lines are all requirements the patient must meet
# ("No prior chemotherapy"), so they count as inclusion criteria.
TEMPLATE_MARK: str = "DISEASE CHARACTERISTICS:"
TEMPLATE_MAIN_HEADINGS: list[str] = [
    "DISEASE CHARACTERISTICS",
    "PATIENT CHARACTERISTICS",
    "PRIOR CONCURRENT THERAPY",
]
TEMPLATE_SUB_HEADINGS: list[str] = [
    "Age",
    "Sex",
    "Menopausal status",
    "Performance status",
    "Life expectancy",
    "Hematopoietic",
    "Hepatic",
    "Renal",
    "Cardiovascular",
    "Pulmonary",
    "Other",
    "Biologic therapy",
    "Chemotherapy",
    "Endocrine therapy",
    "Radiotherapy",
    "Surgery",
]
# Sub-headings are ordinary words, so they only count when a colon follows
MAIN_HEADING_CHOICES: str = "|".join(TEMPLATE_MAIN_HEADINGS)
SUB_HEADING_CHOICES: str = "|".join(TEMPLATE_SUB_HEADINGS)
TEMPLATE_HEADING: re.Pattern[str] = re.compile(
    rf"\s*\b(?P<heading>{MAIN_HEADING_CHOICES}|(?:{SUB_HEADING_CHOICES})(?=:)):?\s*"
)

# Template lines that say nothing about eligibility: "Not specified" and
# "See Disease Characteristics"
FILLER: re.Pattern[str] = re.compile(
    r"(?:not specified|see (?:\w+ ){1,2}(?:characteristics|therapy))\.?", re.IGNORECASE
)


class Criterion(NamedTuple):
    """One eligibility criterion and where it came from."""

    section: str   # "inclusion", "exclusion" or "unspecified"
    category: str  # template sub-heading such as "Renal", or "" if there is none
    text: str


def split_into_blocks(text: str, is_template: bool) -> list[str]:
    """Split eligibility text so each heading and each bullet is its own block."""
    # Blank lines separate blocks, so add one wherever a new block should start
    text = SPACE_BEFORE_INLINE_HEADING.sub("\n\n", text)
    if is_template:
        text = TEMPLATE_HEADING.sub(r"\n\n\g<heading>:\n\n", text)
    text = re.sub(rf"\n\s*(?={BULLET}\s)", "\n\n", text)

    blocks: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        # Collapse the line wrapping and indentation inside a block
        words = block.split()
        blocks.append(" ".join(words))
    return blocks


def is_criterion(text: str) -> bool:
    """Return whether a block says something about eligibility."""
    has_letters_or_digits = re.search(r"\w", text) is not None
    is_filler = FILLER.fullmatch(text) is not None
    return has_letters_or_digits and not is_filler


def split_criteria(text: str) -> list[Criterion]:
    """Split raw eligibility text into criteria, labelled by section."""
    is_template = TEMPLATE_MARK in text

    # The section and category apply to every block until the next heading
    if is_template:
        section = "inclusion"
    else:
        section = "unspecified"
    category = ""

    criteria: list[Criterion] = []
    for block in split_into_blocks(text, is_template):
        # A template heading sets the category for the blocks below it
        if is_template and TEMPLATE_HEADING.fullmatch(block):
            category = block.rstrip(":").capitalize()
            continue

        # An inclusion/exclusion heading sets the section for the blocks below it
        heading = HEADING.match(block)
        if heading:
            section = heading["section"].lower()
            category = ""
            # Keep any criterion that shares the line with the heading
            block = heading["text_after_colon"] or heading["text_after_qualifier"] or ""
            # "Subjects must:" only introduces the list below it
            if block.endswith(":"):
                continue

        # Drop the bullet or number, keeping only the criterion text
        criterion_text = re.sub(rf"^{BULLET}\s+", "", block)
        if is_criterion(criterion_text):
            criteria.append(Criterion(section, category, criterion_text))
    return criteria


def make_node(
    nct_id: str, title: str, section: str, category: str, index: int, text: str
) -> TextNode:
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


def make_trial_nodes(trial: TrialText) -> list[TextNode]:
    """Return all chunks of one trial: its summary, then each criterion."""
    nct_id, title, condition, summary, eligibility = trial

    # Collapse the line wrapping and indentation in the summary
    clean_summary = " ".join(summary.split())
    overview = f"Conditions: {condition}\n{clean_summary}"

    nodes = [make_node(nct_id, title, "summary", "", 0, overview)]
    for i, criterion in enumerate(split_criteria(eligibility)):
        node = make_node(nct_id, title, criterion.section, criterion.category, i, criterion.text)
        nodes.append(node)
    return nodes
