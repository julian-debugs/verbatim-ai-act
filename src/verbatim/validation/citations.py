"""Check a citation against the legal text, without any language model.

A citation passes if the reference names exactly one provision of the text in force and the
quote appears word for word inside it. Only whitespace, quotation marks and dashes may differ
(`fold_for_match`), and a leading label such as "(1)(a)" is dropped if the cited text has it,
because labels are stored apart from the wording.

The check proves that the quoted words are in the law. It does not prove that they support the
statement they are attached to.
"""

import re
from dataclasses import dataclass, replace

from verbatim.evaluation.testset import ACTS, Corpus, GoldRef
from verbatim.ingestion.models import Block
from verbatim.ingestion.normalize import fold_for_match
from verbatim.validation.schema import Citation

MIN_QUOTE_WORDS = 3  # shorter quotes such as "the system" match almost anywhere


@dataclass(frozen=True, slots=True)
class CheckedCitation:
    citation: Citation  # with the reference spelled as the corpus writes it
    problem: str | None
    url: str = ""
    version_date: str = ""


def _without_label(quote: str, blocks: tuple[Block, ...]) -> str:
    labels = {"".join(f"({p})" for p in block.path) for block in blocks if block.path}
    for label in labels:
        if quote.lstrip().startswith(f"{label} "):
            return quote.lstrip().removeprefix(label).lstrip()
    return quote


def check_citation(citation: Citation, corpus: Corpus, as_of: str) -> CheckedCitation:
    if citation.act not in ACTS:
        return CheckedCitation(citation, f"unknown act {citation.act!r}")
    ref = corpus.spelling(GoldRef(citation.act, citation.ref), as_of)
    citation = replace(citation, ref=ref.ref)
    if problem := corpus.problem(ref, as_of):
        return CheckedCitation(citation, problem)
    hit = corpus.lookup(ref, as_of)
    citation = replace(citation, quote=_without_label(citation.quote, hit.blocks))
    quote = fold_for_match(citation.quote)
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return CheckedCitation(citation, f"quote has fewer than {MIN_QUOTE_WORDS} words")
    text = fold_for_match(" ".join(block.text for block in hit.blocks))
    # The quote must start and end at a word boundary.
    if not re.search(rf"(?<!\w){re.escape(quote)}(?!\w)", text):
        return CheckedCitation(citation, "quote is not in the cited text")
    return CheckedCitation(citation, None, hit.url, hit.version_date)
