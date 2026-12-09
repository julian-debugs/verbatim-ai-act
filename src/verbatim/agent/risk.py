"""Classify a described use of an AI system by reading the provisions that decide it.

The model reads Article 5(1), Article 6, Annex III and Article 50 in full and names a class
with the passages that support it. A class stands only if at least one of its quotes passes the
citation check, otherwise the result is "unclear". The class is a reading of the text and not
a legal conclusion.
"""

import json
from dataclasses import dataclass
from typing import Any

from verbatim.answering.pipeline import Model
from verbatim.evaluation.testset import Corpus, GoldRef
from verbatim.llm.client import Messages
from verbatim.retrieval.chunking import ACT_NAMES, render_blocks
from verbatim.validation.citations import CheckedCitation, check_citation
from verbatim.validation.schema import ANSWER_SCHEMA, InvalidAnswerError, parse_draft

CLASSES = ("prohibited", "high_risk", "transparency", "minimal", "unclear")
# The provisions that decide the class, in the order of the AI Act.
PROVISIONS = (
    ("ai-act", "Art. 5(1)"),
    ("ai-act", "Art. 6"),
    ("ai-act", "Annex III"),
    ("ai-act", "Art. 50"),
)
RISK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_class": {"type": "string", "enum": list(CLASSES)},
        "statements": ANSWER_SCHEMA["properties"]["statements"],
    },
    "required": ["risk_class", "statements"],
    "additionalProperties": False,
}
SYSTEM = """\
You decide which risk class of the EU AI Act a described use of an AI system falls into,
using only the provisions in the message.

Classes: "prohibited" (Article 5), "high_risk" (Article 6 and Annex III), "transparency"
(Article 50), "minimal" (none of them applies) and "unclear" (the description does not
decide it, or you are not sure).

Return JSON with "risk_class" and "statements". Each statement is one short reason, with at
least one citation: "act" and "ref" copied from the source tag and a "quote" copied character
by character from one line of that source. Leave out line labels such as (1)(a) and never
reword a quote. Look at the exceptions in Article 6(3) and in Annex III before you answer
"high_risk".
"""


@dataclass(frozen=True, slots=True)
class RiskResult:
    risk_class: str
    basis: tuple[tuple[str, CheckedCitation], ...]  # (reason, verified citation)


def _messages(description: str, as_of: str, corpus: Corpus) -> Messages:
    sources: list[str] = []
    for act, ref in PROVISIONS:
        hit = corpus.lookup(GoldRef(act, ref), as_of)
        sources.append(
            f'<source act="{act}" ref="{ref}">\n{ACT_NAMES[act]}, {ref}\n'
            f"{render_blocks(hit.blocks)}\n</source>"
        )
    user = "\n\n".join(sources) + f"\n\nUse of the AI system: {description}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def classify(description: str, as_of: str, corpus: Corpus, model: Model) -> RiskResult:
    completion = model.complete(_messages(description, as_of, corpus), RISK_SCHEMA)
    try:
        data: Any = json.loads(completion.content)
        klass = data["risk_class"]
        draft = parse_draft(json.dumps({"answerable": True, "statements": data["statements"]}))
    except (ValueError, KeyError, TypeError, InvalidAnswerError):
        return RiskResult("unclear", ())
    basis: list[tuple[str, CheckedCitation]] = []
    for statement in draft.statements:
        for citation in statement.citations:
            checked = check_citation(citation, corpus, as_of)
            if checked.problem is None:
                basis.append((statement.text, checked))
    if klass not in CLASSES or not basis:
        return RiskResult("unclear", ())
    return RiskResult(klass, tuple(basis))
