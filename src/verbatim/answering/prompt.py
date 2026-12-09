"""The prompt of the RAG baseline."""

from verbatim.llm.client import Messages
from verbatim.retrieval.chunking import Chunk

SYSTEM = """\
You answer questions about the EU AI Act and the GDPR, using only the sources in the message.

Return JSON with "answerable" and "statements".
- Each statement is one short claim in your own words that helps to answer the question.
- Each statement has at least one citation with "act" and "ref" copied from the source tag and
  a "quote" copied character by character from that source.
- A quote is one continuous passage from one line. Leave out labels such as (1)(a) at the
  start of a line. Never shorten a quote with dots and never reword it.
- If the question assumes something false, say so and cite what the law does provide.
- If the sources give no basis for an answer, set "answerable" to false and "statements" to [].
"""


def build_messages(
    question: str, as_of: str, chunks: list[Chunk], notes: tuple[str, ...] = ()
) -> Messages:
    sources = "\n\n".join(
        f'<source act="{c.act}" ref="{c.ref}">\n{c.context}\n{c.text}\n</source>' for c in chunks
    )
    tool_notes = ""
    if notes:
        tool_notes = "\n\nNotes from the tools (not sources, do not quote them):\n" + "\n".join(
            f"- {note}" for note in notes
        )
    user = f"{sources}{tool_notes}\n\nLegal status as of: {as_of}\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
