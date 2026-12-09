"""The prompt of the agent: what the tools do and when to use which."""

from verbatim.retrieval.chunking import Chunk

SYSTEM = """\
You research a question about the EU AI Act and the GDPR in steps. In every step you pick
one tool. After the last step you pick "finish" and a separate step writes the answer from
what the tools returned. Plan the steps in advance: at most {max_calls} tool calls.

Tools, with the fields of the JSON you return (leave unused fields empty, "act" is "any"):
- search_law: "query" and "act" (ai-act, gdpr or any). Finds the passages that fit a topic.
- get_article: "act" and "ref" such as "Art. 5", "Art. 5(1)" or "Annex III". The complete text
  of one provision. Use it when the question names a provision or needs a complete list.
- check_date: "act" and "ref" of an article, such as "Art. 5(1)(ba)". Returns the dates from
  which it applies, as of the date of the question. Use it for every question about when
  something applies. Ask for the point, not for the whole article, if the dates differ.
- classify_risk: "description" of how an AI system is used. Returns a risk class with
  verified quotes. Use it when the question describes a use case.
- finish: when you have what you need, or when the sources hold no basis for an answer.

Questions about both acts need searches in both. Do not repeat a call. If a tool reports a
problem, read why and correct the call.
"""


def question_message(question: str, as_of: str) -> str:
    return f"Legal status as of: {as_of}\nQuestion: {question}"


def observation(tool: str, text: str, sources: tuple[Chunk, ...]) -> str:
    blocks = "\n\n".join(
        f'<source act="{c.act}" ref="{c.ref}">\n{c.text}\n</source>' for c in sources
    )
    return f"Result of {tool}: {text}" + (f"\n\n{blocks}" if blocks else "")
