import json

import pytest

from verbatim.validation.schema import Citation, InvalidAnswerError, parse_draft

VALID = {
    "answerable": True,
    "statements": [{"text": "A.", "citations": [{"act": "gdpr", "ref": "Art. 1", "quote": "q"}]}],
}


def test_parses_a_valid_answer() -> None:
    draft = parse_draft(json.dumps(VALID))
    assert draft.answerable
    assert draft.statements[0].citations == (Citation("gdpr", "Art. 1", "q"),)


@pytest.mark.parametrize(
    "content",
    [
        "Sorry, I cannot.",
        "[]",
        "{}",
        '{"answerable": "yes", "statements": []}',
        '{"answerable": true, "statements": [{"text": "A."}]}',
        '{"answerable": true, "statements": [{"text": 1, "citations": []}]}',
    ],
)
def test_rejects_other_content(content: str) -> None:
    with pytest.raises(InvalidAnswerError):
        parse_draft(content)
