"""The interactive labelling helper, driven by scripted input."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from verbatim.evaluation.label import label_pass1, label_pass2, label_review, parse_candidates
from verbatim.evaluation.testset import CATEGORIES, Corpus, GoldRef, load_testset

ROOT = Path(__file__).parents[2]
CORPUS = Corpus.load(ROOT / "data" / "processed")

CANDIDATES = """# Candidate questions

Intro text.

## definition

1. How does the AI Act define an "AI system"?
2. Who is a "deployer"
   under the AI Act?

## dates

3. Since when do the prohibitions apply?
"""


def _script(*answers: str) -> Callable[[str], str]:
    """Answer prompts in order, then behave like Ctrl-D."""
    remaining = iter(answers)

    def ask(prompt: str) -> str:
        try:
            return next(remaining)
        except StopIteration:
            raise EOFError from None

    return ask


def _run1(directory: Path, *answers: str, **options: object) -> str:
    output: list[str] = []
    label_pass1(directory, CORPUS, _script(*answers), output.append, **options)  # pyright: ignore[reportArgumentType]
    return "\n".join(output)


# Enter = label, keep category, default date, one reference (confirmed), one required point,
# no optional point, no note, save.
LABEL = ("", "", "", "Art. 3(1)", "", "", "A machine-based system (Art. 3(1))", "", "", "", "")


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    (tmp_path / "candidates.md").write_text(CANDIDATES, encoding="utf-8")
    return tmp_path


def test_candidates_file_of_the_repo() -> None:
    path = ROOT / "eval" / "testset" / "labeling" / "candidates.md"
    candidates = parse_candidates(path.read_text("utf-8"))
    assert len(candidates) == 38
    assert {c.category for c in candidates} == set(CATEGORIES)
    assert candidates[3].text.endswith("for registration in the EU database?")  # wrapped line


def test_parse_candidates_joins_wrapped_lines() -> None:
    assert [(c.category, c.text) for c in parse_candidates(CANDIDATES)][1] == (
        "definition",
        'Who is a "deployer" under the AI Act?',
    )


def test_label_saves_one_question(directory: Path) -> None:
    _run1(directory, *LABEL, "q")
    [q] = load_testset(directory / "pass1.jsonl")
    assert (q.id, q.category, q.answerable, q.as_of) == ("q001", "definition", True, "2026-11-27")
    assert q.gold_refs == (GoldRef("ai-act", "Art. 3(1)"),)
    assert q.answer_points == ("A machine-based system (Art. 3(1))",)
    assert q.question == 'How does the AI Act define an "AI system"?'


def test_resume_continues_after_labelled_questions_and_keeps_lines(directory: Path) -> None:
    _run1(directory, *LABEL, "q")
    before = (directory / "pass1.jsonl").read_text("utf-8")
    output = _run1(directory, *LABEL, "q")
    assert 'Who is a "deployer"' in output
    assert (directory / "pass1.jsonl").read_text("utf-8").startswith(before)
    assert [q.id for q in load_testset(directory / "pass1.jsonl")] == ["q001", "q002"]


def test_aborting_in_the_middle_saves_nothing(directory: Path) -> None:
    _run1(directory, "", "", "", "Art. 3(1)")
    assert not (directory / "pass1.jsonl").exists()


def test_invalid_references_are_refused_with_a_reason(directory: Path) -> None:
    output = _run1(
        directory,
        "",
        "",
        "",
        "Art. 999",
        "Art. 43(1)(a)",
        "gdpr Art. 9",
        "",
        "",
        "point",
        "",
        "",
        "",
        "",
    )
    assert "not found" in output
    assert "ambiguous" in output
    [q] = load_testset(directory / "pass1.jsonl")
    assert q.gold_refs == (GoldRef("gdpr", "Art. 9"),)


def test_rewrite_keeps_the_original_wording(directory: Path) -> None:
    _run1(directory, "r", "What is an AI system under Article 3?", *LABEL[1:], "q")
    [q] = load_testset(directory / "pass1.jsonl")
    assert q.question == "What is an AI system under Article 3?"
    assert q.source_text == 'How does the AI Act define an "AI system"?'
    # the rewritten candidate counts as done
    assert 'Who is a "deployer"' in _run1(directory, "q")


def test_drop_records_the_reason_and_uses_up_an_id(directory: Path) -> None:
    _run1(directory, "d", "too | vague", *LABEL, "q")
    dropped = (directory / "dropped.md").read_text("utf-8")
    assert "| q001 | How does the AI Act define" in dropped
    assert "too \\| vague" in dropped
    assert [q.id for q in load_testset(directory / "pass1.jsonl")] == ["q002"]
    assert "Since when" in _run1(directory, "q")


def test_not_answerable_needs_no_reference(directory: Path) -> None:
    _run1(directory, "", "not_answerable", "", "", "", "", "", "", "q")
    [q] = load_testset(directory / "pass1.jsonl")
    assert (q.answerable, q.gold_refs, q.answer_points) == (False, (), ())


def test_edit_keeps_values_on_enter(directory: Path) -> None:
    _run1(directory, *LABEL, "q")
    # category, date, keep references, keep required, keep optional, new note, save
    _run1(directory, "", "", "", "", "", "checked", "", question_id="q001")
    [q] = load_testset(directory / "pass1.jsonl")
    assert q.notes == "checked"
    assert q.gold_refs == (GoldRef("ai-act", "Art. 3(1)"),)


def test_new_question_of_your_own(directory: Path) -> None:
    _run1(directory, "What is a provider?", "definition", *LABEL[2:], new=True)
    [q] = load_testset(directory / "pass1.jsonl")
    assert (q.question, q.category) == ("What is a provider?", "definition")


def test_pass2_never_reads_pass1_and_keeps_ids_and_order(directory: Path) -> None:
    blank: dict[str, Any] = {
        "category": "",
        "answerable": None,
        "as_of": "",
        "gold_refs": [],
        "answer_points": [],
        "optional_points": [],
        "notes": "",
        "source_text": "",
    }
    rows = [{"id": i, "question": f"Question {i}?", **blank} for i in ("q002", "q001")]
    pass2 = directory / "pass2.jsonl"
    pass2.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (directory / "pass1.jsonl").write_text("not even json", encoding="utf-8")

    output: list[str] = []
    # label (Enter), category typed by the labeller, then as in LABEL
    answers = _script("", "definition", *LABEL[2:], "q")
    label_pass2(directory, CORPUS, answers, output.append)

    saved = [json.loads(line) for line in pass2.read_text("utf-8").splitlines()]
    assert [r["id"] for r in saved] == ["q002", "q001"]
    assert saved[0]["category"] == "definition"
    assert saved[1]["category"] == ""
    assert "Suggested" not in "\n".join(output)
    assert (directory / "pass1.jsonl").read_text("utf-8") == "not even json"


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("ANNEX IV", GoldRef("ai-act", "Annex IV")),
        ("annex viii,  section a, point 6", GoldRef("ai-act", "Annex VIII, Section A, point 6")),
        ("art. 5(1)(BA)", GoldRef("ai-act", "Art. 5(1)(ba)")),
        ("GDPR art. 9", GoldRef("gdpr", "Art. 9")),
    ],
)
def test_references_are_accepted_in_any_case(
    directory: Path, typed: str, expected: GoldRef
) -> None:
    _run1(directory, "", "", "", typed, "", "", "point", "", "", "", "", "q")
    [q] = load_testset(directory / "pass1.jsonl")
    assert q.gold_refs == (expected,)


def test_header_shows_progress_in_the_category(directory: Path) -> None:
    assert "definition: 0 of 2" in _run1(directory, "q")
    _run1(directory, *LABEL, "q")
    assert "definition: 1 of 2" in _run1(directory, "q")


# --- Review of drafts ------------------------------------------------------------------------

DRAFT = {
    "id": "q017",
    "question": 'How does the AI Act define "provider"?',
    "category": "definition",
    "answerable": True,
    "as_of": "2026-11-27",
    "gold_refs": [{"act": "ai-act", "ref": "Art. 3(3)"}],
    "answer_points": ["A provider develops an AI system (Art. 3(3))."],
    "optional_points": [],
    "notes": "DRAFT: check the wording",
    "source_text": "",
}


def _review(directory: Path, *answers: str) -> tuple[str, list[dict[str, Any]]]:
    path = directory / "pass1-v1.jsonl"
    output: list[str] = []
    label_review(directory, CORPUS, _script(*answers), output.append, path.name)  # pyright: ignore[reportArgumentType]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return "\n".join(output), rows


@pytest.fixture
def drafts(tmp_path: Path) -> Path:
    second = {**DRAFT, "id": "q018", "notes": "DRAFT: "}
    done = {**DRAFT, "id": "q019", "notes": "reviewed already"}
    lines = [json.dumps(d) for d in (DRAFT, second, done)]
    (tmp_path / "pass1-v1.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def test_review_accepts_with_enter_and_removes_the_draft_marker(drafts: Path) -> None:
    output, rows = _review(drafts, "", "")
    assert [r["notes"] for r in rows] == ["check the wording", "", "reviewed already"]
    assert "Art. 3(3)" in output
    assert "A provider develops" in output


def test_review_skips_questions_that_are_already_reviewed(drafts: Path) -> None:
    output, _ = _review(drafts, "", "")
    assert "q019" not in output


def test_review_skip_and_quit_keep_the_draft_marker(drafts: Path) -> None:
    _, rows = _review(drafts, "s", "q")
    assert rows[0]["notes"].startswith("DRAFT")
    assert rows[1]["notes"].startswith("DRAFT")


def test_review_edit_asks_for_the_labels_and_keeps_values_on_enter(drafts: Path) -> None:
    # e = edit, then keep every value (category, date, refs, points, optional), note, save.
    _, rows = _review(drafts, "e", "", "", "", "", "", "Better note", "", "q")
    assert rows[0]["notes"] == "Better note"
    assert rows[0]["answer_points"] == DRAFT["answer_points"]


def test_review_drop_removes_the_question_and_records_the_reason(drafts: Path) -> None:
    _, rows = _review(drafts, "d", "Unclear", "q")
    assert [r["id"] for r in rows] == ["q018", "q019"]
    dropped = (drafts / "dropped.md").read_text(encoding="utf-8")
    assert "q017" in dropped and "Unclear" in dropped
