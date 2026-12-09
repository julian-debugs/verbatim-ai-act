"""Split the reconciled test set into dev and test, once.

The dev split is for development and the smoke evaluation in CI. The test split is opened only
for final results and is never rewritten, so this refuses to overwrite either file.
"""

import math
import random
from collections import defaultdict
from pathlib import Path

from verbatim.evaluation.testset import Question, load_testset, save_testset


def split(
    questions: list[Question], dev_size: int, seed: int
) -> tuple[list[Question], list[Question]]:
    """Stratified by category: each category goes to dev in proportion to `dev_size`.

    Rounding remainders are given to the categories with the largest fractional part, ties
    broken at random, so no category is systematically favoured.
    """
    if not 0 < dev_size < len(questions):
        raise ValueError("dev_size must be between 0 and the number of questions")
    rng = random.Random(seed)
    groups: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        groups[q.category].append(q)
    categories = sorted(groups)
    for category in categories:
        rng.shuffle(groups[category])

    quotas = {c: len(groups[c]) * dev_size / len(questions) for c in categories}
    take = {c: math.floor(quotas[c]) for c in categories}
    tiebreak = {c: rng.random() for c in categories}
    by_remainder = sorted(
        categories, key=lambda c: (quotas[c] - take[c], tiebreak[c]), reverse=True
    )
    for c in by_remainder[: dev_size - sum(take.values())]:
        take[c] += 1

    dev_ids = {q.id for c in categories for q in groups[c][: take[c]]}
    dev = [q for q in questions if q.id in dev_ids]
    test = [q for q in questions if q.id not in dev_ids]
    return dev, test


def write_split(source: Path, out_dir: Path, dev_size: int, seed: int) -> None:
    """Write dev.jsonl and test.jsonl from `source`, then delete `source`.

    The reconciled file is a working copy. After the split, dev.jsonl and test.jsonl are the
    only copy of the gold set, so the two cannot drift apart.
    """
    dev_path, test_path = out_dir / "dev.jsonl", out_dir / "test.jsonl"
    for path in (dev_path, test_path):
        if path.exists():
            raise FileExistsError(f"{path} exists. The split is written once and never redone.")
    dev, test = split(load_testset(source), dev_size, seed)
    save_testset(dev_path, dev)
    save_testset(test_path, test)
    source.unlink()


def stratified_sample(questions: list[Question], per_category: int, seed: int) -> list[Question]:
    """Up to `per_category` questions of every category, in the original order."""
    rng = random.Random(seed)
    groups: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        groups[q.category].append(q)
    chosen: set[str] = set()
    for category in sorted(groups):
        members = groups[category][:]
        rng.shuffle(members)
        chosen.update(q.id for q in members[:per_category])
    return [q for q in questions if q.id in chosen]


def write_extension(source: Path, out_dir: Path, dev_size: int, seed: int) -> None:
    """Split the reviewed new questions: some join dev.jsonl, the rest go to test2.jsonl.

    `test.jsonl` is never opened for writing. The new test questions live in their own file.
    Like `write_split`, this runs once and consumes `source`.
    """
    dev_path, test_path = out_dir / "dev.jsonl", out_dir / "test.jsonl"
    extra_path = out_dir / "test2.jsonl"
    if extra_path.exists():
        raise FileExistsError(f"{extra_path} exists. The extension is written once.")
    new = load_testset(source)
    old = load_testset(dev_path) + load_testset(test_path)
    clash = {q.id for q in new} & {q.id for q in old}
    if clash:
        raise ValueError(f"ids already used in the existing split: {sorted(clash)}")
    dev, test = split(new, dev_size, seed)
    save_testset(dev_path, load_testset(dev_path) + dev)
    save_testset(extra_path, test)
    source.unlink()
