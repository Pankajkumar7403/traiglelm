"""What every committed teacher-written set must show about how it was made."""

from collections.abc import Collection
from urllib.parse import urlsplit

from triagelm.config import APPROVED_TEACHERS
from triagelm.data.generation.manifest import CallRecord


def assert_one_approved_teacher_and_clean_recipe(records: Collection[CallRecord]) -> None:
    used = {(r.model, r.weights, r.licence, urlsplit(r.base_url).hostname) for r in records}

    assert used <= APPROVED_TEACHERS
    assert len({r.recipe_sha256 for r in records}) == 1
    assert not any(r.git_dirty for r in records)
