"""Loader for the golden dataset (the eval test cases)."""

import json

from src import config


def load_golden_dataset(path=config.GOLDEN_DATASET_PATH):
    """Return the golden cases as a list of plain dicts.

    Fields: id, input, expected_output, expected_sources, category.
    An empty expected_sources list marks an out-of-scope question.
    """
    return json.loads(path.read_text(encoding="utf-8"))
