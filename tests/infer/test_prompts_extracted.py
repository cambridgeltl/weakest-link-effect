"""Verify that prompt files are byte-identical to their original versions in
the baseline repos:
  - MuSiQue: src/infer/prompts/musique.json vs baseline/MoreDocsSameLen
  - NeoQA:   src/utils/prompt_temp/mcq/ vs baseline/NeoQA/prompt_templates/mcq/

Once the baseline dirs are deleted/moved, these tests should be updated to
compare against known-good hashes instead of the baseline files.
"""
import filecmp
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NEW_PROMPT_PATH = PROJECT_ROOT / "src" / "infer" / "prompts" / "musique.json"
BASELINE_PROMPT_PATH = (
    PROJECT_ROOT / "baseline" / "MoreDocsSameLen" / "files" / "prompts" / "MusiQue.json"
)
NEOQA_LOCAL_DIR = PROJECT_ROOT / "src" / "infer" / "prompts" / "neoqa"
NEOQA_BASELINE_DIR = (
    PROJECT_ROOT / "baseline" / "NeoQA" / "prompt_templates" / "mcq"
)


def test_new_musique_prompt_file_exists():
    assert NEW_PROMPT_PATH.exists(), f"Expected prompt at {NEW_PROMPT_PATH}"


def test_new_musique_prompt_byte_identical_to_baseline():
    """The extracted file must match the baseline byte-for-byte."""
    if not BASELINE_PROMPT_PATH.exists():
        pytest.skip("baseline prompt file not present (may have been removed)")
    assert filecmp.cmp(NEW_PROMPT_PATH, BASELINE_PROMPT_PATH, shallow=False), (
        f"{NEW_PROMPT_PATH} differs from {BASELINE_PROMPT_PATH}"
    )


def test_new_musique_prompt_has_expected_templates():
    """Sanity check: the JSON parses and contains the expected templates."""
    with open(NEW_PROMPT_PATH) as f:
        data = json.load(f)
    assert "prompts" in data
    assert len(data["prompts"]) >= 2, "expected at least 2 prompt templates"
    for tpl in data["prompts"]:
        assert "instructions" in tpl
        assert "output_format" in tpl


def test_common_loads_from_new_path():
    """common._load_prompt_templates() must load from the new path."""
    from src.infer.entity.common import _load_prompt_templates, _PROMPT_PATH

    assert _PROMPT_PATH == NEW_PROMPT_PATH, (
        f"common.py points at {_PROMPT_PATH}, expected {NEW_PROMPT_PATH}"
    )
    templates = _load_prompt_templates()
    assert len(templates) >= 2


def test_build_musique_prompt_unchanged_after_extraction():
    """Sanity: the prompt builder still produces the same output as before extraction.

    Compares against the baseline-loading old code (still in src/infer/musique/).
    """
    import sys
    OLD_DIR = str(PROJECT_ROOT / "src" / "infer" / "musique")
    if OLD_DIR not in sys.path:
        sys.path.insert(0, OLD_DIR)

    from src.infer.entity.common import build_musique_prompt as new_fn
    from debug_musique_spread_cross import build_musique_prompt as old_fn

    docs = [
        {"title": f"Doc{i}", "text": f"Content {i}"} for i in range(18)
    ]
    new_prompt = new_fn("Q?", docs, prompt_id=0)
    old_prompt = old_fn("Q?", docs, prompt_id=0)
    assert new_prompt == old_prompt


# ---------------------------------------------------------------------------
# NeoQA prompt files
# ---------------------------------------------------------------------------

NEOQA_BASELINE_FILES = [
    "last-line-instructions-1.txt",
    "last-line-instructions-1.cot.txt",
    "last-line-instructions-2.txt",
    "last-line-instructions-2.cot.txt",
    "last-line-instructions-3.txt",
    "last-line-instructions-4.txt",
    "last-line-instructions-5.txt",
    "last-line-instructions-5.cot.txt",
]

NEOQA_CUSTOM_FILES = [
    "last-line-instructions-2-no-reasoning.txt",
    "last-line-instructions-basic-1.txt",
    "last-line-instructions-cot-1.txt",
    "last-line-instructions-detailed-prompt5.txt",
    "last-line-instructions-detailed-prompt5-date.txt",
]


def test_neoqa_prompt_dir_exists():
    assert NEOQA_LOCAL_DIR.exists()
    assert NEOQA_LOCAL_DIR.is_dir()


@pytest.mark.parametrize("filename", NEOQA_BASELINE_FILES)
def test_neoqa_baseline_prompt_byte_identical(filename):
    """Each NeoQA prompt that came from the baseline must be byte-identical."""
    if not NEOQA_BASELINE_DIR.exists():
        pytest.skip("NeoQA baseline dir not present (may have been removed)")
    local = NEOQA_LOCAL_DIR / filename
    baseline = NEOQA_BASELINE_DIR / filename
    assert local.exists(), f"missing local copy: {local}"
    assert baseline.exists(), f"missing baseline: {baseline}"
    assert filecmp.cmp(local, baseline, shallow=False), (
        f"{filename} differs from baseline"
    )


@pytest.mark.parametrize("filename", NEOQA_CUSTOM_FILES)
def test_neoqa_custom_prompt_present(filename):
    """Custom NeoQA prompt variants (added on top of baseline) must be present."""
    local = NEOQA_LOCAL_DIR / filename
    assert local.exists(), f"missing custom prompt: {local}"
    # Sanity: file is non-empty
    assert local.stat().st_size > 0, f"{local} is empty"


def test_neoqa_prompt_count_complete():
    """Total NeoQA prompts: 8 baseline + 5 custom = 13 files."""
    txt_files = list(NEOQA_LOCAL_DIR.glob("*.txt"))
    assert len(txt_files) == 13, (
        f"expected 13 prompt files (8 baseline + 5 custom), found {len(txt_files)}"
    )
