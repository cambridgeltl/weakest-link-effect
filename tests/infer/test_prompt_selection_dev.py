"""Smoke tests for src/infer/neoqa/prompt_selection_dev.py.

This module is a one-off preprocessing tool that selects the best prompt
template per model using NeoQA baseline evaluation. It imports heavily from
the NeoQA baseline repo, so we can't run it end-to-end in a unit test.

What we CAN verify:
  - The PROMPTS_ROOT constant points at the new src/infer/prompts/neoqa/ location
  - All expected prompt files exist there and are readable
  - The load_prompt_template helper can read a real template

These catch regressions from the prompt directory move without needing the
baseline repo to be installed.
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OLD_NEOQA_DIR = str(PROJECT_ROOT / "src" / "infer" / "neoqa")
if OLD_NEOQA_DIR not in sys.path:
    sys.path.insert(0, OLD_NEOQA_DIR)


def test_prompt_selection_dev_prompts_root_points_at_new_location():
    """PROMPTS_ROOT in prompt_selection_dev.py must match the new directory."""
    # Reading the file rather than importing (baseline deps may fail to import)
    src_file = PROJECT_ROOT / "src" / "infer" / "neoqa" / "prompt_selection_dev.py"
    content = src_file.read_text()
    # Must contain the new path
    assert 'SRC_ROOT / "infer" / "prompts" / "neoqa"' in content, (
        "prompt_selection_dev.py does not reference src/infer/prompts/neoqa"
    )
    # Must NOT reference the old path
    assert "utils\" / \"prompt_temp\" / \"mcq\"" not in content


def test_prompt_templates_exist_at_new_location():
    """All 13 expected template files exist and are non-empty."""
    prompts_dir = PROJECT_ROOT / "src" / "infer" / "prompts" / "neoqa"
    assert prompts_dir.exists(), f"Missing: {prompts_dir}"

    expected = {
        # 8 baseline
        "last-line-instructions-1.txt",
        "last-line-instructions-1.cot.txt",
        "last-line-instructions-2.txt",
        "last-line-instructions-2.cot.txt",
        "last-line-instructions-3.txt",
        "last-line-instructions-4.txt",
        "last-line-instructions-5.txt",
        "last-line-instructions-5.cot.txt",
        # 5 custom
        "last-line-instructions-2-no-reasoning.txt",
        "last-line-instructions-basic-1.txt",
        "last-line-instructions-cot-1.txt",
        "last-line-instructions-detailed-prompt5.txt",
        "last-line-instructions-detailed-prompt5-date.txt",
    }
    actual = {f.name for f in prompts_dir.glob("*.txt")}
    assert actual == expected, f"Missing: {expected - actual}, Extra: {actual - expected}"

    # Each non-empty
    for name in expected:
        assert (prompts_dir / name).stat().st_size > 0, f"Empty: {name}"


def test_prompts_loadable_via_neoqa_prompting():
    """src/utils/neoqa_prompting.get_neoqa_prompt can load any of the 13 templates
    via the new PROMPTS_ROOT."""
    # Add src/ to path
    src_path = str(PROJECT_ROOT / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    from utils.neoqa_prompting import PROMPTS_ROOT, Document, get_neoqa_prompt

    # PROMPTS_ROOT should resolve to the new location
    assert PROMPTS_ROOT.name == "neoqa"
    assert PROMPTS_ROOT.parent.name == "prompts"
    assert PROMPTS_ROOT.parent.parent.name == "infer"

    # Load one template through the public API
    docs = [Document(title="T", text="Body", date="2020")]
    prompt = get_neoqa_prompt(
        "Q?", docs, ["a", "b"], task_instruction="last-line-instructions-1"
    )
    assert isinstance(prompt, str) and len(prompt) > 100


def test_async_multiatten_prompts_root_matches_new_location():
    """build_neoqa_multiatten_prompts.py's runtime manager must use the new path."""
    from async_neoqa_inference_multi_atten import PROMPTS_ROOT

    assert PROMPTS_ROOT.name == "neoqa"
    assert PROMPTS_ROOT.parent.name == "prompts"
    assert (PROMPTS_ROOT / "last-line-instructions-1.txt").exists()


def test_prompt_selection_shell_script_points_at_new_path():
    shell = PROJECT_ROOT / "scripts" / "infer" / "run_prompt_selection_automated.sh"
    assert 'PROMPT_DIR="$ROOT_DIR/src/infer/prompts/neoqa"' in shell.read_text()
