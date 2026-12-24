"""The published prompts page matches the prompts the code builds."""
import runpy
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_prompts_doc.py"


def test_the_prompts_page_is_current():
    doc = runpy.run_path(str(SCRIPT))
    assert doc["OUT"].read_text(encoding="utf-8") == doc["render"](), "run: uv run python scripts/make_prompts_doc.py"
