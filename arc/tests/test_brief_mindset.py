"""Every lane agent is asked the owner's question before it picks what to optimize."""
from pathlib import Path

BRIEFS = Path(__file__).resolve().parents[1] / "briefs"


def test_every_agent_gets_the_question_and_it_is_not_presented_as_an_endorsement():
    text = (BRIEFS / "_common.md").read_text()
    assert text.index("Tri Dao") < text.index("## How you work") and "Lianmin Zheng" in text
    assert "does not mean either of them reviewed or endorses it" in text
    assert "Kernel view" in text and "System view" in text and '"At the limit" is never a reason' in text
