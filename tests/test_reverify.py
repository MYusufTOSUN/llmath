import sys
from pathlib import Path

import pytest
from sqlalchemy import select

from llmath.db import Question, Response, Run, SessionLocal, Verification, init_db

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reverify  # noqa: E402

# question id, language, gold, answer, solution text, stored verdict (from the old rule: any reading may match)
ROWS = [
    ("rv-1", "tr", "1250", "1.250", "Cevap: 1.250", "correct"),          # Turkish reading: stays correct
    ("rv-2", "tr", "1250", "1,250", "Cevap: 1,250", "correct"),          # Turkish reading is 1.25: changes
    ("rv-3", "en", "1250", "1,250", "Answer: 1,250", "correct"),         # English reading: stays correct
    ("rv-4", "tr", "12", "12", "Cevap: 12", "correct"),                  # not ambiguous
    ("rv-5", "tr", "12", "13", "Cevap: 13", "incorrect"),
]


@pytest.fixture
def stored_run():
    init_db()
    with SessionLocal() as s:
        run = Run(name="test-reverify", config={})
        s.add(run)
        s.flush()
        for qid, lang, gold, answer, text, status in ROWS:
            s.merge(Question(id=qid, subset="P1", lang=lang, text="Kaç TL?", gold=gold, answer_type="integer",
                             source="test", license="CC0"))
            r = Response(run_id=run.id, question_id=qid, question_text="Kaç TL?", model_key="qwen3-8b",
                         strategy="cot", prompt_version="v0.1", extracted_answer=answer,
                         extraction_method="boxed", raw_output=text)
            s.add(r)
            s.flush()
            s.add(Verification(response_id=r.id, status=status, layer="numeric"))
        s.commit()
    yield
    with SessionLocal() as s:
        run = s.scalars(select(Run).where(Run.name == "test-reverify")).one()
        for r in run.responses:
            s.delete(r.verification)
            s.delete(r)
        s.delete(run)
        for qid, *_ in ROWS:
            s.delete(s.get(Question, qid))
        s.commit()


def test_report_lists_changed_verdicts_and_writes_nothing_to_the_database(stored_run, tmp_path):
    out = tmp_path / "fark.md"
    with SessionLocal() as s:
        run = s.scalars(select(Run).where(Run.name == "test-reverify")).one()
        summary = reverify.report(s, run, out)
        assert not s.dirty and not s.new
    assert (summary["n"], summary["changed"], summary["old"], summary["new"]) == (5, 1, 4, 3)
    assert summary["drift"] == 0                                # the old way still gives the stored verdicts
    assert summary["rules"][("soru_dili", True)] == 3
    text = out.read_text(encoding="utf-8")
    assert "| rv-2 | qwen3-8b | cot | tr | correct | incorrect |" in text and "rv-1" not in text
    with SessionLocal() as s:
        stored = s.scalars(select(Verification).join(Response, Response.id == Verification.response_id)
                           .where(Response.question_id == "rv-2")).one()
        assert (stored.status, stored.number_rule) == ("correct", None)
