import pytest
from sqlalchemy import select

from llmath import judge
from llmath.config import MODELS
from llmath.db import Annotation, Question, Response, Run, SessionLocal, Verification, init_db
from llmath.llm import LLMResponse
from llmath.sandbox import TIMEOUT_MESSAGE
from llmath.taxonomy import ERROR_TYPES, UNDETERMINED, solution_steps


def test_parse_label_checks_the_codebook():
    text = 'Tamam.\n```json\n{"error_type": "e10", "error_subtype": "e10a", "local_notation": true, ' \
           '"newman_stage": "Okuma", "first_error_step": 2, "explanation": "6,5 sayısını iki sayı okudu."}\n```'
    assert judge.parse_label(text, 4) == {"error_type": "E10", "error_subtype": "E10a", "local_notation": True,
                                          "newman_stage": "okuma", "first_error_step": 2,
                                          "note": "6,5 sayısını iki sayı okudu."}
    assert judge.parse_label('{"error_type": "E1", "newman_stage": "işlem"}', 3)["newman_stage"] == "islem"
    # an unknown stage falls back to the type's usual one, a step outside the solution is dropped
    label = judge.parse_label('{"error_type": "E6", "newman_stage": "?", "first_error_step": 9}', 3)
    assert (label["newman_stage"], label["first_error_step"]) == ("donusturme", None)
    assert judge.parse_label('{"error_type": "Y1", "newman_stage": "islem"}', 3)["newman_stage"] is None
    # a subtype and the local flag belong to E10 only; an unknown subtype is dropped, not the label
    other = judge.parse_label('{"error_type": "E3", "error_subtype": "E10a", "local_notation": true}', 3)
    assert (other["error_subtype"], other["local_notation"]) == (None, None)
    assert judge.parse_label('{"error_type": "E10", "error_subtype": "E10z"}', 3)["error_subtype"] is None
    unclear = judge.parse_label('{"error_type": "Belirlenemedi", "newman_stage": null}', 3)
    assert (unclear["error_type"], unclear["newman_stage"]) == (UNDETERMINED, UNDETERMINED)
    assert judge.parse_label('{"error_type": "H1"}', 3) is None      # codes before j0.6
    assert judge.parse_label('{"error_type": "E99"}', 3) is None
    assert judge.parse_label("Bence E1.", 3) is None


def test_judge_sees_numbered_steps_the_key_the_codebook_and_the_run_status():
    solution = "Önce toplarız.\n\n2 + 3 = 6\n\nCevap \\boxed{6}"
    q = Question(id="j-1", text="2 + 3 kaçtır?", gold="5", lang="tr")
    r = Response(raw_output=solution, extracted_answer="6", code=None, finish_reason="length")
    v = Verification(status="incorrect", detail="beklenen 5, bulunan 6")
    messages, count = judge.judge_messages(q, r, v)
    prompt = messages[1]["content"]
    assert count == len(solution_steps(solution)) == 3
    assert "[2] 2 + 3 = 6" in prompt and "## Cevap anahtarı\n5" in prompt and "beklenen 5, bulunan 6" in prompt
    assert all(code in prompt for code in ERROR_TYPES) and "E10a" in prompt and UNDETERMINED in prompt
    assert "Çalıştırma durumu: token_siniri" in prompt and "içsel süreci" in prompt
    assert judge.NUMBER_WRITING_RULE in prompt and "H10" not in prompt

    pot = Response(code="x = 2\nprint(x + 4)", exec_stdout="6\n", exec_error=TIMEOUT_MESSAGE, extracted_answer="6")
    messages, count = judge.judge_messages(q, pot, v)
    assert count == 2 and "  2| print(x + 4)" in messages[1]["content"] and "kod satırı" in messages[1]["content"]
    assert "Çalıştırma durumu: zaman_asimi" in messages[1]["content"]


def test_codebook_sends_number_notation_misreadings_to_e10():
    # j0.1 used a decimal in H3's example, and the judge filed "8,4 -> Rational(8, 4)" under H3
    assert "E10" in ERROR_TYPES["E3"].definition and "," not in ERROR_TYPES["E3"].example.split(";")[0]
    assert "ondalık virgül" in ERROR_TYPES["E10"].definition
    assert judge.JUDGE_VERSION == "j0.6"   # j0.4 and j0.5 already name stored labels
    assert judge.annotator_name("gemini-flash-lite") == f"llm:gemini-flash-lite/{judge.JUDGE_VERSION}"


def test_codebook_follows_the_authors_review():
    assert ERROR_TYPES["E10"].stage == "okuma"                                    # 1.1
    assert "E6 ya da E7" in ERROR_TYPES["E11"].definition                         # 1.2 a wrong plan is not E11
    assert "E12" in ERROR_TYPES["E5"].definition and "liraya" not in ERROR_TYPES["E5"].example   # 1.3
    assert "veriyi hiç kullanmamak" in ERROR_TYPES["E8"].definition               # 1.4
    assert "yanlış anlama" in ERROR_TYPES["E6"].definition                        # 1.6
    assert "H13" not in ERROR_TYPES and "E13" not in ERROR_TYPES                  # 1.5: now the run status


def test_a_judge_may_not_label_its_own_family():
    gemini = MODELS["gemini-flash"]
    assert judge.same_family(gemini, "gemini-flash-lite")
    assert not judge.same_family(gemini, "qwen3-8b")
    assert judge.same_family(gemini, "silinmis-model")   # unknown models are refused too
    # DeepSeek-R1 8B is distilled onto Qwen3-8B, so Qwen may not judge it, and it may not judge Qwen
    assert judge.same_family(MODELS["qwen3-8b-think"], "deepseek-r1-8b")
    assert judge.same_family(MODELS["deepseek-r1-8b"], "qwen3-8b")
    assert not judge.same_family(gemini, "deepseek-r1-8b")
    assert not judge.same_family(MODELS["qwen3-8b-think"], "gemini-flash-lite")


def test_cohen_kappa():
    assert judge.cohen_kappa(["E1", "E3", "E1"], ["E1", "E3", "E1"]) == 1.0
    assert judge.cohen_kappa(["E1", "E1", "E3", "E3"], ["E1", "E3", "E1", "E3"]) == 0.0
    assert judge.cohen_kappa([], []) is None


@pytest.fixture
def wrong_answers():
    init_db()
    with SessionLocal() as session:
        session.add(Question(id="j-db-1", subset="P3", lang="tr", text="2 + 3 kaçtır?", gold="5",
                             answer_type="integer", source="test", license="CC0"))
        run = Run(name="test-judge", config={})
        session.add(run)
        session.flush()
        for model in ("qwen3-8b", "gemini-flash-lite"):
            row = Response(run_id=run.id, question_id="j-db-1", question_text="-", model_key=model, strategy="cot",
                           prompt_version="v0.1", raw_output="2 + 3 = 6\n\\boxed{6}", extracted_answer="6",
                           extraction_method="boxed")
            session.add(row)
            session.flush()
            session.add(Verification(response_id=row.id, status="incorrect", layer="numeric"))
        session.commit()
    yield
    with SessionLocal() as session:
        run = session.scalars(select(Run).where(Run.name == "test-judge")).one()
        for response in run.responses:
            for a in session.scalars(select(Annotation).where(Annotation.response_id == response.id)):
                session.delete(a)
            session.delete(response.verification)
            session.delete(response)
        session.delete(run)
        session.delete(session.get(Question, "j-db-1"))
        session.commit()


def test_judge_labels_other_families_and_reminds_once_after_a_bad_reply(wrong_answers, monkeypatch):
    replies = iter(["E1 bence", '{"error_type": "E1", "newman_stage": "islem", "first_error_step": 1, '
                                '"explanation": "2 + 3 yanlış toplandı."}'])
    sent = []

    def fake_chat(spec, messages, temperature=None):
        assert temperature == 0.0   # the judge always labels greedily
        sent.append(messages)
        return LLMResponse(next(replies), None, 10, 5, 100, 0.0)

    monkeypatch.setattr(judge, "chat", fake_chat)
    monkeypatch.setattr(judge, "model_status", lambda spec: (True, ""))
    assert judge.main(["--run", "test-judge", "--judge", "gemini-flash", "--pause", "0"]) == 0
    assert len(sent) == 2 and sent[1][-1]["content"] == judge.REMINDER
    with SessionLocal() as session:
        labels = session.execute(select(Annotation, Response.model_key)
                                 .join(Response, Response.id == Annotation.response_id)
                                 .where(Annotation.annotator == judge.annotator_name("gemini-flash"))).all()
    assert [(a.error_type, a.newman_stage, a.first_error_step, model) for a, model in labels] == [
        ("E1", "islem", 1, "qwen3-8b")]   # Gemini's own answer is left for a judge from another family
    assert judge.main(["--run", "test-judge", "--judge", "gemini-flash", "--pause", "0"]) == 0
    assert len(sent) == 2                  # nothing left to label
