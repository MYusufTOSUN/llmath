from fastapi.testclient import TestClient
from sqlalchemy import select

from api.main import app
from llmath.config import MODELS
from llmath.db import Annotation, Response, Run, SessionLocal
from llmath.llm import LLMResponse
from llmath.service import get_or_create_run, record
from llmath.solver import SolveResult
from llmath.taxonomy import (ERROR_TYPES, LEGACY_CODES, MEASUREMENT_CODES, NEWMAN_STAGES, SUBTYPES, UNDETERMINED,
                             codebook_markdown, read_label, run_status, solution_steps)
from llmath.verify import Verdict


def test_taxonomy_is_complete():
    assert [code for code in ERROR_TYPES if code.startswith("E")] == [f"E{i}" for i in range(1, 13)]
    assert not [code for code in ERROR_TYPES if code.startswith("H")]   # no clash with the hypotheses H1, H2, H4
    assert MEASUREMENT_CODES == {"Y1", "Y2"}
    for t in ERROR_TYPES.values():
        assert t.definition and t.example
        assert (t.stage is None) == (t.code in MEASUREMENT_CODES)
        assert t.stage is None or t.stage in NEWMAN_STAGES
        assert not any(f"H{i}" in t.definition for i in range(1, 14))   # cross-references use E codes
    assert UNDETERMINED in NEWMAN_STAGES and list(SUBTYPES) == ["E10"]
    assert list(SUBTYPES["E10"]) == ["E10a", "E10b", "E10c"]
    book = codebook_markdown()
    assert "| E10 | Dilsel veya sayısal gösterimi yanlış yorumlama |" in book
    assert "Newman'dan uyarlanmış" in book and "içsel süreci" in book and "| token_siniri |" in book


def test_e10_covers_both_languages_and_h13_is_a_run_status():
    e10 = ERROR_TYPES["E10"]
    assert "Rational(6, 5)" in e10.example and "12,450" in e10.example and "yerel" in e10.definition
    assert "E10" in ERROR_TYPES["E3"].definition and "E12" in ERROR_TYPES["E5"].definition
    assert "E6 ya da E7" in ERROR_TYPES["E11"].definition and "E8'dir" in ERROR_TYPES["E8"].definition
    assert run_status("length", None) == "token_siniri"
    assert run_status("stop", "zaman aşımı") == "zaman_asimi"
    assert run_status("stop", "NameError: x") == run_status(None, None) == "tamamlandi"


def test_labels_before_j06_are_read_in_the_current_codes():
    assert LEGACY_CODES["H1"] == "E1" and LEGACY_CODES["H12"] == "E12" and LEGACY_CODES["H13"] == UNDETERMINED
    assert read_label("H10", "okuma") == read_label("E10", "okuma")          # an old H10 has no subtype
    assert read_label("H13", "kodlama").error_type == read_label("H13", "kodlama").stage == UNDETERMINED
    assert read_label("Y1", None).error_type == "Y1"
    new = read_label("E10", "okuma", "E10a", True)
    assert (new.error_subtype, new.local_notation) == ("E10a", True)


def test_a_displayed_formula_is_never_cut_into_two_steps():
    solution = "Önce denklemi yazarız.\n\n\\[\nx = 2\n\n+ 3\n\\]\n\nSonra $$a$$ buluruz.\n\nCevap \\boxed{5}"
    assert solution_steps(solution) == ["Önce denklemi yazarız.", "\\[\nx = 2\n\n+ 3\n\\]",
                                        "Sonra $$a$$ buluruz.", "Cevap \\boxed{5}"]
    assert solution_steps("Tek paragraf\nikinci satır") == ["Tek paragraf", "ikinci satır"]


def _remove_run(name: str) -> None:
    with SessionLocal() as session:
        for run in session.scalars(select(Run).where(Run.name == name)):
            for response in session.scalars(select(Response).where(Response.run_id == run.id)):
                for annotation in session.scalars(select(Annotation).where(Annotation.response_id == response.id)):
                    session.delete(annotation)
                if response.verification is not None:
                    session.delete(response.verification)
                session.delete(response)
            session.delete(run)
        session.commit()


def test_annotation_queue_is_blind_and_labels_can_be_replaced():
    with TestClient(app) as client:
        question = client.get("/questions").json()[0]   # the pilot set is loaded at start-up
        with SessionLocal() as session:
            run = get_or_create_run(session, "test-annotation")
            for answer, status in (("1", "incorrect"), (question["gold"], "correct"), (None, "unparsed")):
                record(session, run, question["text"], question["id"], MODELS["qwen3-8b"],
                       SolveResult("cot", answer, "boxed", LLMResponse(f"Çözüm... {answer}", None, 1, 1, 1, 0.0)),
                       Verdict(status, "exact"))
            # a refinement decision has no solution to read, so it is never queued
            record(session, run, question["text"], question["id"], MODELS["qwen3-8b"],
                   SolveResult("refine", "1", "consistency"), Verdict("incorrect", "exact"))
            session.commit()
            url = f"/runs/{run.id}/annotation/next"
        try:
            first = client.get(url, params={"annotator": "human"}).json()
            assert (first["done"], first["remaining"]) == (0, 2)        # the correct answer is not queued
            rid = first["item"]["response_id"]
            skipped = client.get(url, params={"annotator": "human", "skip": str(rid)}).json()
            assert skipped["item"]["response_id"] != rid

            body = {"response_id": rid, "annotator": "human", "error_type": "E1", "newman_stage": "islem"}
            assert client.post("/annotations", json=body).status_code == 200
            assert client.post("/annotations", json={**body, "error_type": "Y1"}).status_code == 200
            with SessionLocal() as session:
                labels = session.scalars(select(Annotation).where(Annotation.response_id == rid)).all()
                assert [(a.error_type, a.newman_stage) for a in labels] == [("Y1", None)]   # replaced

            after = client.get(url, params={"annotator": "human"}).json()
            assert (after["done"], after["remaining"], after["done_in_run"]) == (1, 1, 1)
            assert after["item"]["response_id"] != rid
            # filters narrow the queue; the run-wide count stays
            other = "P2" if question["subset"] != "P2" else "P1"
            filtered = client.get(url, params={"annotator": "human", "subset": other}).json()
            assert (filtered["remaining"], filtered["item"], filtered["done_in_run"]) == (0, None, 1)
            assert client.get(url, params={"annotator": "human", "strategy": "pot"}).json()["remaining"] == 0
            several = f"{other},{question['subset']}"   # comma-separated subsets, as in "P1,P3"
            assert client.get(url, params={"annotator": "human", "subset": several}).json()["remaining"] == 1
            assert client.get(url, params={"annotator": "human", "subset": question["subset"],
                                           "strategy": "cot"}).json()["remaining"] == 1
            assert client.get(url, params={"annotator": "llm-hakem"}).json()["done"] == 0   # labels per annotator
            assert client.post("/annotations", json={**body, "error_type": "H99"}).status_code == 422
            assert client.post("/annotations", json={**body, "error_type": "H1"}).status_code == 422   # old codes
            assert client.post("/annotations", json={**body, "newman_stage": "yok"}).status_code == 422
            # E10 with its subtype and local flag; a subtype is refused for other types
            e10 = {**body, "error_type": "E10", "error_subtype": "E10a", "local_notation": True, "newman_stage": "okuma"}
            assert client.post("/annotations", json=e10).status_code == 200
            assert client.post("/annotations", json={**e10, "error_subtype": "E10z"}).status_code == 422
            assert client.post("/annotations", json={**body, "error_subtype": "E10a"}).status_code == 422
            undetermined = {**body, "error_type": UNDETERMINED, "newman_stage": UNDETERMINED}
            assert client.post("/annotations", json=undetermined).status_code == 200
            with SessionLocal() as session:
                label = session.scalars(select(Annotation).where(Annotation.response_id == rid)).one()
                assert (label.error_type, label.newman_stage, label.error_subtype) == (UNDETERMINED,) * 2 + (None,)
            item = client.get(url, params={"annotator": "yeni"}).json()["item"]
            assert item["run_status"] == "tamamlandi"
            taxonomy = client.get("/taxonomy").json()
            assert [s["code"] for s in taxonomy["subtypes"]["E10"]] == ["E10a", "E10b", "E10c"]
            assert taxonomy["undetermined"] == UNDETERMINED and "token_siniri" in taxonomy["run_statuses"]
        finally:
            _remove_run("test-annotation")
