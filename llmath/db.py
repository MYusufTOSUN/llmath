"""Database schema (SQLAlchemy). SQLite for local work, PostgreSQL via DATABASE_URL."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Integer, String, Text, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import DATABASE_URL, ROOT


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    subset: Mapped[str] = mapped_column(String(8))           # P1 | P2 | P3
    lang: Mapped[str] = mapped_column(String(2))             # tr | en
    pair_id: Mapped[str | None] = mapped_column(String(64))  # links Turkish and English versions
    text: Mapped[str] = mapped_column(Text)
    gold: Mapped[str] = mapped_column(Text)
    answer_type: Mapped[str] = mapped_column(String(32))
    topic: Mapped[str | None] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(128))
    license: Mapped[str] = mapped_column(String(64))
    note: Mapped[str | None] = mapped_column(Text)   # manual review notes (corrections, caveats)
    difficulty: Mapped[int | None] = mapped_column(Integer)   # MATH level 1-5 where known


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(default=_now)
    config: Mapped[dict] = mapped_column(JSON, default=dict)

    responses: Mapped[list[Response]] = relationship(back_populates="run")


class Response(Base):
    __tablename__ = "responses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), index=True)
    question_id: Mapped[str | None] = mapped_column(ForeignKey("questions.id"), index=True)
    question_text: Mapped[str] = mapped_column(Text)
    model_key: Mapped[str] = mapped_column(String(64))
    strategy: Mapped[str] = mapped_column(String(16))
    prompt_version: Mapped[str] = mapped_column(String(16))
    raw_output: Mapped[str | None] = mapped_column(Text)
    reasoning: Mapped[str | None] = mapped_column(Text)
    extracted_answer: Mapped[str | None] = mapped_column(Text)
    extraction_method: Mapped[str] = mapped_column(String(32))
    code: Mapped[str | None] = mapped_column(Text)
    exec_stdout: Mapped[str | None] = mapped_column(Text)
    exec_error: Mapped[str | None] = mapped_column(Text)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    finish_reason: Mapped[str | None] = mapped_column(String(32))   # "length" = cut at max tokens
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_now)

    run: Mapped[Run] = relationship(back_populates="responses")
    question: Mapped[Question | None] = relationship()
    verification: Mapped[Verification | None] = relationship(back_populates="response",
                                                            uselist=False)


class Verification(Base):
    __tablename__ = "verifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    response_id: Mapped[int] = mapped_column(ForeignKey("responses.id"), unique=True)
    status: Mapped[str] = mapped_column(String(16))      # correct | incorrect | unparsed
    layer: Mapped[str] = mapped_column(String(32))
    detail: Mapped[str] = mapped_column(Text, default="")
    ambiguous_format: Mapped[bool] = mapped_column(Boolean, default=False)
    normalized: Mapped[str | None] = mapped_column(Text)
    # What chose the reading of an ambiguous answer: cozum_kaniti | soru_dili | soru_ifadesi
    number_rule: Mapped[str | None] = mapped_column(String(16))
    reading_sensitive: Mapped[bool | None] = mapped_column(Boolean)   # the other reading changes the verdict

    response: Mapped[Response] = relationship(back_populates="verification")


class Annotation(Base):
    """Error labels for wrong answers: a stage adapted from Newman + error type (see the error taxonomy).

    Labels up to codebook j0.5 use H1–H13; read them with taxonomy.read_label() next to j0.6 labels."""

    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    response_id: Mapped[int] = mapped_column(ForeignKey("responses.id"), index=True)
    annotator: Mapped[str] = mapped_column(String(64))   # "human" or an LLM name
    newman_stage: Mapped[str | None] = mapped_column(String(32))
    error_type: Mapped[str | None] = mapped_column(String(16))      # E1–E12, Y1, Y2 or "belirlenemedi"
    error_subtype: Mapped[str | None] = mapped_column(String(8))    # E10a | E10b | E10c, only for E10
    local_notation: Mapped[bool | None] = mapped_column(Boolean)    # E10 from a local number notation
    first_error_step: Mapped[int | None] = mapped_column(Integer)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_now)


# Several runner processes may write at once (one per model); wait for the lock instead of failing.
_connect_args = {"check_same_thread": False, "timeout": 30} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db(url: str = DATABASE_URL) -> None:
    """Build a new database from the models, or migrate an existing one to the latest schema."""
    from alembic import command
    from alembic.config import Config

    target = engine if url == DATABASE_URL else create_engine(url)
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    tables = set(inspect(target).get_table_names())
    with target.begin() as connection:
        config.attributes["connection"] = connection
        if "questions" not in tables:
            Base.metadata.create_all(connection)
            command.stamp(config, "head")
        else:
            if "alembic_version" not in tables:
                command.stamp(config, "0001")   # pilot databases predate migrations
            command.upgrade(config, "head")
