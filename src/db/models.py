"""SQLAlchemy ORM models for the heart disease database.

Four tables:

``raw_patients``
    The four UCI files loaded verbatim. Every clinical column is stored as
    text so that placeholders (``?``), sentinel values (``-9``) and impossible
    measurements (``chol = 0``) survive ingestion unchanged. Interpretation
    happens in the cleaning stage, where each decision is logged.

``clean_patients``
    The analysed dataset: one row per accepted raw row, with typed columns,
    a binarised target and missing values kept as NULL (imputation belongs in
    the modelling pipeline, never in the database).

``model_runs``
    One row per training/evaluation run: parameters and metrics as JSON.

``predictions``
    One row per prediction served by the web app.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base shared by every ORM model."""


class RawPatient(Base):
    """A single record exactly as it appears in a source file.

    All 14 documented columns are ``String`` on purpose: the raw layer must not
    silently coerce ``?`` into NULL, ``-9`` into a plausible age, or ``0`` into
    a cholesterol measurement.
    """

    __tablename__ = "raw_patients"
    __table_args__ = (
        UniqueConstraint("source_site", "raw_row_num", name="uq_raw_patients_site_row"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_site: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    # 1-based line number inside the source file, used to trace every record.
    raw_row_num: Mapped[int] = mapped_column(Integer, nullable=False)

    age: Mapped[str | None] = mapped_column(String(16))
    sex: Mapped[str | None] = mapped_column(String(16))
    cp: Mapped[str | None] = mapped_column(String(16))
    trestbps: Mapped[str | None] = mapped_column(String(16))
    chol: Mapped[str | None] = mapped_column(String(16))
    fbs: Mapped[str | None] = mapped_column(String(16))
    restecg: Mapped[str | None] = mapped_column(String(16))
    thalach: Mapped[str | None] = mapped_column(String(16))
    exang: Mapped[str | None] = mapped_column(String(16))
    oldpeak: Mapped[str | None] = mapped_column(String(16))
    slope: Mapped[str | None] = mapped_column(String(16))
    ca: Mapped[str | None] = mapped_column(String(16))
    thal: Mapped[str | None] = mapped_column(String(16))
    num: Mapped[str | None] = mapped_column(String(16))

    loaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    clean_patient: Mapped[CleanPatient | None] = relationship(
        back_populates="raw_patient", uselist=False
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"RawPatient(id={self.id}, site={self.source_site!r}, row={self.raw_row_num})"


class CleanPatient(Base):
    """A cleaned, typed record ready for analysis and modelling.

    NULL means "not measured / unknown". No imputation or scaling happens here;
    both live inside the scikit-learn pipeline so they can be fitted on the
    training split only.
    """

    __tablename__ = "clean_patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    raw_id: Mapped[int] = mapped_column(
        ForeignKey("raw_patients.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    source_site: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    age: Mapped[int | None] = mapped_column(SmallInteger)
    sex: Mapped[int | None] = mapped_column(SmallInteger)
    cp: Mapped[int | None] = mapped_column(SmallInteger)
    trestbps: Mapped[float | None] = mapped_column(Float)
    chol: Mapped[float | None] = mapped_column(Float)
    fbs: Mapped[int | None] = mapped_column(SmallInteger)
    restecg: Mapped[int | None] = mapped_column(SmallInteger)
    thalach: Mapped[float | None] = mapped_column(Float)
    exang: Mapped[int | None] = mapped_column(SmallInteger)
    oldpeak: Mapped[float | None] = mapped_column(Float)
    slope: Mapped[int | None] = mapped_column(SmallInteger)
    ca: Mapped[int | None] = mapped_column(SmallInteger)
    thal: Mapped[int | None] = mapped_column(SmallInteger)

    # Binarised target: num > 0 -> 1 (disease present), num == 0 -> 0.
    target: Mapped[int] = mapped_column(SmallInteger, nullable=False, index=True)
    # Original severity for reference and error analysis.
    num: Mapped[int | None] = mapped_column(SmallInteger)

    # True for every record after the first exact duplicate (same 13 features
    # and the same severity). Kept as a flag rather than deleting rows so that
    # clean_patients stays a 1:1 mirror of raw_patients.
    is_duplicate: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false(), index=True
    )

    cleaned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    raw_patient: Mapped[RawPatient] = relationship(back_populates="clean_patient")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"CleanPatient(id={self.id}, raw_id={self.raw_id}, target={self.target})"


class ModelRun(Base):
    """One training or evaluation run, with its parameters and metrics.

    ``(model_name, run_tag)`` is unique so that re-running a phase updates its
    row instead of appending duplicates.
    """

    __tablename__ = "model_runs"
    __table_args__ = (UniqueConstraint("model_name", "run_tag", name="uq_model_runs_name_tag"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # Identifies the configuration, e.g. "phase3:lr-median-idx".
    run_tag: Mapped[str] = mapped_column(
        String(96), nullable=False, index=True, server_default="manual"
    )
    # ``none_as_null`` stores Python None as SQL NULL rather than JSON 'null',
    # so "not evaluated yet" can be queried with IS NULL.
    params: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    cv_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    test_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    # Decision threshold actually used, kept separate for quick filtering.
    threshold: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    predictions: Mapped[list[Prediction]] = relationship(back_populates="model_run")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"ModelRun(id={self.id}, model={self.model_name!r})"


class Prediction(Base):
    """A prediction served by the web application."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    input_features: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    # "low" | "medium" | "high"; stored as text so thresholds can change
    # without a database migration.
    risk_level: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    model_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_runs.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    model_run: Mapped[ModelRun | None] = relationship(back_populates="predictions")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Prediction(id={self.id}, p={self.probability:.3f}, risk={self.risk_level!r})"
