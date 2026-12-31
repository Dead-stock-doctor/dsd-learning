from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, Text, func
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from .settings import settings

SCHEMA = "learning"


class Base(DeclarativeBase):
    pass


class Outcome(Base):
    __tablename__ = "outcome"
    __table_args__ = {"schema": SCHEMA}
    learning_on: Mapped[bool] = mapped_column(Boolean, primary_key=True)
    sim_day: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[str] = mapped_column(Text, primary_key=True)
    category: Mapped[str] = mapped_column(Text)
    hours_to_expiry: Mapped[float] = mapped_column(Float)
    bucket: Mapped[str] = mapped_column(Text)
    revenue: Mapped[float] = mapped_column(Float)
    units_sold: Mapped[int] = mapped_column(Integer)
    units_wasted: Mapped[int] = mapped_column(Integer)
    actions: Mapped[list] = mapped_column(JSON)  # list of ActionRecord dicts
    total_revenue: Mapped[float | None] = mapped_column(Float, nullable=True)  # the batch's whole life (D68)
    total_units_sold: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BatchRegret(Base):
    __tablename__ = "batch_regret"
    __table_args__ = {"schema": SCHEMA}
    learning_on: Mapped[bool] = mapped_column(Boolean, primary_key=True)
    sim_day: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[str] = mapped_column(Text, primary_key=True)
    category: Mapped[str] = mapped_column(Text)
    bucket: Mapped[str] = mapped_column(Text)
    actual: Mapped[float] = mapped_column(Float)
    best: Mapped[float] = mapped_column(Float)
    best_arm: Mapped[float] = mapped_column(Float)
    regret: Mapped[float] = mapped_column(Float)
    recovery_by_arm: Mapped[dict] = mapped_column(JSON)


class NightlyRun(Base):
    __tablename__ = "nightly_run"
    __table_args__ = {"schema": SCHEMA}
    learning_on: Mapped[bool] = mapped_column(Boolean, primary_key=True)
    sim_day: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(Text, default="running")
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DailyRegret(Base):
    __tablename__ = "daily_regret"
    __table_args__ = {"schema": SCHEMA}
    sim_day: Mapped[int] = mapped_column(Integer, primary_key=True)
    learning_on: Mapped[bool] = mapped_column(Boolean, primary_key=True)
    total_regret: Mapped[float] = mapped_column(Float)


class OfferSeen(Base):
    """An agent offer already turned into a lesson (D72), so a later night does not count it again."""
    __tablename__ = "offer_seen"
    __table_args__ = {"schema": SCHEMA}
    deal_id: Mapped[str] = mapped_column(Text, primary_key=True)
    sim_day: Mapped[int] = mapped_column(Integer)
    seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


engine = create_async_engine(settings.database_url, pool_pre_ping=True)
Session = async_sessionmaker(engine, expire_on_commit=False)
