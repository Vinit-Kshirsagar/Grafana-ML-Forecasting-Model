import hashlib
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Literal, cast
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CursorResult,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    func,
    select,
    text,
    update,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from predictive_observability.domain import (
    AnomalyEvent,
    ForecastPoint,
    Incident,
    IncidentStatus,
    ModelInfo,
    ResidualPoint,
    ensure_utc,
    utc_now,
)

_CORRELATABLE_INCIDENT_STATUSES = ("open", "investigating")


class Base(DeclarativeBase):
    pass


class AnomalyRecord(Base):
    __tablename__ = "anomalies"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dedup_key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    source: Mapped[str] = mapped_column(String(16), index=True)
    detector: Mapped[str] = mapped_column(String(100))
    service: Mapped[str] = mapped_column(String(100), index=True)
    anomaly_type: Mapped[str] = mapped_column(String(150), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    severity: Mapped[str] = mapped_column(String(20), index=True)
    score: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str | None] = mapped_column(String(150), nullable=True)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    incident_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("incidents.incident_id"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ForecastRecord(Base):
    __tablename__ = "forecasts"

    forecast_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    service: Mapped[str] = mapped_column(String(100), index=True)
    metric: Mapped[str] = mapped_column(String(150), index=True)
    predicted: Mapped[float] = mapped_column(Float)
    lower_bound: Mapped[float] = mapped_column(Float)
    upper_bound: Mapped[float] = mapped_column(Float)
    horizon_minutes: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[str] = mapped_column(String(150), index=True)


class ResidualRecord(Base):
    __tablename__ = "residuals"

    residual_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    service: Mapped[str] = mapped_column(String(100), index=True)
    metric: Mapped[str] = mapped_column(String(150), index=True)
    actual: Mapped[float] = mapped_column(Float)
    predicted: Mapped[float] = mapped_column(Float)
    lower_bound: Mapped[float] = mapped_column(Float)
    upper_bound: Mapped[float] = mapped_column(Float)
    residual: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float)
    is_anomaly: Mapped[bool] = mapped_column(Boolean)
    direction: Mapped[str] = mapped_column(String(10))
    model_version: Mapped[str] = mapped_column(String(150))


class IncidentRecord(Base):
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    severity: Mapped[str] = mapped_column(String(20), index=True)
    status: Mapped[str] = mapped_column(String(20), index=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    affected_services: Mapped[list[str]] = mapped_column(JSON, default=list)
    anomaly_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    probable_cause: Mapped[str | None] = mapped_column(String(200), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0)
    evidence: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    recommendations: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class IncidentServiceRecord(Base):
    __tablename__ = "incident_services"

    incident_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("incidents.incident_id"), primary_key=True
    )
    service: Mapped[str] = mapped_column(String(100), primary_key=True, index=True)


class IncidentStatusRecord(Base):
    __tablename__ = "incident_status_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("incidents.incident_id"), index=True
    )
    from_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    to_status: Mapped[str] = mapped_column(String(20))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    note: Mapped[str] = mapped_column(Text, default="")


class ModelRecord(Base):
    __tablename__ = "model_records"

    model_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    name: Mapped[str] = mapped_column(String(150), index=True)
    algorithm: Mapped[str] = mapped_column(String(100))
    version: Mapped[str] = mapped_column(String(150))
    service: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    metric: Mapped[str | None] = mapped_column(String(150), nullable=True, index=True)
    training_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    training_dataset: Mapped[str] = mapped_column(Text)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    evaluation: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    artifact_path: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, default=True)


class WorkerStateRecord(Base):
    __tablename__ = "worker_state"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class SimulationRecord(Base):
    __tablename__ = "simulation_runs"

    simulation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    scenario_id: Mapped[str] = mapped_column(String(20), index=True)
    scenario_name: Mapped[str] = mapped_column(String(100))
    service: Mapped[str] = mapped_column(String(100), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    injected_condition: Mapped[str] = mapped_column(Text)
    expected_metrics: Mapped[list[str]] = mapped_column(JSON, default=list)
    expected_logs: Mapped[list[str]] = mapped_column(JSON, default=list)
    ground_truth_label: Mapped[str] = mapped_column(String(150))
    status: Mapped[str] = mapped_column(String(20), default="running")


class Database:
    def __init__(self, url: str):
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)
        # Backfill exact service associations for incidents created by earlier MVP schemas.
        with self.sessions() as session:
            incidents = session.execute(
                select(IncidentRecord.incident_id, IncidentRecord.affected_services)
            ).all()
            for incident_id, services in incidents:
                for service in services or []:
                    exists = session.scalar(
                        select(IncidentServiceRecord.incident_id).where(
                            IncidentServiceRecord.incident_id == incident_id,
                            IncidentServiceRecord.service == service,
                        )
                    )
                    if not exists:
                        session.add(IncidentServiceRecord(incident_id=incident_id, service=service))
            try:
                session.commit()
            except IntegrityError:
                # Concurrent API/worker startup may backfill the same rows; either copy is valid.
                session.rollback()

    def healthy(self) -> bool:
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    @contextmanager
    def session(self) -> Generator[Session]:
        with self.sessions() as session:
            yield session


class IntelligenceRepository:
    def __init__(self, database: Database):
        self.database = database

    @staticmethod
    def _key(*parts: object) -> str:
        return hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()

    @staticmethod
    def _anomaly(record: AnomalyRecord) -> AnomalyEvent:
        return AnomalyEvent(
            event_id=record.event_id,
            dedup_key=record.dedup_key,
            source=cast(Literal["logs", "metrics"], record.source),
            detector=record.detector,
            service=record.service,
            anomaly_type=record.anomaly_type,
            timestamp=ensure_utc(record.timestamp),
            window_start=ensure_utc(record.window_start),
            window_end=ensure_utc(record.window_end),
            severity=cast(
                Literal["informational", "low", "medium", "high", "critical"],
                record.severity,
            ),
            score=record.score,
            model_version=record.model_version,
            evidence=record.evidence or {},
            incident_id=record.incident_id,
        )

    @staticmethod
    def _incident(record: IncidentRecord) -> Incident:
        return Incident(
            incident_id=record.incident_id,
            title=record.title,
            severity=cast(
                Literal["informational", "low", "medium", "high", "critical"],
                record.severity,
            ),
            status=cast(Literal["open", "investigating", "resolved", "closed"], record.status),
            first_seen=ensure_utc(record.first_seen),
            last_seen=ensure_utc(record.last_seen),
            affected_services=record.affected_services or [],
            anomaly_ids=record.anomaly_ids or [],
            probable_cause=record.probable_cause,
            confidence=record.confidence,
            evidence=record.evidence or [],
            recommendations=record.recommendations or [],
            created_at=ensure_utc(record.created_at),
            updated_at=ensure_utc(record.updated_at),
        )

    def save_anomalies(self, events: Iterable[AnomalyEvent]) -> list[AnomalyEvent]:
        inserted: list[AnomalyEvent] = []
        for event in events:
            with self.database.session() as session:
                exists = session.scalar(
                    select(AnomalyRecord.event_id).where(AnomalyRecord.dedup_key == event.dedup_key)
                )
                if exists:
                    continue
                session.add(AnomalyRecord(**event.model_dump(exclude={"incident_id"})))
                try:
                    session.commit()
                    inserted.append(event)
                except IntegrityError:
                    session.rollback()
        return inserted

    def save_forecasts(self, points: Iterable[ForecastPoint]) -> int:
        count = 0
        with self.database.session() as session:
            for point in points:
                key = self._key(point.service, point.metric, point.timestamp.isoformat())
                values = point.model_dump()
                session.merge(ForecastRecord(forecast_key=key, **values))
                count += 1
            session.commit()
        return count

    def save_residual(self, point: ResidualPoint) -> None:
        key = self._key(point.service, point.metric, point.timestamp.isoformat())
        with self.database.session() as session:
            session.merge(ResidualRecord(residual_key=key, **point.model_dump()))
            session.commit()

    def find_forecast(
        self, service: str, metric: str, target: datetime, tolerance_seconds: int
    ) -> ForecastPoint | None:
        lower = target - timedelta(seconds=tolerance_seconds)
        upper = target + timedelta(seconds=tolerance_seconds)
        with self.database.session() as session:
            record = session.scalar(
                select(ForecastRecord)
                .where(
                    ForecastRecord.service == service,
                    ForecastRecord.metric == metric,
                    ForecastRecord.timestamp >= lower,
                    ForecastRecord.timestamp <= upper,
                )
                .order_by(desc(ForecastRecord.generated_at))
                .limit(1)
            )
            if not record:
                return None
            return ForecastPoint(
                timestamp=ensure_utc(record.timestamp),
                generated_at=ensure_utc(record.generated_at),
                service=record.service,
                metric=record.metric,
                predicted=record.predicted,
                lower_bound=record.lower_bound,
                upper_bound=record.upper_bound,
                horizon_minutes=record.horizon_minutes,
                model_name=record.model_name,
                model_version=record.model_version,
            )

    def recent_residuals(
        self, service: str, metric: str, before: datetime, limit: int = 100
    ) -> list[ResidualPoint]:
        with self.database.session() as session:
            records = session.scalars(
                select(ResidualRecord)
                .where(
                    ResidualRecord.service == service,
                    ResidualRecord.metric == metric,
                    ResidualRecord.timestamp < before,
                )
                .order_by(desc(ResidualRecord.timestamp))
                .limit(limit)
            ).all()
        return [
            ResidualPoint(
                timestamp=ensure_utc(item.timestamp),
                service=item.service,
                metric=item.metric,
                actual=item.actual,
                predicted=item.predicted,
                lower_bound=item.lower_bound,
                upper_bound=item.upper_bound,
                residual=item.residual,
                score=item.score,
                is_anomaly=item.is_anomaly,
                direction=cast(Literal["high", "low", "within"], item.direction),
                model_version=item.model_version,
            )
            for item in reversed(records)
        ]

    def list_anomalies(
        self,
        *,
        service: str | None = None,
        severity: str | None = None,
        source: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AnomalyEvent], int]:
        filters = []
        if service:
            filters.append(AnomalyRecord.service == service)
        if severity:
            filters.append(AnomalyRecord.severity == severity)
        if source:
            filters.append(AnomalyRecord.source == source)
        if start:
            filters.append(AnomalyRecord.timestamp >= start)
        if end:
            filters.append(AnomalyRecord.timestamp <= end)
        with self.database.session() as session:
            total = (
                session.scalar(select(func.count()).select_from(AnomalyRecord).where(*filters)) or 0
            )
            records = session.scalars(
                select(AnomalyRecord)
                .where(*filters)
                .order_by(desc(AnomalyRecord.timestamp))
                .offset(offset)
                .limit(limit)
            ).all()
        return [self._anomaly(item) for item in records], total

    def get_anomaly(self, event_id: str) -> AnomalyEvent | None:
        with self.database.session() as session:
            record = session.get(AnomalyRecord, event_id)
            return self._anomaly(record) if record else None

    def list_forecasts(
        self,
        *,
        service: str | None = None,
        metric: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        filters = []
        if service:
            filters.append(ForecastRecord.service == service)
        if metric:
            filters.append(ForecastRecord.metric == metric)
        if start:
            filters.append(ForecastRecord.timestamp >= start)
        if end:
            filters.append(ForecastRecord.timestamp <= end)
        with self.database.session() as session:
            total = (
                session.scalar(select(func.count()).select_from(ForecastRecord).where(*filters))
                or 0
            )
            records = session.scalars(
                select(ForecastRecord)
                .where(*filters)
                .order_by(desc(ForecastRecord.generated_at), ForecastRecord.timestamp)
                .offset(offset)
                .limit(limit)
            ).all()
        return [
            {
                "forecast_key": item.forecast_key,
                "timestamp": ensure_utc(item.timestamp),
                "generated_at": ensure_utc(item.generated_at),
                "service": item.service,
                "metric": item.metric,
                "predicted": item.predicted,
                "lower_bound": item.lower_bound,
                "upper_bound": item.upper_bound,
                "horizon_minutes": item.horizon_minutes,
                "model_name": item.model_name,
                "model_version": item.model_version,
            }
            for item in records
        ], total

    def save_incident(
        self,
        incident: Incident,
        is_new: bool = False,
        *,
        new_anomaly_ids: list[str] | None = None,
        expected_updated_at: datetime | None = None,
    ) -> bool:
        """Persist an incident and optionally claim its new anomalies in the same transaction."""
        values = incident.model_dump()
        correlating = new_anomaly_ids is not None
        with self.database.session() as session:
            existing = session.get(IncidentRecord, incident.incident_id)
            previous_services = set(
                session.scalars(
                    select(IncidentServiceRecord.service).where(
                        IncidentServiceRecord.incident_id == incident.incident_id
                    )
                )
            )
            services = previous_services | set(incident.affected_services)
            if existing is not None:
                services.update(existing.affected_services)
            values["affected_services"] = sorted(services)
            if existing is not None:
                if is_new:
                    return False
                update_values = {
                    key: value
                    for key, value in values.items()
                    if key not in {"incident_id", "status", "created_at"}
                }
                update_incident = (
                    update(IncidentRecord)
                    .where(IncidentRecord.incident_id == incident.incident_id)
                    .values(**update_values)
                )
                if correlating:
                    update_incident = update_incident.where(
                        IncidentRecord.status.in_(_CORRELATABLE_INCIDENT_STATUSES),
                        IncidentRecord.updated_at == expected_updated_at,
                    )
                if cast(CursorResult[Any], session.execute(update_incident)).rowcount != 1:
                    return False
            else:
                if correlating and not is_new:
                    return False
                session.add(IncidentRecord(**values))
                session.flush()
            session.add_all(
                [
                    IncidentServiceRecord(incident_id=incident.incident_id, service=service)
                    for service in sorted(services - previous_services)
                ]
            )
            if is_new:
                session.add(
                    IncidentStatusRecord(
                        incident_id=incident.incident_id,
                        from_status=None,
                        to_status="open",
                        timestamp=incident.created_at,
                        note="Incident created from correlated anomalies",
                    )
                )
            if new_anomaly_ids:
                expected = set(new_anomaly_ids)
                claimed = session.execute(
                    update(AnomalyRecord)
                    .where(
                        AnomalyRecord.event_id.in_(expected),
                        AnomalyRecord.incident_id.is_(None),
                    )
                    .values(incident_id=incident.incident_id)
                )
                if cast(CursorResult[Any], claimed).rowcount != len(expected):
                    return False
            session.commit()
            return True

    def attach_anomalies(self, incident_id: str, event_ids: list[str]) -> None:
        with self.database.session() as session:
            session.execute(
                update(AnomalyRecord)
                .where(AnomalyRecord.event_id.in_(event_ids), AnomalyRecord.incident_id.is_(None))
                .values(incident_id=incident_id)
            )
            session.commit()

    def unassigned_anomalies(self, since: datetime) -> list[AnomalyEvent]:
        with self.database.session() as session:
            records = session.scalars(
                select(AnomalyRecord)
                .where(AnomalyRecord.incident_id.is_(None), AnomalyRecord.timestamp >= since)
                .order_by(AnomalyRecord.timestamp)
            ).all()
        return [self._anomaly(item) for item in records]

    def incident_anomalies(self, incident_id: str) -> list[AnomalyEvent]:
        with self.database.session() as session:
            records = session.scalars(
                select(AnomalyRecord)
                .where(AnomalyRecord.incident_id == incident_id)
                .order_by(AnomalyRecord.timestamp)
            ).all()
        return [self._anomaly(item) for item in records]

    def get_incident(self, incident_id: str) -> Incident | None:
        with self.database.session() as session:
            record = session.get(IncidentRecord, incident_id)
            return self._incident(record) if record else None

    def list_incidents(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        service: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Incident], int]:
        filters = []
        if status:
            filters.append(IncidentRecord.status == status)
        if severity:
            filters.append(IncidentRecord.severity == severity)
        if start:
            filters.append(IncidentRecord.first_seen >= start)
        if end:
            filters.append(IncidentRecord.first_seen <= end)
        with self.database.session() as session:
            query = select(IncidentRecord).where(*filters)
            count_query = select(func.count()).select_from(IncidentRecord).where(*filters)
            if service:
                join_condition = IncidentServiceRecord.incident_id == IncidentRecord.incident_id
                query = query.join(IncidentServiceRecord, join_condition).where(
                    IncidentServiceRecord.service == service
                )
                count_query = count_query.join(IncidentServiceRecord, join_condition).where(
                    IncidentServiceRecord.service == service
                )
            records = session.scalars(
                query.order_by(desc(IncidentRecord.last_seen)).offset(offset).limit(limit)
            ).all()
            total = session.scalar(count_query) or 0
        return [self._incident(item) for item in records], total

    def open_incidents(self) -> list[Incident]:
        with self.database.session() as session:
            records = session.scalars(
                select(IncidentRecord).where(
                    IncidentRecord.status.in_(_CORRELATABLE_INCIDENT_STATUSES)
                )
            ).all()
        return [self._incident(item) for item in records]

    def transition_incident(
        self, incident_id: str, new_status: IncidentStatus, note: str = ""
    ) -> Incident:
        allowed = {
            "open": {"investigating", "resolved"},
            "investigating": {"resolved", "open"},
            "resolved": {"closed", "investigating"},
            "closed": set(),
        }
        with self.database.session() as session:
            record = session.get(IncidentRecord, incident_id)
            if not record:
                raise KeyError(incident_id)
            if new_status not in allowed[record.status]:
                raise ValueError(f"Invalid transition: {record.status} -> {new_status}")
            previous = record.status
            now = utc_now()
            record.status = new_status
            record.updated_at = now
            session.add(
                IncidentStatusRecord(
                    incident_id=incident_id,
                    from_status=previous,
                    to_status=new_status,
                    timestamp=now,
                    note=note,
                )
            )
            session.commit()
            return self._incident(record)

    def incident_history(self, incident_id: str) -> list[dict[str, Any]]:
        with self.database.session() as session:
            records = session.scalars(
                select(IncidentStatusRecord)
                .where(IncidentStatusRecord.incident_id == incident_id)
                .order_by(IncidentStatusRecord.timestamp)
            ).all()
        return [
            {
                "from_status": item.from_status,
                "to_status": item.to_status,
                "timestamp": ensure_utc(item.timestamp),
                "note": item.note,
            }
            for item in records
        ]

    def upsert_model(self, info: ModelInfo) -> None:
        with self.database.session() as session:
            session.merge(ModelRecord(**info.model_dump()))
            session.commit()

    def list_models(self, active_only: bool = False) -> list[ModelInfo]:
        with self.database.session() as session:
            query = select(ModelRecord).order_by(ModelRecord.name, ModelRecord.service)
            if active_only:
                query = query.where(ModelRecord.active.is_(True))
            records = session.scalars(query).all()
        return [
            ModelInfo(
                model_key=item.model_key,
                name=item.name,
                algorithm=item.algorithm,
                version=item.version,
                service=item.service,
                metric=item.metric,
                training_timestamp=ensure_utc(item.training_timestamp),
                training_dataset=item.training_dataset,
                configuration=item.configuration or {},
                evaluation=item.evaluation or {},
                artifact_path=item.artifact_path,
                active=item.active,
            )
            for item in records
        ]

    def get_model(self, model_key: str) -> ModelInfo | None:
        with self.database.session() as session:
            item = session.get(ModelRecord, model_key)
            if not item:
                return None
            return ModelInfo(
                model_key=item.model_key,
                name=item.name,
                algorithm=item.algorithm,
                version=item.version,
                service=item.service,
                metric=item.metric,
                training_timestamp=ensure_utc(item.training_timestamp),
                training_dataset=item.training_dataset,
                configuration=item.configuration or {},
                evaluation=item.evaluation or {},
                artifact_path=item.artifact_path,
                active=item.active,
            )

    def set_state(self, key: str, value: dict[str, Any]) -> None:
        with self.database.session() as session:
            session.merge(WorkerStateRecord(key=key, value=value, updated_at=utc_now()))
            session.commit()

    def get_state(self, key: str) -> dict[str, Any] | None:
        with self.database.session() as session:
            record = session.get(WorkerStateRecord, key)
            if not record:
                return None
            return {
                "value": record.value,
                "updated_at": ensure_utc(record.updated_at),
            }

    def counts(self) -> dict[str, int]:
        with self.database.session() as session:
            anomalies = session.scalar(select(func.count()).select_from(AnomalyRecord)) or 0
            open_incidents = (
                session.scalar(
                    select(func.count())
                    .select_from(IncidentRecord)
                    .where(IncidentRecord.status.in_(["open", "investigating"]))
                )
                or 0
            )
            forecasts = session.scalar(select(func.count()).select_from(ForecastRecord)) or 0
        return {"anomalies": anomalies, "open_incidents": open_incidents, "forecasts": forecasts}

    def create_simulation(
        self,
        scenario_id: str,
        scenario_name: str,
        service: str,
        started_at: datetime,
        ended_at: datetime,
        expected_metrics: list[str],
        expected_logs: list[str],
    ) -> dict[str, Any]:
        values = {
            "simulation_id": str(uuid4()),
            "scenario_id": scenario_id,
            "scenario_name": scenario_name,
            "service": service,
            "started_at": started_at,
            "ended_at": ended_at,
            "injected_condition": f"{scenario_name} on {service}",
            "expected_metrics": expected_metrics,
            "expected_logs": expected_logs,
            "ground_truth_label": f"{scenario_id}:{scenario_name}",
            "status": "running",
        }
        with self.database.session() as session:
            session.add(SimulationRecord(**values))
            session.commit()
        return values

    def stop_simulation(self, scenario_id: str, service: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.database.session() as session:
            record = session.scalar(
                select(SimulationRecord)
                .where(
                    SimulationRecord.scenario_id == scenario_id,
                    SimulationRecord.service == service,
                    SimulationRecord.status == "running",
                )
                .order_by(desc(SimulationRecord.started_at))
            )
            if record is None:
                return None
            record.ended_at = now
            record.status = "stopped"
            session.commit()
            return {
                "simulation_id": record.simulation_id,
                "scenario_id": record.scenario_id,
                "scenario_name": record.scenario_name,
                "service": record.service,
                "started_at": ensure_utc(record.started_at),
                "ended_at": ensure_utc(record.ended_at),
                "injected_condition": record.injected_condition,
                "expected_metrics": record.expected_metrics,
                "expected_logs": record.expected_logs,
                "ground_truth_label": record.ground_truth_label,
                "status": record.status,
            }

    def metric_simulation_windows(
        self, service: str, metric: str, start: datetime, end: datetime
    ) -> list[tuple[datetime, datetime]]:
        """Return labelled metric failure windows overlapping the requested history."""
        with self.database.session() as session:
            runs = session.scalars(
                select(SimulationRecord).where(
                    SimulationRecord.service == service,
                    SimulationRecord.started_at < end,
                    SimulationRecord.ended_at > start,
                )
            ).all()
        return [
            (ensure_utc(run.started_at), ensure_utc(run.ended_at))
            for run in runs
            if metric in run.expected_metrics and run.started_at < run.ended_at
        ]

    def list_simulations(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.database.session() as session:
            records = session.scalars(
                select(SimulationRecord).order_by(desc(SimulationRecord.started_at)).limit(limit)
            ).all()
        return [
            {
                "simulation_id": item.simulation_id,
                "scenario_id": item.scenario_id,
                "scenario_name": item.scenario_name,
                "service": item.service,
                "started_at": ensure_utc(item.started_at),
                "ended_at": ensure_utc(item.ended_at),
                "injected_condition": item.injected_condition,
                "expected_metrics": item.expected_metrics,
                "expected_logs": item.expected_logs,
                "ground_truth_label": item.ground_truth_label,
                "status": (
                    "stopped"
                    if item.status == "stopped"
                    else "completed"
                    if ensure_utc(item.ended_at) <= utc_now()
                    else item.status
                ),
            }
            for item in records
        ]
