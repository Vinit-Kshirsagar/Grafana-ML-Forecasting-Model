from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from predictive_observability import __version__
from predictive_observability.config import PlatformConfig, load_config
from predictive_observability.domain import IncidentStatus, SimulationRequest
from predictive_observability.logging_utils import configure_logging
from predictive_observability.settings import Settings, get_settings
from predictive_observability.storage import Database, IntelligenceRepository
from predictive_observability.telemetry import OPEN_INCIDENTS, metrics_response


class StatusUpdate(BaseModel):
    status: IncidentStatus
    note: str = Field(default="", max_length=2000)


def create_app(
    settings: Settings | None = None,
    config: PlatformConfig | None = None,
    database: Database | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_directories()
    config = config or load_config(settings.service_config)
    database = database or Database(settings.database_url)
    database.create_schema()
    repository = IntelligenceRepository(database)
    app = FastAPI(
        title="Predictive Observability Intelligence API",
        version=__version__,
        description=(
            "Evidence-backed anomalies, forecasts, model metadata, and correlated incidents."
        ),
    )
    app.state.repository = repository
    app.state.config = config

    def repo(request: Request) -> IntelligenceRepository:
        return request.app.state.repository

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "service": "predictive-observability",
            "version": __version__,
            "documentation": "/docs",
            "health": "/health",
        }

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        database_healthy = repo(request).database.healthy()
        return {
            "status": "healthy" if database_healthy else "unhealthy",
            "version": __version__,
            "database": database_healthy,
            "worker": repo(request).get_state("worker"),
        }

    @app.get("/api/v1/anomalies")
    def anomalies(
        request: Request,
        service: str | None = None,
        severity: Literal["informational", "low", "medium", "high", "critical"] | None = None,
        source: Literal["logs", "metrics"] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = repo(request).list_anomalies(
            service=service,
            severity=severity,
            source=source,
            start=start,
            end=end,
            limit=limit,
            offset=offset,
        )
        return jsonable_encoder({"items": items, "total": total, "limit": limit, "offset": offset})

    @app.get("/api/v1/anomalies/{event_id}")
    def anomaly(request: Request, event_id: str) -> dict[str, Any]:
        item = repo(request).get_anomaly(event_id)
        if not item:
            raise HTTPException(404, "Anomaly not found")
        return jsonable_encoder(item)

    @app.get("/api/v1/incidents")
    def incidents(
        request: Request,
        status: IncidentStatus | None = None,
        severity: Literal["informational", "low", "medium", "high", "critical"] | None = None,
        service: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = repo(request).list_incidents(
            status=status,
            severity=severity,
            service=service,
            start=start,
            end=end,
            limit=limit,
            offset=offset,
        )
        return jsonable_encoder({"items": items, "total": total, "limit": limit, "offset": offset})

    @app.get("/api/v1/incidents/{incident_id}")
    def incident(request: Request, incident_id: str) -> dict[str, Any]:
        repository = repo(request)
        item = repository.get_incident(incident_id)
        if not item:
            raise HTTPException(404, "Incident not found")
        return jsonable_encoder(
            {
                **item.model_dump(),
                "history": repository.incident_history(incident_id),
                "anomalies": repository.incident_anomalies(incident_id),
            }
        )

    @app.patch("/api/v1/incidents/{incident_id}")
    def update_incident(request: Request, incident_id: str, update: StatusUpdate) -> dict[str, Any]:
        try:
            item = repo(request).transition_incident(incident_id, update.status, update.note)
        except KeyError:
            raise HTTPException(404, "Incident not found") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        return jsonable_encoder(item)

    @app.get("/api/v1/forecasts")
    def forecasts(
        request: Request,
        service: str | None = None,
        metric: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = Query(default=500, ge=1, le=5000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = repo(request).list_forecasts(
            service=service,
            metric=metric,
            start=start,
            end=end,
            limit=limit,
            offset=offset,
        )
        return {"items": jsonable_encoder(items), "total": total, "limit": limit, "offset": offset}

    @app.get("/api/v1/models")
    def models(request: Request, active_only: bool = False) -> dict[str, Any]:
        items = repo(request).list_models(active_only)
        return jsonable_encoder({"items": items, "total": len(items)})

    @app.post("/api/v1/simulations", status_code=201)
    def create_simulation(request: Request, simulation: SimulationRequest) -> dict[str, Any]:
        configuration = request.app.state.config
        scenario = configuration.scenarios.get(simulation.scenario_id)
        service = configuration.services.get(simulation.service)
        if not scenario:
            raise HTTPException(400, "Unknown scenario")
        if not service:
            raise HTTPException(400, "Unknown service")
        if not service.demo_url:
            raise HTTPException(409, "Service does not support failure simulation")
        try:
            response = httpx.post(
                f"{service.demo_url}/simulate/{scenario.name}",
                json={"duration_seconds": simulation.duration_seconds},
                timeout=10,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"Demonstration service rejected simulation: {exc}") from None
        started_at = datetime.now(UTC)
        ended_at = started_at + timedelta(seconds=simulation.duration_seconds)
        result = repo(request).create_simulation(
            simulation.scenario_id,
            scenario.name,
            simulation.service,
            started_at,
            ended_at,
            scenario.expected_metrics,
            scenario.expected_logs,
        )
        return jsonable_encoder({"simulation": result, "demonstration_service": response.json()})

    @app.delete("/api/v1/simulations/active")
    def stop_simulation(request: Request, scenario_id: str, service: str) -> dict[str, Any]:
        configuration = request.app.state.config
        scenario = configuration.scenarios.get(scenario_id)
        target = configuration.services.get(service)
        if not scenario:
            raise HTTPException(400, "Unknown scenario")
        if not target:
            raise HTTPException(400, "Unknown service")
        if not target.demo_url:
            raise HTTPException(409, "Service does not support failure simulation")
        try:
            response = httpx.delete(f"{target.demo_url}/simulate/{scenario.name}", timeout=10)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(
                502, f"Demonstration service rejected simulation stop: {exc}"
            ) from None
        stopped = repo(request).stop_simulation(scenario_id, service)
        return jsonable_encoder(
            {"simulation": stopped, "demonstration_service": response.json()}
        )

    @app.get("/api/v1/simulations")
    def simulations(
        request: Request, limit: int = Query(default=100, ge=1, le=1000)
    ) -> dict[str, Any]:
        return jsonable_encoder({"items": repo(request).list_simulations(limit)})

    @app.get("/metrics")
    def metrics(request: Request) -> Response:
        OPEN_INCIDENTS.set(repo(request).counts()["open_incidents"])
        return metrics_response()

    return app


def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    application = create_app(settings)
    uvicorn.run(application, host=settings.api_host, port=settings.api_port, log_config=None)


if __name__ == "__main__":
    run()
