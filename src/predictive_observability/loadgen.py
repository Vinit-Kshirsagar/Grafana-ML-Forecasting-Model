"""Repeating checkout traffic. A one-hour sine cycle is the default season."""

import json
import math
import os
import time

import httpx


def traffic_rate(
    at: float,
    *,
    cycle_seconds: float,
    min_rps: float,
    max_rps: float,
    surge: bool = False,
    multiplier: float = 5,
) -> float:
    """Map the clock onto a repeating wave, then apply the traffic-spike switch."""
    if cycle_seconds <= 0:
        raise ValueError("cycle_seconds must be positive")
    phase = (at % cycle_seconds) / cycle_seconds
    wave = 0.5 + 0.5 * math.sin(2 * math.pi * phase)
    rate = min_rps + (max_rps - min_rps) * wave
    if surge:
        rate *= multiplier
    return max(rate, 0.05)


def active_scenarios(base_url: str) -> list[str]:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/simulations", timeout=2)
        response.raise_for_status()
        active = response.json().get("active", [])
        return [str(item) for item in active]
    except httpx.HTTPError:
        return []


def surge_enabled(*scenario_lists: list[str]) -> bool:
    return any("traffic_surge" in scenarios for scenarios in scenario_lists)


def main() -> None:
    gateway = os.getenv("GATEWAY_URL", "http://api-gateway:8080")
    payment = os.getenv("PAYMENT_URL", "http://payment-service:8080")
    cycle_seconds = float(os.getenv("TRAFFIC_CYCLE_SECONDS", "3600"))
    min_rps = float(os.getenv("TRAFFIC_MIN_RPS", "0.4"))
    max_rps = float(os.getenv("TRAFFIC_MAX_RPS", "1.6"))
    multiplier = float(os.getenv("TRAFFIC_SURGE_MULTIPLIER", "5"))
    while True:
        started = time.perf_counter()
        surge = surge_enabled(active_scenarios(gateway), active_scenarios(payment))
        rate = traffic_rate(
            time.time(),
            cycle_seconds=cycle_seconds,
            min_rps=min_rps,
            max_rps=max_rps,
            surge=surge,
            multiplier=multiplier,
        )
        try:
            httpx.post(
                f"{gateway.rstrip('/')}/api/checkout",
                json={"amount_cents": 2500},
                timeout=15,
            )
        except httpx.HTTPError as exc:
            print(
                json.dumps(
                    {
                        "level": "ERROR",
                        "service": "load-generator",
                        "message": f"Checkout request failed: {exc}",
                    }
                ),
                flush=True,
            )
        delay = max(0.0, (1 / rate) - (time.perf_counter() - started))
        time.sleep(delay)


if __name__ == "__main__":
    main()
