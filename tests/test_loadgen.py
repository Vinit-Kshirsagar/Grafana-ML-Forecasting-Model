import pytest

from predictive_observability.loadgen import surge_enabled, traffic_rate


def test_traffic_cycle_repeats_and_surge_multiplies_it():
    cycle = 3600
    minimum, maximum = 0.4, 1.6
    peak = traffic_rate(
        cycle * 0.25, cycle_seconds=cycle, min_rps=minimum, max_rps=maximum
    )
    trough = traffic_rate(
        cycle * 0.75, cycle_seconds=cycle, min_rps=minimum, max_rps=maximum
    )
    assert peak == pytest.approx(maximum)
    assert trough == pytest.approx(minimum)
    assert traffic_rate(
        cycle * 0.25, cycle_seconds=cycle, min_rps=minimum, max_rps=maximum
    ) == pytest.approx(
        traffic_rate(cycle * 1.25, cycle_seconds=cycle, min_rps=minimum, max_rps=maximum)
    )
    assert traffic_rate(
        cycle * 0.25,
        cycle_seconds=cycle,
        min_rps=minimum,
        max_rps=maximum,
        surge=True,
        multiplier=5,
    ) == pytest.approx(maximum * 5)


def test_surge_flag_comes_from_either_service():
    assert surge_enabled(["cpu_spike"], []) is False
    assert surge_enabled(["traffic_surge"], []) is True
    assert surge_enabled([], ["traffic_surge"]) is True
