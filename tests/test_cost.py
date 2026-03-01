"""Tests for cost calculator."""

import pytest
from unittest.mock import patch, MagicMock

from ecostral.cost.calculator import CostCalculator, CostBreakdown


@pytest.fixture
def calculator():
    return CostCalculator(
        electricity_price_eur_kwh=0.12,
        gpu_hourly_cost_eur=3.50,
        carbon_intensity_kg_kwh=0.233,
        carbon_price_eur_per_kg=0.05,
    )


def test_cost_breakdown_basic(calculator):
    result = calculator.compute(energy_kwh=0.001, runtime_hours=0.01)

    assert isinstance(result, CostBreakdown)
    assert result.energy_kwh == pytest.approx(0.001)
    assert result.runtime_hours == pytest.approx(0.01)


def test_co2_computation(calculator):
    result = calculator.compute(energy_kwh=1.0, runtime_hours=1.0)
    # CO2 = 1.0 kWh × 0.233 kg/kWh = 0.233 kg
    assert result.co2_kg == pytest.approx(0.233, rel=1e-4)


def test_electricity_cost(calculator):
    result = calculator.compute(energy_kwh=2.0, runtime_hours=0.0)
    # Cost_electricity = 2.0 × 0.12 = 0.24 EUR
    assert result.electricity_cost_eur == pytest.approx(0.24, rel=1e-4)


def test_gpu_cost(calculator):
    result = calculator.compute(energy_kwh=0.0, runtime_hours=2.0)
    # Cost_gpu = 2.0 × 3.50 = 7.0 EUR
    assert result.gpu_cost_eur == pytest.approx(7.0, rel=1e-4)


def test_carbon_cost(calculator):
    result = calculator.compute(energy_kwh=1.0, runtime_hours=0.0)
    # CO2 = 0.233 kg; Cost_carbon = 0.233 × 0.05 = 0.01165 EUR
    assert result.carbon_cost_eur == pytest.approx(0.01165, rel=1e-3)


def test_total_cost_equals_sum(calculator):
    result = calculator.compute(energy_kwh=0.001, runtime_hours=0.01)
    expected = (
        result.electricity_cost_eur
        + result.gpu_cost_eur
        + result.carbon_cost_eur
    )
    assert result.total_cost_eur == pytest.approx(expected, rel=1e-6)


def test_no_carbon_cost(calculator):
    result = calculator.compute(energy_kwh=1.0, runtime_hours=1.0, include_carbon_cost=False)
    assert result.carbon_cost_eur == 0.0
    assert result.total_cost_eur == pytest.approx(
        result.electricity_cost_eur + result.gpu_cost_eur
    )


def test_zero_energy_zero_cost(calculator):
    result = calculator.compute(energy_kwh=0.0, runtime_hours=0.0)
    assert result.co2_kg == 0.0
    assert result.electricity_cost_eur == 0.0
    assert result.carbon_cost_eur == 0.0
    assert result.total_cost_eur == 0.0


def test_cost_breakdown_to_dict(calculator):
    result = calculator.compute(energy_kwh=0.001, runtime_hours=0.01)
    d = result.to_dict()
    assert "energy_kwh" in d
    assert "co2_kg" in d
    assert "electricity_cost_eur" in d
    assert "gpu_cost_eur" in d
    assert "carbon_cost_eur" in d
    assert "total_cost_eur" in d


def test_large_scale_cost(calculator):
    """Verify cost for a 24-hour H100 run at 400W."""
    hours = 24.0
    power_w = 400.0
    energy_kwh = power_w * hours / 1000.0  # 9.6 kWh
    result = calculator.compute(energy_kwh=energy_kwh, runtime_hours=hours)

    assert result.co2_kg == pytest.approx(9.6 * 0.233, rel=1e-3)
    assert result.gpu_cost_eur == pytest.approx(24.0 * 3.50, rel=1e-3)
    assert result.total_cost_eur > 84.0  # At minimum the GPU cost
