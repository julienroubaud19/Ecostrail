"""Cost calculator: electricity, GPU rental, carbon pricing, and CO2 computation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ecostral.config import SECRETS


@dataclass
class CostBreakdown:
    """Full cost breakdown for one optimization run."""
    energy_kwh: float
    co2_kg: float
    electricity_cost_eur: float
    gpu_cost_eur: float
    carbon_cost_eur: float
    total_cost_eur: float
    runtime_hours: float

    def to_dict(self) -> dict:
        return {
            "energy_kwh": round(self.energy_kwh, 6),
            "co2_kg": round(self.co2_kg, 6),
            "electricity_cost_eur": round(self.electricity_cost_eur, 6),
            "gpu_cost_eur": round(self.gpu_cost_eur, 6),
            "carbon_cost_eur": round(self.carbon_cost_eur, 6),
            "total_cost_eur": round(self.total_cost_eur, 6),
            "runtime_hours": round(self.runtime_hours, 6),
        }


class CostCalculator:
    """
    Computes CO₂ emissions and monetary costs from measured energy.

    Formulas from CLAUDE.md §6:
        CO₂_kg = Energy_kWh × CarbonIntensity_kg/kWh
        Cost_electricity = Energy_kWh × Price_kWh
        Cost_gpu = Runtime_hours × GPU_hourly
        Cost_carbon = CO₂_kg × CarbonPrice
        TotalCost = Cost_electricity + Cost_gpu + Cost_carbon
    """

    def __init__(
        self,
        electricity_price_eur_kwh: Optional[float] = None,
        gpu_hourly_cost_eur: Optional[float] = None,
        carbon_intensity_kg_kwh: Optional[float] = None,
        carbon_price_eur_per_kg: Optional[float] = None,
    ):
        self.electricity_price = electricity_price_eur_kwh or SECRETS.electricity_price_eur_kwh
        self.gpu_hourly = gpu_hourly_cost_eur or SECRETS.gpu_hourly_cost_eur
        self.carbon_intensity = carbon_intensity_kg_kwh or SECRETS.carbon_intensity_kg_kwh
        self.carbon_price = carbon_price_eur_per_kg or SECRETS.carbon_price_eur_per_kg

    def compute(
        self,
        energy_kwh: float,
        runtime_hours: float,
        include_carbon_cost: bool = True,
    ) -> CostBreakdown:
        """
        Compute the full cost breakdown.

        Args:
            energy_kwh: Measured GPU energy in kWh.
            runtime_hours: Wall-clock runtime in hours.
            include_carbon_cost: Whether to price CO₂ (default True).

        Returns:
            CostBreakdown with all components.
        """
        co2_kg = energy_kwh * self.carbon_intensity

        cost_electricity = energy_kwh * self.electricity_price
        cost_gpu = runtime_hours * self.gpu_hourly
        cost_carbon = co2_kg * self.carbon_price if include_carbon_cost else 0.0

        total = cost_electricity + cost_gpu + cost_carbon

        return CostBreakdown(
            energy_kwh=energy_kwh,
            co2_kg=co2_kg,
            electricity_cost_eur=cost_electricity,
            gpu_cost_eur=cost_gpu,
            carbon_cost_eur=cost_carbon,
            total_cost_eur=total,
            runtime_hours=runtime_hours,
        )
