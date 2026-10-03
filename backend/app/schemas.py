from __future__ import annotations

from pydantic import BaseModel, Field

from ml import config as C


class ScenarioIn(BaseModel):
    rain_24h_mm: float = Field(100, ge=0, le=600, description="Rainfall over 24 hours (mm)")
    peak_intensity_mm_hr: float | None = Field(None, ge=0, le=250, description="Peak 1-hour intensity; default = share of 24-h total")
    urbanization_pct: float = Field(0, ge=0, le=200, description="Increase in built-up land (%)")
    drain_capacity_mm_hr: float | None = Field(None, ge=1, le=100, description="Leave empty to use the Kirloskar-calibrated capacity")
    drain_blockage_pct: float = Field(0, ge=0, le=90, description="Capacity lost to silt/garbage (delayed maintenance)")
    wet_antecedent: bool = Field(False, description="Ground and lakes already saturated by earlier rain")
    reservoir_release: bool = Field(False, description="Osman Sagar / Himayat Sagar gates opened into the Musi")


class SaveScenarioIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    params: ScenarioIn
