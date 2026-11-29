"""Pydantic request and response schemas for PROJECT ECHO API."""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class SessionStartRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    round_number: int = Field(default=1, ge=1, le=999)
    notes: Optional[str] = Field(default=None, max_length=500)


class SessionEndRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    round_id: Optional[int] = Field(default=None, ge=1)
    outcome: str = Field(default="completed", max_length=64)
    survival_time_sec: float = Field(default=0.0, ge=0.0)
    enemies_defeated: int = Field(default=0, ge=0)


class MovementSample(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    round_id: Optional[int] = Field(default=None, ge=1)
    round_number: int = Field(default=1, ge=1, le=999)
    timestamp_ms: float = Field(..., ge=0.0)
    pos_x: float
    pos_z: float
    move_x: float
    move_z: float
    velocity: float = Field(..., ge=0.0)
    move_direction: int = Field(..., ge=0, le=8)
    sprint_state: int = Field(default=0, ge=0, le=1)
    jump_state: int = Field(default=0, ge=0, le=1)
    dodge_state: int = Field(default=0, ge=0, le=1)
    nearest_enemy_dist: float = Field(default=50.0, ge=0.0)
    nearest_cover_dist: float = Field(default=25.0, ge=0.0)
    next_movement_label: Optional[int] = Field(default=None, ge=0, le=8)


class RecordBatchRequest(BaseModel):
    records: List[MovementSample] = Field(..., min_length=1, max_length=2000)


class TrainingStartRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, max_length=128)
    round_number: int = Field(default=1, ge=1, le=999)
    epochs: int = Field(default=35, ge=5, le=150)
    continue_training: bool = Field(default=False)
    scope: str = Field(default="all", pattern="^(all|session)$")


class PredictionRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    round_number: int = Field(default=2, ge=1, le=999)
    timestamp_ms: float = Field(default=0.0, ge=0.0)
    records: List[MovementSample] = Field(default_factory=list, max_length=100)
    last_prediction_id: Optional[int] = Field(default=None, ge=1)
    actual_class: Optional[int] = Field(default=None, ge=0, le=8)
