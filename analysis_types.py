"""Types for the optional analysis attached to an incident."""
from typing import TypedDict


class Detection(TypedDict):
    label: str
    confidence: float
    box: list[float]


class VisionResult(TypedDict):
    model: str
    detections: list[Detection]


class VoiceResult(TypedDict):
    model: str
    text: str


class IncidentAnalysis(TypedDict):
    vision: VisionResult | None
    voice: VoiceResult | None
