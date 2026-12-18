"""Pydantic response schemas matching Laravel FaceVerifier contract."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model: str = Field(..., examples=["facelog-mobilefacenet:0.1"])
    embedding_dim: int = Field(..., examples=[512])
    threshold: float = Field(..., examples=[0.62])


class EmbedResponse(BaseModel):
    embedding: list[float]


class VerifyResponse(BaseModel):
    match: bool
    distance: float
    threshold: float
