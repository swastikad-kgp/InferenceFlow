from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    model: str = Field(min_length=1)
    text: str = Field(min_length=1,max_length=10000)


class InferenceResponse(BaseModel):
    request_id: str
    model: str
    prediction: str
    confidence: float
    latency_ms: float