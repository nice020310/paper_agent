from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app_name: str
    app_env: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ApiInfo(BaseModel):
    name: str
    description: str
    version: str
    features: List[str]


class PlaceholderResponse(BaseModel):
    message: str
    next_step: Optional[str] = None
    metadata: Dict[str, str] = Field(default_factory=dict)


class PdfPageText(BaseModel):
    page_number: int
    text: str
    char_count: int


class PdfUploadResponse(BaseModel):
    file_id: str
    filename: str
    saved_path: str
    page_count: int
    total_chars: int
    pages: List[PdfPageText]
