from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import image_api, paper_api, report_api
from app.core.config import get_settings
from app.core.schemas import ApiInfo, HealthResponse

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="AI Agent for multimedia forensics papers, RAG QA, experiment planning, and image quality metrics.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(paper_api.router, prefix="/api/papers", tags=["papers"])
app.include_router(image_api.router, prefix="/api/images", tags=["images"])
app.include_router(report_api.router, prefix="/api/reports", tags=["reports"])


@app.get("/", response_model=ApiInfo)
def read_root() -> ApiInfo:
    return ApiInfo(
        name=settings.app_name,
        description="Multimedia forensics research assistant for watermarking, steganography, and image forensics.",
        version="0.1.0",
        features=[
            "PDF upload and text extraction",
            "Paper RAG question answering",
            "Structured paper analysis",
            "Multi-paper comparison",
            "Image metrics: MSE, PSNR, SSIM",
            "Markdown report generation",
        ],
    )


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        app_env=settings.app_env,
    )
