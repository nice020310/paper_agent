from fastapi import APIRouter

from app.core.schemas import PlaceholderResponse

router = APIRouter()


@router.get("/status", response_model=PlaceholderResponse)
def report_status() -> PlaceholderResponse:
    return PlaceholderResponse(
        message="Report API is ready.",
        next_step="Step 4 will add Markdown report generation.",
        metadata={"module": "report_api"},
    )
