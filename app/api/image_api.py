from fastapi import APIRouter

from app.core.schemas import PlaceholderResponse

router = APIRouter()


@router.get("/status", response_model=PlaceholderResponse)
def image_status() -> PlaceholderResponse:
    return PlaceholderResponse(
        message="Image API is ready.",
        next_step="Step 3 will add image upload and MSE, PSNR, SSIM calculation.",
        metadata={"module": "image_api"},
    )
