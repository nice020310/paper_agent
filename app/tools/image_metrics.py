from typing import Dict


def calculate_image_metrics(original_path: str, processed_path: str) -> Dict[str, float]:
    """Calculate MSE, PSNR, and SSIM for two images.

    Implemented in Step 3.
    """
    raise NotImplementedError("Image metrics will be implemented in Step 3.")


def calculate_ber() -> Dict[str, str]:
    """Placeholder for bit error rate calculation.

    BER needs original and extracted binary watermark sequences. The MVP keeps
    this interface visible and returns an explanatory result later.
    """
    raise NotImplementedError("BER placeholder will be implemented in Step 3.")
