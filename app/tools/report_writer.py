from pathlib import Path
from uuid import uuid4


def write_markdown_report(content: str, output_path: Path) -> Path:
    """Atomically write a UTF-8 Markdown report to a server-owned path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return path
