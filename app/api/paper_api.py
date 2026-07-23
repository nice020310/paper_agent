from pathlib import Path
from uuid import uuid4
from pydantic import BaseModel
from app.rag.text_splitter import split_text
from app.rag.rag_engine import RagEngine
from fastapi import APIRouter,File,HTTPException,UploadFile
from app.rag.pdf_loader import load_pdf_pages
from app.agents.paper_agent import analyze_paper

PAPER_ENGINES = {}
PAPER_RECORDS = {}


class AskRequest(BaseModel):
    file_id: str
    question: str
    top_k: int = 3


class AnalyzeRequest(BaseModel):
    file_id: str


router = APIRouter()

UPLOAD_DIR=Path("app/storage/uploads/")

@router.get("/status")
def paper_status():
    return {
        "message":"Paper API is ready.",
    }

@router.post("/upload")
async def upload_paper(file: UploadFile = File(...)):
    '''
    接收PDF，保存到本地，然后解析文本
    '''
    # TODO 1: 判断文件名是否存在
    # 提示：file.filename
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename was provided.")
    # TODO 2: 判断是不是 PDF
    # 提示：file.filename.lower().endswith(".pdf")
    if not file.filename.lower().endswith(".pdf"):#函数的作用是判断文件名是否以.pdf结尾，如果不是就抛出异常
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    # TODO 3: 确保上传目录存在
    # 提示：UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    # TODO 4: 生成一个唯一文件名，避免重名覆盖
    # 提示：uuid4().hex
    file_id = uuid4().hex
    
    # TODO 5: 拼出保存路径
    # 提示：UPLOAD_DIR / f"{file_id}_{file.filename}"
    safe_filename = Path(file.filename).name
    saved_path = UPLOAD_DIR / f"{file_id}_{safe_filename}"

    # TODO 6: 读取上传文件内容
    # 提示：content = await file.read()
    content = await file.read()
    # TODO 7: 判断文件是否为空
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    # TODO 8: 把文件写入 saved_path
    # 提示：saved_path.write_bytes(content)
    saved_path.write_bytes(content)
    # TODO 9: 调用 load_pdf_pages(saved_path)转换成字符串路径
    pages = load_pdf_pages(str(saved_path))  
    # TODO 10: 初始化一个空列表，用于存储 chunk_items
    chunk_items = []
    for page in pages:
        # TODO 1: 取出当前页文本
        page_text = page["text"]

        # TODO 2: 对当前页文本 split_text，split_text本身是一个函数，用于将文本分割成多个 chunk
        page_chunks = split_text(page_text, chunk_size=1000, overlap=100)

        # TODO 3: 遍历 page_chunks
        for chunk in page_chunks:
            # TODO 4: append 一个 dict 到 chunk_items
            # dict 里包含：
            # - page_number
            # - text
            chunk_items.append({
                "page_number": page["page_number"],
                "text": chunk
            })

    # TODO 5: 如果 chunk_items 为空，抛出 HTTPException
    # 说明 PDF 没有可提取文本
    if not chunk_items:
        raise HTTPException(status_code=400, detail="No extractable text found in PDF.")

    # 为当前论文创建独立的 Chroma collection 名
    collection_name = f"paper_{file_id}"

    # 创建 RagEngine，并传入 collection_name
    engine = RagEngine(
        chunks=chunk_items,
        collection_name=collection_name,
    )

    # 保存到内存字典
    PAPER_ENGINES[file_id] = engine
    PAPER_RECORDS[file_id] = {
        "filename": file.filename,
        "pages": pages,
        "chunk_count": len(chunk_items),
    }


    pages_preview = []
    for page in pages[:3]:
        pages_preview.append({
            "page_number": page["page_number"],
            "text": page["text"][:500],
        })

    # TODO 10: 返回 JSON
    # 返回内容建议包含：
    # - file_id
    # - filename
    # - page_count
    # - pages_preview
    return {
        "file_id":file_id,
        "filename":file.filename,
        "page_count":len(pages),
        "pages_preview":pages_preview,
    }

@router.post("/ask")
async def ask_paper(request: AskRequest):
    # TODO 7: 根据 request.file_id 找 engine
    # 如果没有，抛出 HTTPException 404
    if request.file_id not in PAPER_ENGINES:
        raise HTTPException(status_code=404, detail="Paper not found.")
    # 调用 engine.answer(request.question, top_k=request.top_k)
    result = PAPER_ENGINES[request.file_id].answer(request.question, top_k=request.top_k)
    # TODO 9: 返回 answer 和 sources
    return {
        "answer": result.answer,
        "sources": result.sources,
        "status": result.status,
        "confidence": result.confidence,
        "reason": result.reason,
        "request_id": getattr(result, "request_id", None),
        "task_type": getattr(result, "task_type", "paper_qa"),
        "sub_queries": getattr(result, "sub_queries", [request.question]),
        "coverage": getattr(result, "coverage", 1.0),
        "missing_sub_questions": getattr(
            result,
            "missing_sub_questions",
            [],
        ),
        "selected_tool": getattr(result, "selected_tool", None),
        "tool_calls": getattr(result, "tool_calls", []),
        "tool_results": getattr(result, "tool_results", []),
        "report_path": getattr(result, "report_path", None),
        "agent_status": getattr(result, "agent_status", None),
        "agent_round": getattr(result, "agent_round", 0),
        "agent_tool_call_count": getattr(result, "agent_tool_call_count", 0),
        "agent_observations": getattr(result, "agent_observations", []),
        "agent_steps": getattr(result, "agent_steps", []),
        "trace": getattr(result, "trace", []),
    }


@router.post("/analyze")
async def analyze_uploaded_paper(request: AnalyzeRequest):
    if request.file_id not in PAPER_RECORDS:
        raise HTTPException(status_code=404, detail="Paper not found.")

    record = PAPER_RECORDS[request.file_id]
    full_text = "\n".join(page["text"] for page in record["pages"])
    analysis = analyze_paper(full_text)

    return {
        "file_id": request.file_id,
        "filename": record["filename"],
        "page_count": len(record["pages"]),
        "chunk_count": record["chunk_count"],
        "analysis": analysis,
    }
