from pathlib import Path

import fitz


def load_pdf_pages(file_path: str):
    """
    读取 PDF，并按页返回文本。

    输入：
        file_path: PDF 文件路径

    输出：
        pages: 一个列表，每个元素包含 page_number 和 text
    """

    # TODO 1: 把 file_path 转成 Path 对象
    pdf_path = Path(file_path)

    # TODO 2: 判断文件是否存在，如果不存在就抛出 FileNotFoundError
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

    # TODO 3: 用 fitz.open 打开 PDF
    document = fitz.open(pdf_path)

    pages = []

    # TODO 4: 遍历 PDF 的每一页
    # 提示：可以用 enumerate(document)
    for page_index,page in enumerate(document):
          # TODO 5: 提取当前页文本
        text=page.get_text("text").strip()
        # TODO 6: 把页码和文本放入 pages 列表
        # 提示：pages.append({"page_number": ..., "text": ...})
        pages.append({"page_number":page_index+1,"text":text})

    # TODO 7: 关闭 PDF
    # 提示：document.close()
    document.close()

    # TODO 8: 返回 pages
    return pages
