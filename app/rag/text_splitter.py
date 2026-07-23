from typing import List


def split_text(text: str, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    """
    把长文本切成多个 chunk。

    输入：
        text: 原始长文本
        chunk_size: 每个 chunk 最大字符数
        overlap: 相邻 chunk 重叠字符数

    输出：
        chunks: 文本块列表
    """

    # TODO 1: 如果 text 是空字符串，直接返回空列表
    if not text:
        return []

    # TODO 2: 如果 overlap 大于等于 chunk_size，要抛出 ValueError
    # 因为这样会导致死循环
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    chunks = []

    start = 0
    text_length = len(text)
    step = chunk_size - overlap  # 每次实际前进的距离

    # TODO 3: 用 while 循环，只要 start 还没超过文本长度，就继续切
    while start < text_length:
        # TODO 4: 计算 end 是 start 加上 chunk_size，但是不能超过文本长度
        # 提示：end = start + chunk_size
        end = min(start + chunk_size, text_length)

        # TODO 5: 从 text 中切出当前 chunk
        # start:end是chunk的索引范围，不包含end索引，是start到end-1
        chunk = text[start:end]
        # TODO 6: 去掉 chunk 两边空白
        chunk = chunk.strip()
        # TODO 7: 如果 chunk 不为空，就 append 到 chunks
        if chunk:
            chunks.append(chunk)
        if end == text_length:
            break
        # TODO 8: 更新 start
        # 直接按 step 前进，简单直接，不会死循环
        start += step
            
    # TODO 9: 返回 chunks
    return chunks