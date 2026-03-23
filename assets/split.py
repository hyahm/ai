

def split_text(raw_text: str, chunk_size=500, chunk_overlap=50) -> list[str]:
    """
    纯Python实现文本分块，避免langchain依赖
    :param raw_text: 原始文本
    :param chunk_size: 每个块的字符数
    :param chunk_overlap: 块之间的重叠字符数
    :return: 分块后的文本列表
    """
    if not raw_text:
        return []
    
    chunks = []
    start = 0
    text_length = len(raw_text)
    
    # 分隔符优先级（优先按段落/句子分割）
    separators = ["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""]
    
    while start < text_length:
        # 计算当前块的结束位置
        end = min(start + chunk_size, text_length)
        chunk = raw_text[start:end]
        
        # 优先按分隔符分割，避免切断完整句子
        for sep in separators:
            if sep in chunk and end < text_length:
                # 找到最后一个分隔符的位置
                sep_pos = chunk.rfind(sep)
                if sep_pos != -1:
                    end = start + sep_pos + len(sep)
                    chunk = raw_text[start:end]
                    break
        
        chunks.append(chunk.strip())
        
        # 计算下一个块的起始位置（重叠）
        start = end - chunk_overlap
        # 避免死循环（重叠后位置不变）
        if start >= end:
            start = end
    
    return chunks