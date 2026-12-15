"""框架互操作层：延迟导入第三方库，核心运行时不新增依赖。"""
from .llama_index_retriever import to_llama_index_retriever

__all__ = ["to_llama_index_retriever"]
