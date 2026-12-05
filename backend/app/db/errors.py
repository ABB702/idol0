"""知识库仓储的异常类型（需求 5.4、5.7、5.8）。

异常消息只包含来源 URL / 文档标识与失败原因，不含 DSN 或密码。
"""
from __future__ import annotations

__all__ = ["KbRepoError", "DuplicateSourceUrl", "IngestError", "DeleteError"]


class KbRepoError(RuntimeError):
    """知识库仓储异常基类。"""


class DuplicateSourceUrl(KbRepoError):
    """待入库 Document 的来源 URL 已存在（需求 5.8）；已有 Document 保持不变。"""

    def __init__(self, source_url: str) -> None:
        super().__init__(f"来源 URL 重复：{source_url}")
        self.source_url = source_url


class IngestError(KbRepoError):
    """入库任一步骤失败（需求 5.7）；该 Document 的全部写入已回滚。"""

    def __init__(self, source_url: str, reason: str) -> None:
        super().__init__(f"入库失败（{source_url}）：{reason}")
        self.source_url = source_url
        self.reason = reason


class DeleteError(KbRepoError):
    """删除 Document 失败（需求 5.4）；删除已回滚，Document 及其全部 Chunk 保持原状。"""

    def __init__(self, document_id: object, reason: str) -> None:
        super().__init__(f"删除文档失败（{document_id}）：{reason}")
        self.document_id = document_id
        self.reason = reason
