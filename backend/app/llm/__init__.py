"""外部大模型（DeepSeek，OpenAI 兼容协议）调用：客户端、错误映射与重试策略。"""

from app.llm.client import (
    CHUNK_TIMEOUT,
    FIRST_CHUNK_TIMEOUT,
    TEST_CONNECTION_TIMEOUT,
    ConnectionTestResult,
    LLMClient,
    LLMConfig,
)
from app.llm.errors import (
    CONNECTION_TEST_LABELS,
    DISPLAY_LABELS,
    ConnectionTestCategory,
    LLMError,
    LLMErrorKind,
    classify_connection_failure,
    kind_from_status,
    to_llm_error,
)
from app.llm.retry import MAX_RETRIES, RETRY_DELAYS, call_with_retry, retry_delay

__all__ = [
    "CHUNK_TIMEOUT",
    "CONNECTION_TEST_LABELS",
    "DISPLAY_LABELS",
    "FIRST_CHUNK_TIMEOUT",
    "MAX_RETRIES",
    "RETRY_DELAYS",
    "TEST_CONNECTION_TIMEOUT",
    "ConnectionTestCategory",
    "ConnectionTestResult",
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "LLMErrorKind",
    "call_with_retry",
    "classify_connection_failure",
    "kind_from_status",
    "retry_delay",
    "to_llm_error",
]
