"""Conservative local token estimates; keep current evidence intact."""
import os


class ContextBudgetError(ValueError):
    pass


def evidence_excerpt(text):
    """Use the identical token-bounded excerpt for generation and both judges."""
    from structured_ingestion import encoding as get_encoding
    encoding = get_encoding('cl100k_base')
    limit = max(256, min(2048, int(os.getenv('RAG_EVIDENCE_TOKENS', '768'))))
    tokens = encoding.encode(text)
    if len(tokens) <= limit:
        return text
    # Drop partial UTF-8 bytes instead of introducing replacement characters.
    return encoding.decode_bytes(tokens[:limit]).decode('utf-8', errors='ignore')


def bounded_messages(messages):
    from langchain_core.messages import convert_to_messages
    from langchain_core.messages.utils import count_tokens_approximately
    budget = max(1024, min(64000, int(os.getenv('LLM_INPUT_TOKEN_BUDGET', '16000'))))
    result = list(messages)
    while count_tokens_approximately(convert_to_messages(result), chars_per_token=1.) > budget and len(result) > 2:
        # Standard RAG history is alternating user/assistant, between system and current evidence.
        del result[1:min(3, len(result) - 1)]
    if count_tokens_approximately(convert_to_messages(result), chars_per_token=1.) > budget:
        raise ContextBudgetError('本轮材料超过上下文预算，请减少参考片段或缩小问题范围')
    return result
