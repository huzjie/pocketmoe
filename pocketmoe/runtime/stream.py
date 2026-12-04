"""SSE framing for the streaming API."""
import json


def sse(event, data):
    return "event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))


def chat_chunk(model, delta, finish_reason=None, index=0):
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": index, "delta": delta, "finish_reason": finish_reason}],
    }
    return sse("message", payload)


def chat_final(model, text, usage=None, index=0):
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": index, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": usage or {},
    }
    return payload


def done():
    return "data: [DONE]\n\n"
