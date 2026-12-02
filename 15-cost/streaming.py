"""Stream the answer and measure the time to the first token.  Run: python3 streaming.py"""
import time

from common import MODEL_ID
from reliability import make_client


# region stream
def stream_reply(client, question, on_text=lambda piece: None, model_id=MODEL_ID):
    """Users feel the wait until the first word. Returns the text, the time to first token and the total time."""
    started, first, pieces = time.perf_counter(), None, []
    response = client.converse_stream(modelId=model_id, messages=[{"role": "user", "content": [{"text": question}]}],
                                      inferenceConfig={"maxTokens": 300})
    for event in response["stream"]:
        piece = event.get("contentBlockDelta", {}).get("delta", {}).get("text")
        if piece:
            if first is None:
                first = time.perf_counter() - started
            pieces.append(piece)
            on_text(piece)
    return "".join(pieces), first, time.perf_counter() - started
# endregion stream


if __name__ == "__main__":
    client = make_client()
    for label in ("first call", "second call"):
        print(f"--- {label} ---")
        text, first, total = stream_reply(client, "Explain prompt caching in three short sentences.",
                                          on_text=lambda piece: print(piece, end="", flush=True))
        print(f"\ntime to first token: {first:.2f}s | total: {total:.2f}s\n")
