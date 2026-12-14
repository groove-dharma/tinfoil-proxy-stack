import os
import json
import time
import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response, File, Form, UploadFile
from fastapi.responses import StreamingResponse
from tinfoil import create_async_client

TINFOIL_API_KEY = os.environ.get("TINFOIL_API_KEY", "")
client = None


@asynccontextmanager
async def lifespan(app):
    """Create and verify the attested async OpenAI client before serving."""
    global client
    client = await create_async_client(
        api_key=TINFOIL_API_KEY,
        timeout=int(os.environ.get("REQUEST_TIMEOUT", "300")))
    try:
        yield
    finally:
        await client.close()


app = FastAPI(title="Tinfoil Attestation Proxy", lifespan=lifespan)
logger = logging.getLogger("tinfoil-proxy")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s [%(levelname)s] %(message)s")

KNOWN_CHAT = {"model", "messages", "temperature", "max_tokens", "top_p",
              "frequency_penalty", "presence_penalty", "stop", "stream",
              "response_format", "seed", "n", "logprobs", "top_logprobs",
              "user", "tools", "tool_choice", "logit_bias",
              "reasoning_effort"}
KNOWN_EMBED = {"model", "input", "encoding_format", "dimensions", "user"}

# Fallback catalog: served if live discovery fails. Keep it current against
# https://tinfoil.sh/models. TINFOIL_MODELS overrides both this catalog and
# live discovery.
STATIC_MODELS = {
    "object": "list",
    "data": [
        {"id": "gpt-oss-120b", "object": "model", "owned_by": "tinfoil"},
        {"id": "gpt-oss-safeguard-120b", "object": "model", "owned_by": "tinfoil"},
        {"id": "gemma4-31b", "object": "model", "owned_by": "tinfoil"},
        {"id": "glm-5-3", "object": "model", "owned_by": "tinfoil"},
        {"id": "deepseek-v4-1-flash", "object": "model", "owned_by": "tinfoil"},
        {"id": "kimi-k3-1-pro", "object": "model", "owned_by": "tinfoil"},
        {"id": "inkling-2-small", "object": "model", "owned_by": "tinfoil"},
        {"id": "llama3-3-70b", "object": "model", "owned_by": "tinfoil"},
        {"id": "nomic-embed-text", "object": "model", "owned_by": "tinfoil"},
        {"id": "qwen-embed-text", "object": "model", "owned_by": "tinfoil"},
        {"id": "whisper-large-v3-turbo", "object": "model", "owned_by": "tinfoil"},
        {"id": "voxtral-small-24b", "object": "model", "owned_by": "tinfoil"},
        {"id": "voxtral-mini-4b-realtime", "object": "model", "owned_by": "tinfoil"},
        {"id": "voxtral-tts", "object": "model", "owned_by": "tinfoil"},
        {"id": "qwen3-tts", "object": "model", "owned_by": "tinfoil"},
    ],
}

TINFOIL_MODELS = os.environ.get("TINFOIL_MODELS", "").strip()
if TINFOIL_MODELS:
    STATIC_MODELS = {
        "object": "list",
        "data": [
            {"id": model_id.strip(), "object": "model", "owned_by": "tinfoil"}
            for model_id in TINFOIL_MODELS.split(",")
            if model_id.strip()
        ],
    }

# /v1/models tries live discovery through the attested SDK, falls back to
# the static catalog, and caches whichever it served for MODELS_CACHE_TTL
# seconds (the fallback too, so a broken discovery is not retried on every
# call). Catalog changes surface without a restart.
MODELS_CACHE_TTL = int(os.environ.get("MODELS_CACHE_TTL", "300"))
_models_cache = {"payload": None, "fetched_at": 0.0}
_models_lock = asyncio.Lock()

async def _discover_models():
    """List available models through the verified async OpenAI client."""
    resp = await client.models.list()
    data = getattr(resp, "data", None) or []
    out = [{"id": mid, "object": "model", "owned_by": "tinfoil"}
           for mid in (getattr(m, "id", None) for m in data) if mid]
    return {"object": "list", "data": out} if out else None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def root():
    return {"service": "tinfoil-attestation-proxy", "attestation": True}


@app.get("/v1/models")
async def list_models():
    if TINFOIL_MODELS:
        # Manual override: frozen catalog by design, no discovery.
        return Response(content=json.dumps(STATIC_MODELS), media_type="application/json")
    async with _models_lock:
        fresh = (_models_cache["payload"] is not None
                 and time.monotonic() - _models_cache["fetched_at"] < MODELS_CACHE_TTL)
        if not fresh:
            try:
                payload = await _discover_models()
            except Exception as e:
                logger.warning(f"model discovery failed ({e}); serving static catalog")
                payload = None
            if payload is None:
                payload = STATIC_MODELS
            _models_cache["payload"] = payload
            _models_cache["fetched_at"] = time.monotonic()
    return Response(content=json.dumps(_models_cache["payload"]), media_type="application/json")


# Audio transcription passthrough. The form signature is the whitelist:
# only the file and the model are accepted. Nothing richer is forwarded
# (response_format included: the upstream endpoint rejects it).
@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(file: UploadFile = File(...), model: str = Form(...)):
    try:
        resp = await client.audio.transcriptions.create(
            file=(file.filename or "audio", file.file,
                  file.content_type or "application/octet-stream"),
            model=model)
        data = resp.model_dump() if hasattr(resp, "model_dump") else {"text": getattr(resp, "text", "")}
        return Response(content=json.dumps(data), media_type="application/json")
    except Exception as e:
        logger.error(f"Audio error: {e}")
        status_code = getattr(e, 'status_code', None) or 502
        return Response(content=json.dumps({"error": {"message": str(e), "type": "proxy_error"}}),
                        status_code=status_code, media_type="application/json")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    kwargs = {k: v for k, v in body.items() if k in KNOWN_CHAT}
    try:
        if kwargs.get("stream"):
            stream = await client.chat.completions.create(**kwargs)

            async def generate():
                async for chunk in stream:
                    yield f"data: {chunk.model_dump_json()}\n\n"
            yield_done = "data: [DONE]\n\n"

            async def gen():
                async for chunk in generate():
                    yield chunk
                yield yield_done
            return StreamingResponse(gen(), media_type="text/event-stream")

        response = await client.chat.completions.create(**kwargs)
        return Response(content=response.model_dump_json(), media_type="application/json")
    except Exception as e:
        logger.error(f"Chat error: {e}")
        status_code = getattr(e, 'status_code', None) or 502
        return Response(content=json.dumps({"error": {"message": str(e), "type": "proxy_error"}}),
                        status_code=status_code, media_type="application/json")


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    kwargs = {k: v for k, v in body.items() if k in KNOWN_EMBED}

    input_data = kwargs.get("input")

    if not isinstance(input_data, (str, list)):
        return Response(
            content=json.dumps({"error": {"message": "'input' must be a string or a list of strings", "type": "invalid_request_error"}}),
            status_code=400,
            media_type="application/json",
        )

    BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "32"))

    if isinstance(input_data, str) or (isinstance(input_data, list) and len(input_data) <= BATCH_SIZE):
        try:
            response = await client.embeddings.create(**kwargs)
            return Response(content=response.model_dump_json(), media_type="application/json")
        except Exception as e:
            logger.error(f"Embeddings error: {e}")
            status_code = getattr(e, 'status_code', None) or 502
            return Response(content=json.dumps({"error": {"message": str(e), "type": "proxy_error"}}),
                            status_code=status_code, media_type="application/json")

    batches = [input_data[i:i + BATCH_SIZE] for i in range(0, len(input_data), BATCH_SIZE)]
    all_data = []
    total_prompt_tokens = 0
    total_total_tokens = 0
    model = kwargs.get("model", "")

    for batch_idx, batch in enumerate(batches):
        batch_kwargs = {**kwargs, "input": batch}
        try:
            response = await client.embeddings.create(**batch_kwargs)
            resp_json = response.model_dump()
            for item in resp_json["data"]:
                item["index"] = batch_idx * BATCH_SIZE + item["index"]
            all_data.extend(resp_json["data"])
            total_prompt_tokens += resp_json.get("usage", {}).get("prompt_tokens", 0)
            total_total_tokens += resp_json.get("usage", {}).get("total_tokens", 0)
        except Exception as e:
            logger.error(f"Embeddings batch {batch_idx} error: {e}")
            return Response(content=json.dumps({"error": {"message": str(e), "type": "proxy_error"}}),
                            status_code=getattr(e, 'status_code', None) or 502,
                            media_type="application/json")

    merged = {
        "object": "list",
        "data": all_data,
        "model": model,
        "usage": {"prompt_tokens": total_prompt_tokens, "total_tokens": total_total_tokens},
    }

    return Response(content=json.dumps(merged), media_type="application/json")