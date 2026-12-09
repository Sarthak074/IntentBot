"""FastAPI application and Azure OpenAI chat endpoint."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from openai import AsyncAzureOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.prompts import SYSTEM_PROMPT
from app.speech import (
    initialize_tts,
    shutdown_tts,
    StreamingAzureTTS,
    synthesize_azure_speech,
    transcribe_azure_speech,
    PipecatVADSession,
)
from rag.chain import answer_question, classify_customer_message

MAX_AUDIO_BYTES = 1_000_000
# counter = 0


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(max_length=24)


class ChatResponse(BaseModel):
    reply: str


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)


class TranscriptionResponse(BaseModel):
    text: str


def create_app(settings: Settings = None) -> FastAPI:
    """Create the API app; settings can be injected for tests/deployments."""
    active_settings = settings or get_settings()
    azure_client: Optional[AsyncAzureOpenAI] = None
    if active_settings.azure_openai_endpoint and active_settings.azure_openai_api_key:
        azure_client = AsyncAzureOpenAI(
            api_key=active_settings.azure_openai_api_key,
            azure_endpoint=active_settings.azure_openai_endpoint,
            api_version=active_settings.azure_openai_api_version,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        global tts_manager

        active_settings.validate()
        logger.info("Azure OpenAI voice assistant API starting")
        try:
            if not active_settings.azure_speech_endpoint:
                await initialize_tts(active_settings)
            yield
        finally:
            await shutdown_tts()
            if azure_client:
                await azure_client.close()
            logger.info("Azure OpenAI voice assistant API stopped")

    app = FastAPI(
        title="Bajaj Markets Voice Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.websocket("/ws/tts")
    async def tts_websocket(websocket: WebSocket):
        await websocket.accept()
        tts_session: StreamingAzureTTS | None = None
        speak_task: asyncio.Task | None = None
        active_response_id: int | None = None
        next_response_id = 0

        async def speak_safely(text: str, response_id: int) -> None:
            assert tts_session is not None
            try:
                await tts_session.speak(text, websocket, response_id)
            except asyncio.CancelledError:
                return
            except WebSocketDisconnect:
                return
            except Exception as error:
                logger.error("TTS WebSocket synthesis failed: {}", type(error).__name__)
                try:
                    await websocket.send_json({
                        "type": "error",
                        "generation": response_id,
                        "message": "Assistant speech could not be generated. Please try again.",
                    })
                except Exception:
                    return

        async def stop_speech(
            requested_response_id: int | None = None,
            vad_detected_at: float | None = None,
            *,
            notify_client: bool = True,
        ) -> int:
            nonlocal speak_task, active_response_id
            response_id = active_response_id
            if (speak_task is None or speak_task.done()) and response_id is None:
                return 0
            if (
                requested_response_id is not None
                and response_id is not None
                and requested_response_id != response_id
            ):
                return 0

            interrupt_started = time.monotonic()
            discarded_chunks = 0
            try:
                if tts_session:
                    result = await asyncio.wait_for(
                        tts_session.interrupt(),
                        timeout=4,
                    )
                    if isinstance(result, int) and not isinstance(result, bool):
                        discarded_chunks = result
            except asyncio.TimeoutError:
                logger.warning("TTS interruption exceeded the 4 second WebSocket limit")
            except Exception as error:
                logger.warning("TTS interruption failed: {}", type(error).__name__)
            finally:
                if speak_task and not speak_task.done():
                    speak_task.cancel()
                    await asyncio.gather(speak_task, return_exceptions=True)
                speak_task = None
                active_response_id = None

            cancellation_ms = (time.monotonic() - interrupt_started) * 1000
            logger.info(
                "TTS stopped; response_id={} cancellation_ms={:.1f} discarded_chunks={}",
                response_id,
                cancellation_ms,
                discarded_chunks,
            )
            if vad_detected_at is not None and isinstance(vad_detected_at, (int, float)):
                logger.info(
                    "Interruption detected-to-TTS-stop latency_ms={:.1f}",
                    max(0.0, (time.monotonic() - vad_detected_at) * 1000),
                )
            if notify_client and response_id is not None:
                try:
                    await websocket.send_json({
                        "type": "stop",
                        "generation": response_id,
                        "discarded_chunks": discarded_chunks,
                    })
                except WebSocketDisconnect:
                    pass
            return discarded_chunks

        try:
            tts_session = StreamingAzureTTS(active_settings)
            await tts_session.start()

            await websocket.send_json({"type": "ready"})
            while True:
                data = await websocket.receive_json()
                command = data.get("type")
                if command in ("cancel", "stop"):
                    requested_response_id = data.get("generation")
                    if requested_response_id is not None and (
                        isinstance(requested_response_id, bool)
                        or not isinstance(requested_response_id, int)
                        or not 0 <= requested_response_id <= 0xFFFFFFFF
                    ):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Invalid TTS response generation.",
                        })
                        continue
                    detected_at = data.get("vad_detected_at")
                    await stop_speech(requested_response_id, detected_at)
                    continue

                if command == "speak":
                    if speak_task and not speak_task.done():
                        await stop_speech()
                    response_id = data.get("generation")
                    if response_id is None:
                        next_response_id += 1
                        response_id = next_response_id
                    elif (
                        isinstance(response_id, bool)
                        or not isinstance(response_id, int)
                        or not 0 <= response_id <= 0xFFFFFFFF
                    ):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Invalid TTS response generation.",
                        })
                        continue
                    active_response_id = response_id
                    speak_task = asyncio.create_task(
                        speak_safely(str(data.get("text", "")), response_id)
                    )

        except WebSocketDisconnect:
            logger.debug("TTS WebSocket client disconnected")
            await stop_speech(notify_client=False)

        except Exception as exc:
            logger.exception("TTS WebSocket error: {}", exc)
            try:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": (
                            "Azure Speech could not initialize TTS. Check the "
                            "Speech region and credentials."
                        ),
                    }
                )
            except Exception:
                logger.debug("Could not send TTS error to disconnected client")

        finally:
            async def cleanup_tts_session() -> None:
                await stop_speech(notify_client=False)
                if tts_session:
                    await tts_session.close()

            cleanup_task = asyncio.create_task(cleanup_tts_session())
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        continue
                raise

    @app.get("/healthz", tags=["operations"])
    async def liveness() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["operations"])
    async def readiness() -> dict:
        try:
            active_settings.validate()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail="Required services are not configured") from error
        return {"status": "ready"}

    @app.post("/api/chat", response_model=ChatResponse, tags=["voice"])
    async def chat(request: ChatRequest) -> ChatResponse:
        if azure_client is None:
            raise HTTPException(status_code=503, detail="Azure OpenAI is not configured")
        if request.messages and request.messages[-1].role != "user":
            raise HTTPException(status_code=400, detail="The last conversation message must be from the user")
        try:
        #Below is RAG 
            if request.messages:
                question = request.messages[-1].content
                category, search_query = await classify_customer_message(
                    azure_client,
                    active_settings.azure_openai_deployment,
                    question,
                )
                if category=="PERSONAL_LOAN_QUERY":
                    answer = await answer_question(
                        azure_client,
                        active_settings.azure_openai_deployment,
                        question,
                        search_query,
                    )
                    if answer is None:
                        return ChatResponse(
                                reply=(
                                    "Mujhe maaf kijiye, mujhe is sawaal ka turant jawab nahi pata. Kya aap chahenge ki main team se aapki eligibility aur available options ke baare mein jaankari dilwa doon?"
                                ),
                            
                                end_call=False,
                            )
    
                    return ChatResponse(
                        reply=answer,
                        end_call=False,
                    )

            

            result = await azure_client.chat.completions.create(
                model=active_settings.azure_openai_deployment,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *[message.model_dump() for message in request.messages],
                ],
                temperature=0.3,
                max_tokens=120,
            )
            reply = result.choices[0].message.content
            if not reply:
                raise HTTPException(status_code=502, detail="Azure OpenAI returned an empty reply")
            return ChatResponse(
                reply=reply
            )
        except HTTPException:
            raise
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            logger.exception(
                "Azure OpenAI chat request failed ({}; HTTP {})",
                type(error).__name__,
                status_code or "unknown",
            )
            if status_code in (401, 403):
                detail = f"Azure OpenAI rejected the credential (HTTP {status_code}); verify the Azure key and resource endpoint."
            elif status_code == 404:
                detail = "Azure OpenAI deployment was not found; check AZURE_OPENAI_DEPLOYMENT."
            else:
                detail = "Azure OpenAI chat request failed; check the backend log for the provider error."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/speech", tags=["voice"])
    async def speech(request: SpeechRequest) -> Response:
        """Synthesize assistant speech through the configured Azure Speech service."""
        try:
            audio = await synthesize_azure_speech(request.text, active_settings)
            media_type = "audio/mpeg" if active_settings.azure_speech_endpoint else "audio/wav"
            return Response(content=audio, media_type=media_type)
        except Exception as error:
            if "401" in str(error) or "403" in str(error):
                logger.error("Azure Speech TTS authentication failed (HTTP 401/403)")
                detail = "Azure Speech rejected the request. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            else:
                logger.error("Azure Speech TTS request failed ({}): {}", type(error).__name__, error)
                detail = "Azure Speech could not generate audio. Check the backend log and verify the speech resource region and voice."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/transcribe", response_model=TranscriptionResponse, tags=["voice"])
    async def transcribe(request: Request) -> TranscriptionResponse:
        """Transcribe mono 16 kHz signed 16-bit PCM through Azure Speech."""
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/octet-stream":
            raise HTTPException(status_code=415, detail="Audio must use application/octet-stream content type")

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_AUDIO_BYTES:
                    raise HTTPException(status_code=413, detail="Audio exceeds the 1 MB limit")
            except ValueError as error:
                raise HTTPException(status_code=400, detail="Invalid Content-Length header") from error

        audio = bytearray()
        async for chunk in request.stream():
            audio.extend(chunk)
            if len(audio) > MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail="Audio exceeds the 1 MB limit")
        if not audio:
            raise HTTPException(status_code=400, detail="Audio body is empty")
        if len(audio) % 2:
            raise HTTPException(status_code=400, detail="Audio must contain complete 16-bit PCM samples")

        try:
            text = await transcribe_azure_speech(bytes(audio), active_settings)
            return TranscriptionResponse(text=text)
        except Exception as error:
            if "401" in str(error) or "403" in str(error):
                logger.error("Azure Speech STT authentication failed (HTTP 401/403)")
                detail = "Azure Speech rejected the request. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            else:
                logger.error("Azure Speech STT request failed ({})", type(error).__name__)
                detail = "Azure Speech could not transcribe audio. Check the backend log and verify the speech resource region."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.websocket("/ws/voice")
    async def voice_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        session: PipecatVADSession | None = None
        event_task: asyncio.Task | None = None
        transcription_tasks: set[asyncio.Task] = set()
        send_lock = asyncio.Lock()

        async def send_event(payload: dict) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def transcribe_utterance(audio: bytes) -> None:
            try:
                text = await transcribe_azure_speech(audio, active_settings)
                if text:
                    await send_event({"type": "transcript", "text": text})
            except WebSocketDisconnect:
                raise
            except Exception as error:
                logger.warning("Pipecat VAD utterance transcription failed: {}", type(error).__name__)
                try:
                    await send_event({"type": "error", "message": "Speech could not be transcribed."})
                except WebSocketDisconnect:
                    return

        async def forward_vad_events() -> None:
            assert session is not None
            while True:
                event = await session.events.get()
                if event["type"] == "utterance":
                    task = asyncio.create_task(transcribe_utterance(event["audio"]))
                    transcription_tasks.add(task)
                    task.add_done_callback(transcription_tasks.discard)
                else:
                    if event["type"] == "speech_started":
                        confirmation_ms = getattr(session, "vad_start_secs", None)
                        if confirmation_ms is not None:
                            logger.info(
                                "[VAD] Speech-start frame emitted; configured_confirmation_ms={:.0f}",
                                confirmation_ms * 1000,
                            )
                    if event["type"] == "interruption":
                        logger.info("[VAD] Customer speech detected during assistant playback")
                    elif event["type"] == "idle":
                        logger.info("[VAD] Customer idle timeout reached")
                    await send_event({
                        key: value
                        for key, value in event.items()
                        if key != "audio"
                    })

        try:
            session = PipecatVADSession()
            await session.start()
            await send_event({"type": "ready", "vad": "pipecat-silero"})
            event_task = asyncio.create_task(forward_vad_events())

            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                if message.get("bytes") is not None:
                    pcm = message["bytes"]
                    logger.debug("[VOICE] Microphone PCM frame received; bytes={}", len(pcm))
                    if len(pcm) > 64_000:
                        await send_event({"type": "error", "message": "Audio frame exceeds the 64 KB limit."})
                        await websocket.close(code=1009)
                        break
                    if len(pcm) % 2:
                        await send_event({"type": "error", "message": "Audio must contain complete 16-bit PCM samples."})
                        await websocket.close(code=1003)
                        break
                    await session.push_audio(pcm)
                elif message.get("text"):
                    try:
                        command = json.loads(message["text"])
                    except json.JSONDecodeError:
                        await send_event({"type": "error", "message": "Invalid voice-session command."})
                        continue

                    if command.get("type") == "assistant_speaking":
                        session.set_assistant_speaking(bool(command.get("speaking")))
                    elif command.get("type") == "end_session":
                        break
        except WebSocketDisconnect:
            logger.debug("Pipecat voice client disconnected")
        except Exception as error:
            logger.exception("Pipecat voice session failed: {}", error)
            try:
                await send_event({"type": "error", "message": "Pipecat voice session failed to start or process audio."})
            except WebSocketDisconnect:
                pass
        finally:
            async def cleanup_voice_session() -> None:
                if event_task:
                    event_task.cancel()
                    await asyncio.gather(event_task, return_exceptions=True)
                for task in tuple(transcription_tasks):
                    task.cancel()
                if transcription_tasks:
                    await asyncio.gather(*transcription_tasks, return_exceptions=True)
                if session:
                    await session.close()

            cleanup_task = asyncio.create_task(cleanup_voice_session())
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        continue
                raise

    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    app.state.settings = active_settings
    return app


app = create_app()