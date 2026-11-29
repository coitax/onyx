"""Voice clients must bound aiohttp's WebSocket receive queue.

aiohttp 3.13.4, pinned in backend/requirements/default.txt, keeps parsing a
socket read after the receive queue is full, does not count empty frames
toward that queue, and decompresses RSV1 frames even when the client never
offered permessage-deflate. These tests open the real voice-provider client
sockets and have the peer deliver one burst. They fail on 3.13.4 and pass on
3.14.4 or newer, which stalls parsing at the queue high-water mark and only
decompresses after the extension is negotiated.

Azure streaming speech does not use an aiohttp WebSocket, so it is not covered.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import zlib
from collections.abc import Awaitable
from collections.abc import Callable

import aiohttp
import pytest

from onyx.voice.providers.elevenlabs import ElevenLabsStreamingSynthesizer
from onyx.voice.providers.elevenlabs import ElevenLabsStreamingTranscriber
from onyx.voice.providers.elevenlabs import ElevenLabsVoiceProvider
from onyx.voice.providers.openai import OpenAIStreamingTranscriber
from onyx.voice.providers.openai import OpenAIVoiceProvider

# Obvious placeholder. The local peer never checks it.
_API_KEY = "placeholder-voice-api-key"
_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# One read on aiohttp 3.13.4 is bounded by read_bufsize (64KiB). 12_000 empty
# frames are 24_000 bytes, so they arrive in that single read. 3.14.4 stalls
# once queued messages, counted with per-message overhead, pass the high-water
# mark (about 4_097). 5_000 stays above that stall point and below the burst.
_EMPTY_FRAME_BURST = 12_000
_MAX_QUEUED_MESSAGES = 5_000

# Eight 200KiB inflated payloads are 1.6MiB. 3.14.4 either rejects RSV1, because
# these clients do not negotiate permessage-deflate, or stops near its queue
# limit (well under 700KiB of payload).
_COMPRESSED_FRAME_COUNT = 8
_COMPRESSED_PAYLOAD_BYTES = 200_000
_MAX_QUEUED_PAYLOAD_BYTES = 700_000

VoiceClient = (
    OpenAIStreamingTranscriber
    | ElevenLabsStreamingTranscriber
    | ElevenLabsStreamingSynthesizer
)
ClientFactory = Callable[[str], Awaitable[VoiceClient]]


def _ws_frame(payload: bytes, *, opcode: int = 0x1, rsv1: bool = False) -> bytes:
    first = 0x80 | opcode | (0x40 if rsv1 else 0)
    length = len(payload)
    if length < 126:
        header = bytes((first, length))
    elif length < 65536:
        header = bytes((first, 126)) + length.to_bytes(2, "big")
    else:
        header = bytes((first, 127)) + length.to_bytes(8, "big")
    return header + payload


def _empty_text_frames(count: int) -> bytes:
    frame = _ws_frame(b"")
    return frame * count


def _compressed_text_frames(count: int, inflated_size: int) -> bytes:
    """permessage-deflate payloads from one context, without a client offer."""
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    inflated = b"A" * inflated_size
    frames: list[bytes] = []
    for _ in range(count):
        chunk = compressor.compress(inflated) + compressor.flush(zlib.Z_SYNC_FLUSH)
        if chunk.endswith(b"\x00\x00\xff\xff"):
            chunk = chunk[:-4]
        frames.append(_ws_frame(chunk, rsv1=True))
    return b"".join(frames)


def _queued_entries(ws: aiohttp.ClientWebSocketResponse) -> list[object]:
    reader = getattr(ws, "_reader")
    return list(getattr(reader, "_buffer"))


def _payload_bytes(entries: list[object]) -> int:
    total = 0
    for entry in entries:
        message = entry[0] if isinstance(entry, tuple) else entry
        data = getattr(message, "data", b"")
        if isinstance(data, str):
            total += len(data.encode())
        elif isinstance(data, (bytes, bytearray)):
            total += len(data)
    return total


class _Peer:
    def __init__(self, frames: bytes) -> None:
        self._frames = frames
        self.request = b""
        self._server: asyncio.Server | None = None

    async def __aenter__(self) -> _Peer:
        peer = self

        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            request = b""
            while b"\r\n\r\n" not in request:
                chunk = await reader.read(65536)
                if not chunk:
                    writer.close()
                    return
                request += chunk
            peer.request = request
            key = ""
            for line in request.decode("latin1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(
                hashlib.sha1(key.encode() + _WS_GUID).digest()
            ).decode()
            response = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n"
                "\r\n"
            ).encode()
            writer.write(response + peer._frames)
            await writer.drain()
            try:
                while await reader.read(65536):
                    pass
            finally:
                writer.close()

        self._server = await asyncio.start_server(handler, "127.0.0.1", 0)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    @property
    def api_base(self) -> str:
        assert self._server is not None
        sockets = self._server.sockets
        assert sockets
        port = sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"


async def _openai_transcriber(api_base: str) -> OpenAIStreamingTranscriber:
    provider = OpenAIVoiceProvider(api_key=_API_KEY, api_base=api_base)
    return await provider.create_streaming_transcriber()


async def _elevenlabs_transcriber(api_base: str) -> ElevenLabsStreamingTranscriber:
    provider = ElevenLabsVoiceProvider(api_key=_API_KEY, api_base=api_base)
    return await provider.create_streaming_transcriber()


async def _elevenlabs_synthesizer(api_base: str) -> ElevenLabsStreamingSynthesizer:
    provider = ElevenLabsVoiceProvider(api_key=_API_KEY, api_base=api_base)
    return await provider.create_streaming_synthesizer(voice="voice")


async def _release(client: VoiceClient) -> None:
    task = client._receive_task
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    ws = client._ws
    session = client._session
    if ws is not None and not ws.closed:
        try:
            await asyncio.wait_for(ws.close(), timeout=1)
        except Exception:
            pass
    if session is not None and not session.closed:
        await session.close()


async def _connect(factory: ClientFactory, frames: bytes) -> tuple[VoiceClient, _Peer]:
    peer = _Peer(frames)
    await peer.__aenter__()
    try:
        client = await factory(peer.api_base)
    except Exception:
        await peer.__aexit__(None, None, None)
        raise
    task = client._receive_task
    # Counting must happen before this task drains the queue.
    if task is not None and not task.done():
        task.cancel()
    return client, peer


def _assert_handshake_did_not_offer_deflate(peer: _Peer) -> None:
    assert b"permessage-deflate" not in peer.request.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory",
    [
        _openai_transcriber,
        _elevenlabs_transcriber,
        _elevenlabs_synthesizer,
    ],
    ids=["openai-stt", "elevenlabs-stt", "elevenlabs-tts"],
)
async def test_empty_frames_cannot_grow_the_receive_queue_without_bound(
    factory: ClientFactory,
) -> None:
    client, peer = await _connect(factory, _empty_text_frames(_EMPTY_FRAME_BURST))
    try:
        _assert_handshake_did_not_offer_deflate(peer)
        ws = client._ws
        assert ws is not None
        assert len(_queued_entries(ws)) <= _MAX_QUEUED_MESSAGES
    finally:
        await _release(client)
        await peer.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory",
    [
        _openai_transcriber,
        _elevenlabs_transcriber,
        _elevenlabs_synthesizer,
    ],
    ids=["openai-stt", "elevenlabs-stt", "elevenlabs-tts"],
)
async def test_unnegotiated_compressed_frames_cannot_expand_the_receive_queue(
    factory: ClientFactory,
) -> None:
    frames = _compressed_text_frames(
        _COMPRESSED_FRAME_COUNT, _COMPRESSED_PAYLOAD_BYTES
    )
    client, peer = await _connect(factory, frames)
    try:
        _assert_handshake_did_not_offer_deflate(peer)
        ws = client._ws
        assert ws is not None
        assert _payload_bytes(_queued_entries(ws)) <= _MAX_QUEUED_PAYLOAD_BYTES
    finally:
        await _release(client)
        await peer.__aexit__(None, None, None)
