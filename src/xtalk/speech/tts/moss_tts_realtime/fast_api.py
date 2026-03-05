import argparse
import asyncio
import functools
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncGenerator, Callable, Iterator, Optional, Sequence

import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import torch
import torchaudio
from transformers import AutoModel, AutoTokenizer

from mossttsrealtime import MossTTSRealtime, MossTTSRealtimeProcessor
from mossttsrealtime.streaming_mossttsrealtime import (
    AudioStreamDecoder,
    MossTTSRealtimeInference,
    MossTTSRealtimeStreamingSession,
)

try:
    import soxr  # type: ignore
except Exception:
    soxr = None

SAMPLE_RATE = 24000
DEFAULT_PROMPT_WAV = "./audio/prompt_audio1.mp3"
DEFAULT_USER_WAV = ""


@dataclass(frozen=True)
class BackendPaths:
    model_path: str
    tokenizer_path: str
    codec_model_path: str
    device_str: str
    attn_impl: str


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    repetition_window: int
    do_sample: bool
    max_length: int
    seed: Optional[int]


@dataclass(frozen=True)
class StreamingConfig:
    text_chunk_tokens: int
    input_delay: float
    decode_chunk_frames: int
    decode_overlap_frames: int
    chunk_duration: float
    prebuffer_seconds: float
    buffer_threshold_seconds: float = 0.0


@dataclass(frozen=True)
class StreamingCallbacks:
    on_text_stream_start: Optional[Callable[[], None]] = None
    on_text_stream_stop: Optional[Callable[[], None]] = None
    on_audio_stream_start: Optional[Callable[[], None]] = None
    on_audio_stream_stop: Optional[Callable[[], None]] = None


@dataclass(frozen=True)
class StreamingRequest:
    user_text: str
    assistant_text: str
    prompt_audio: Optional[str]
    user_audio: Optional[str]
    use_default_prompt: bool
    use_default_user: bool
    generation: GenerationConfig
    streaming: StreamingConfig
    backend: BackendPaths


@dataclass(frozen=True)
class StreamEvent:
    message: str
    audio: Optional[tuple[int, np.ndarray]] = None


class TokenChunkStream:
    def __init__(
        self,
        tokens: Sequence[int],
        chunk_size: int,
        callbacks: Optional[StreamingCallbacks] = None,
    ):
        self._tokens = list(tokens)
        self._chunk_size = int(chunk_size)
        self._callbacks = callbacks

    def __iter__(self) -> Iterator[list[int]]:
        if not self._tokens:
            return
        started = False
        try:
            step = len(self._tokens) if self._chunk_size <= 0 else self._chunk_size
            for idx in range(0, len(self._tokens), step):
                if not started:
                    started = True
                    if self._callbacks and self._callbacks.on_text_stream_start:
                        self._callbacks.on_text_stream_start()
                yield self._tokens[idx : idx + step]
        finally:
            if started and self._callbacks and self._callbacks.on_text_stream_stop:
                self._callbacks.on_text_stream_stop()


class BufferedAudioTracker:
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.start_time: Optional[float] = None
        self.samples_emitted = 0

    def add_chunk(self, chunk: np.ndarray) -> None:
        if chunk.size == 0:
            return
        if self.start_time is None:
            self.start_time = time.monotonic()
        self.samples_emitted += int(chunk.size)

    def buffered_seconds(self) -> float:
        if self.start_time is None:
            return 0.0
        elapsed = time.monotonic() - self.start_time
        buffered = self.samples_emitted / self.sample_rate - elapsed
        return max(0.0, buffered)


class AudioFrameDecoder:
    def __init__(
        self,
        decoder: AudioStreamDecoder,
        codebook_size: int,
        audio_eos_token: int,
        callbacks: Optional[StreamingCallbacks] = None,
    ):
        self.decoder = decoder
        self.codebook_size = codebook_size
        self.audio_eos_token = audio_eos_token
        self.callbacks = callbacks or StreamingCallbacks()
        self._started = False
        self._finished = False

    def _mark_started(self) -> None:
        if self._started:
            return
        self._started = True
        if self.callbacks.on_audio_stream_start:
            self.callbacks.on_audio_stream_start()

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self._started and self.callbacks.on_audio_stream_stop:
            self.callbacks.on_audio_stream_stop()

    def decode_frames(self, audio_frames: list[torch.Tensor]) -> Iterator[np.ndarray]:
        for frame in audio_frames:
            tokens = frame
            if tokens.dim() == 3:
                tokens = tokens[0]
            if tokens.dim() != 2:
                raise ValueError(f"Expected [T, C] audio tokens, got {tuple(tokens.shape)}")
            tokens, _ = _sanitize_tokens(tokens, self.codebook_size, self.audio_eos_token)
            if tokens.numel() == 0:
                continue
            self.decoder.push_tokens(tokens.detach())
            for wav in self.decoder.audio_chunks():
                if wav.numel() == 0:
                    continue
                self._mark_started()
                yield wav.detach().cpu().numpy().reshape(-1)

    def flush(self) -> Iterator[np.ndarray]:
        final_chunk = self.decoder.flush()
        if final_chunk is not None and final_chunk.numel() > 0:
            self._mark_started()
            yield final_chunk.detach().cpu().numpy().reshape(-1)
        self.finish()


def _maybe_wait_for_buffer(buffer_tracker: BufferedAudioTracker, threshold_seconds: float) -> None:
    if threshold_seconds <= 0:
        return
    while buffer_tracker.buffered_seconds() > threshold_seconds:
        time.sleep(0.01)


def _sanitize_tokens(
    tokens: torch.Tensor,
    codebook_size: int,
    audio_eos_token: int,
) -> tuple[torch.Tensor, bool]:
    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
    if tokens.numel() == 0:
        return tokens, False
    eos_rows = (tokens[:, 0] == audio_eos_token).nonzero(as_tuple=False)
    invalid_rows = ((tokens < 0) | (tokens >= codebook_size)).any(dim=1)
    stop_idx = None
    if eos_rows.numel() > 0:
        stop_idx = int(eos_rows[0].item())
    if invalid_rows.any():
        invalid_idx = int(invalid_rows.nonzero(as_tuple=False)[0].item())
        stop_idx = invalid_idx if stop_idx is None else min(stop_idx, invalid_idx)
    if stop_idx is not None:
        tokens = tokens[:stop_idx]
        return tokens, True
    return tokens, False


def _load_audio(path: Path, target_sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if sr != target_sample_rate:
        wav = torchaudio.functional.resample(wav, sr, target_sample_rate)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav


def _load_codec(device: torch.device, codec_model_path: str):
    codec = AutoModel.from_pretrained(codec_model_path, trust_remote_code=True).eval()
    return codec.to(device)


def _extract_codes(encode_result):
    if isinstance(encode_result, dict):
        codes = encode_result["audio_codes"]
    elif isinstance(encode_result, (list, tuple)) and encode_result:
        codes = encode_result[0]
    else:
        codes = encode_result

    if isinstance(codes, np.ndarray):
        codes = torch.from_numpy(codes)

    if isinstance(codes, torch.Tensor) and codes.dim() == 3:
        if codes.shape[1] == 1:
            codes = codes[:, 0, :]
        elif codes.shape[0] == 1:
            codes = codes[0]
        else:
            raise ValueError(f"Unsupported 3D audio code shape: {tuple(codes.shape)}")

    return codes


@functools.lru_cache(maxsize=1)
def _load_backend(
    model_path: str,
    tokenizer_path: str,
    codec_model_path: str,
    device_str: str,
    attn_impl: str,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MossTTSRealtime streaming inference.")

    device = torch.device(device_str)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    processor = MossTTSRealtimeProcessor(tokenizer)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if attn_impl and attn_impl.lower() not in {"none", ""}:
        model = MossTTSRealtime.from_pretrained(
            model_path,
            attn_implementation=attn_impl,
            torch_dtype=dtype,
        ).to(device)
        if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
            model.language_model.config.attn_implementation = "flash_attention_2"
    else:
        model = MossTTSRealtime.from_pretrained(model_path, torch_dtype=dtype).to(device)

    model.eval()
    codec = _load_codec(device, codec_model_path)
    return model, tokenizer, processor, codec, device


def _resolve_audio_path(audio_path: Optional[str], use_default: bool, default_path: str) -> Optional[Path]:
    if audio_path:
        return Path(audio_path).expanduser()
    if use_default and default_path.strip():
        return Path(default_path).expanduser()
    return None


class StreamingTTSDemo:
    def __init__(self, audio_token_cache_size: int = 8):
        self._audio_token_cache_size = max(1, int(audio_token_cache_size))
        self._audio_token_cache: OrderedDict[tuple[str, int, float], np.ndarray] = OrderedDict()

    def get_or_load_backend(self, backend: BackendPaths):
        return _load_backend(
            backend.model_path,
            backend.tokenizer_path,
            backend.codec_model_path,
            backend.device_str,
            backend.attn_impl,
        )

    def _validate_request(self, request: StreamingRequest) -> tuple[Optional[Path], Optional[Path]]:
        if not request.assistant_text.strip():
            raise ValueError("assistant_text is required.")

        prompt_path = _resolve_audio_path(request.prompt_audio, request.use_default_prompt, DEFAULT_PROMPT_WAV)
        user_path = _resolve_audio_path(request.user_audio, request.use_default_user, DEFAULT_USER_WAV)

        if prompt_path is not None and not prompt_path.exists():
            raise FileNotFoundError(f"Prompt wav not found: {prompt_path}")
        if user_path is not None and not user_path.exists():
            raise FileNotFoundError(f"User wav not found: {user_path}")

        return prompt_path, user_path

    def _encode_audio_tokens(self, path: Path, codec, device: torch.device, chunk_duration: float) -> np.ndarray:
        resolved_path = path.expanduser().resolve()
        cache_key = (str(resolved_path), int(resolved_path.stat().st_mtime_ns), float(chunk_duration))
        cached_tokens = self._audio_token_cache.get(cache_key)
        if cached_tokens is not None:
            self._audio_token_cache.move_to_end(cache_key)
            return cached_tokens

        with torch.inference_mode():
            audio_tensor = _load_audio(resolved_path)
            waveform = audio_tensor.to(device)
            if waveform.dim() == 2:
                waveform = waveform.unsqueeze(0)
            encode_result = codec.encode(waveform, chunk_duration=chunk_duration)

        tokens = _extract_codes(encode_result)
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        else:
            tokens = np.asarray(tokens)

        self._audio_token_cache[cache_key] = tokens
        self._audio_token_cache.move_to_end(cache_key)
        while len(self._audio_token_cache) > self._audio_token_cache_size:
            self._audio_token_cache.popitem(last=False)

        return tokens

    @staticmethod
    def _build_text_only_turn_input(
        processor: MossTTSRealtimeProcessor,
        user_text: str,
        prompt_tokens: Optional[np.ndarray],
    ) -> np.ndarray:
        system_prompt = processor.make_ensemble(prompt_tokens)
        user_prompt_text = (
            "<|im_end|>\n<|im_start|>user\n"
            + user_text
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        user_prompt_tokens = processor.tokenizer(user_prompt_text)["input_ids"]
        user_prompt = np.full(
            shape=(len(user_prompt_tokens), processor.channels + 1),
            fill_value=processor.audio_channel_pad,
            dtype=np.int64,
        )
        user_prompt[:, 0] = np.asarray(user_prompt_tokens, dtype=np.int64)
        return np.concatenate([system_prompt, user_prompt], axis=0)

    def run_stream(self, request: StreamingRequest) -> Iterator[StreamEvent]:
        prompt_path, user_path = self._validate_request(request)
        model, tokenizer, processor, codec, device = self.get_or_load_backend(request.backend)

        if request.generation.seed is not None:
            torch.manual_seed(request.generation.seed)
            torch.cuda.manual_seed_all(request.generation.seed)

        prompt_tokens: Optional[np.ndarray] = None
        user_tokens: Optional[np.ndarray] = None
        if prompt_path is not None:
            prompt_tokens = self._encode_audio_tokens(
                prompt_path,
                codec,
                device,
                chunk_duration=request.streaming.chunk_duration,
            )
        if user_path is not None:
            user_tokens = self._encode_audio_tokens(
                user_path,
                codec,
                device,
                chunk_duration=request.streaming.chunk_duration,
            )

        inferencer = MossTTSRealtimeInference(model, tokenizer, max_length=request.generation.max_length)
        inferencer.reset_generation_state(keep_cache=False)
        session = MossTTSRealtimeStreamingSession(
            inferencer,
            processor,
            codec=codec,
            codec_sample_rate=SAMPLE_RATE,
            codec_encode_kwargs={"chunk_duration": request.streaming.chunk_duration},
            prefill_text_len=processor.delay_tokens_len,
            temperature=request.generation.temperature,
            top_p=request.generation.top_p,
            top_k=request.generation.top_k,
            do_sample=request.generation.do_sample,
            repetition_penalty=request.generation.repetition_penalty,
            repetition_window=request.generation.repetition_window,
        )

        if prompt_tokens is not None:
            session.set_voice_prompt_tokens(prompt_tokens)
        else:
            session.clear_voice_prompt()

        if user_tokens is None:
            turn_input_ids = self._build_text_only_turn_input(processor, request.user_text, prompt_tokens)
            session.reset_turn(input_ids=turn_input_ids, include_system_prompt=True, reset_cache=True)
            yield StreamEvent(message="No user audio provided, running text-only turn.")
        else:
            session.reset_turn(
                user_text=request.user_text,
                user_audio_tokens=user_tokens,
                include_system_prompt=True,
                reset_cache=True,
            )

        decoder = AudioStreamDecoder(
            codec,
            chunk_frames=request.streaming.decode_chunk_frames,
            overlap_frames=request.streaming.decode_overlap_frames,
            decode_kwargs={"chunk_duration": -1},
            device=device,
        )

        codebook_size = int(getattr(codec, "codebook_size", 1024))
        audio_eos_token = int(getattr(inferencer, "audio_eos_token", 1026))
        text_tokens = tokenizer.encode(request.assistant_text, add_special_tokens=False)
        if not text_tokens:
            raise RuntimeError("Assistant text tokenization returned no tokens.")

        callbacks = StreamingCallbacks()
        token_stream = TokenChunkStream(text_tokens, request.streaming.text_chunk_tokens, callbacks)
        frame_decoder = AudioFrameDecoder(decoder, codebook_size, audio_eos_token, callbacks)
        buffer_tracker = BufferedAudioTracker(SAMPLE_RATE)

        chunk_index = 0
        has_audio = False
        prebuffer_target = max(0.0, float(request.streaming.prebuffer_seconds))
        prebuffering = prebuffer_target > 0.0
        prebuffer_chunks: list[np.ndarray] = []
        prebuffer_samples = 0

        def _emit_buffered(chunks: list[np.ndarray], prefix: str):
            nonlocal chunk_index, has_audio
            for buffered in chunks:
                chunk_index += 1
                has_audio = True
                buffer_tracker.add_chunk(buffered)
                yield StreamEvent(message=f"{prefix} chunk {chunk_index}", audio=(SAMPLE_RATE, buffered))

        def _emit_chunk(chunk: np.ndarray, prefix: str):
            nonlocal prebuffering, prebuffer_samples, prebuffer_chunks
            if prebuffering:
                prebuffer_chunks.append(chunk)
                prebuffer_samples += int(chunk.size)
                buffered_seconds = prebuffer_samples / SAMPLE_RATE
                if buffered_seconds < prebuffer_target:
                    return
                prebuffering = False
                yield from _emit_buffered(prebuffer_chunks, prefix)
                prebuffer_chunks = []
                prebuffer_samples = 0
                return
            yield from _emit_buffered([chunk], prefix)

        def _flush_prebuffer(prefix: str):
            nonlocal prebuffering, prebuffer_samples, prebuffer_chunks
            if not prebuffering or not prebuffer_chunks:
                prebuffering = False
                return
            prebuffering = False
            yield from _emit_buffered(prebuffer_chunks, prefix)
            prebuffer_chunks = []
            prebuffer_samples = 0

        def _emit_chunks(chunks: Iterator[np.ndarray], prefix: str):
            for chunk in chunks:
                if chunk.size == 0:
                    continue
                yield from _emit_chunk(chunk, prefix)

        with codec.streaming(batch_size=1):
            for token_chunk in token_stream:
                _maybe_wait_for_buffer(buffer_tracker, request.streaming.buffer_threshold_seconds)
                audio_frames = session.push_text_tokens(token_chunk)
                for event in _emit_chunks(frame_decoder.decode_frames(audio_frames), "Streaming"):
                    yield event
                if request.streaming.input_delay > 0:
                    time.sleep(request.streaming.input_delay)

            audio_frames = session.end_text()
            for event in _emit_chunks(frame_decoder.decode_frames(audio_frames), "Finalizing"):
                yield event

            while True:
                audio_frames = session.drain(max_steps=1)
                if not audio_frames:
                    break
                for event in _emit_chunks(frame_decoder.decode_frames(audio_frames), "Finalizing"):
                    yield event
                if session.inferencer.is_finished:
                    break

            for event in _emit_chunks(frame_decoder.flush(), "Final"):
                yield event

            for event in _flush_prebuffer("Final"):
                yield event

        if not has_audio:
            raise RuntimeError("No audio waveform chunks decoded from streaming inference.")

        yield StreamEvent(message="Streaming complete.")


app = FastAPI(title="MOSS TTS HTTP Streaming")
demo = StreamingTTSDemo()

TARGET_SR = int(os.getenv("MOSS_TTS_TARGET_SR", "24000"))
MODEL_PATH = os.getenv(
    "MOSS_TTS_MODEL_PATH",
    "/inspire/hdd/project/embodied-multimodality/public/ywzhao/model/MOSS-TTS-Realtime",
)
TOKENIZER_PATH = os.getenv(
    "MOSS_TTS_TOKENIZER_PATH",
    "/inspire/hdd/project/embodied-multimodality/public/ywzhao/model/MOSS-TTS-Realtime",
)
CODEC_MODEL_PATH = os.getenv(
    "MOSS_TTS_CODEC_MODEL_PATH",
    "/inspire/hdd/project/embodied-multimodality/public/ywzhao/model/MOSS-Audio-Tokenizer",
)
DEVICE = os.getenv("MOSS_TTS_DEVICE", "cuda:0")
ATTN_IMPL = os.getenv("MOSS_TTS_ATTN_IMPL", "sdpa")


class TTSReq(BaseModel):
    text: str
    user_text: str = ""
    prompt_audio: Optional[str] = None
    user_audio: Optional[str] = None


def float32_to_pcm16_bytes(x: np.ndarray) -> bytes:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    i16 = np.clip(x * 32768.0, -32768, 32767).astype(np.int16)
    return i16.tobytes()


def resample_if_needed(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x
    if soxr is None:
        src_idx = np.arange(x.shape[0], dtype=np.float32)
        dst_len = max(1, int(round(x.shape[0] * dst_sr / src_sr)))
        dst_idx = np.linspace(0, max(0, x.shape[0] - 1), dst_len, dtype=np.float32)
        return np.interp(dst_idx, src_idx, x).astype(np.float32)
    return soxr.resample(x, src_sr, dst_sr).astype(np.float32)


def build_request(req: TTSReq) -> StreamingRequest:
    return StreamingRequest(
        user_text=req.user_text,
        assistant_text=req.text,
        prompt_audio=req.prompt_audio,
        user_audio=req.user_audio,
        use_default_prompt=False,
        use_default_user=False,
        generation=GenerationConfig(
            temperature=0.8,
            top_p=0.6,
            top_k=30,
            repetition_penalty=1.1,
            repetition_window=50,
            do_sample=True,
            max_length=10000,
            seed=None,
        ),
        streaming=StreamingConfig(
            text_chunk_tokens=12,
            input_delay=0.0,
            decode_chunk_frames=12,
            decode_overlap_frames=0,
            chunk_duration=0.24,
            prebuffer_seconds=0.0,
            buffer_threshold_seconds=0.0,
        ),
        backend=BackendPaths(
            model_path=MODEL_PATH,
            tokenizer_path=TOKENIZER_PATH,
            codec_model_path=CODEC_MODEL_PATH,
            device_str=DEVICE,
            attn_impl=ATTN_IMPL,
        ),
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "target_sr": TARGET_SR,
        "model_path": MODEL_PATH,
        "tokenizer_path": TOKENIZER_PATH,
        "codec_model_path": CODEC_MODEL_PATH,
        "device": DEVICE,
        "attn_impl": ATTN_IMPL,
    }


@app.post("/tts/stream")
async def tts_stream(req: TTSReq):
    request = build_request(req)

    async def gen() -> AsyncGenerator[bytes, None]:
        loop = asyncio.get_running_loop()
        it = await loop.run_in_executor(None, lambda: iter(demo.run_stream(request)))
        while True:
            event = await loop.run_in_executor(None, lambda: next(it, None))
            if event is None:
                break
            if event.audio is None:
                continue
            sr, chunk = event.audio
            x = np.asarray(chunk, dtype=np.float32).reshape(-1)
            x = resample_if_needed(x, int(sr), TARGET_SR)
            yield float32_to_pcm16_bytes(x)

    return StreamingResponse(
        gen(),
        media_type="application/octet-stream",
        headers={
            "X-Audio-Codec": "pcm_s16le",
            "X-Audio-Sample-Rate": str(TARGET_SR),
            "X-Audio-Channels": "1",
        },
    )


def main() -> None:
    global TARGET_SR, MODEL_PATH, TOKENIZER_PATH, CODEC_MODEL_PATH, DEVICE, ATTN_IMPL

    parser = argparse.ArgumentParser(description="MOSS TTS HTTP streaming server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--target_sr", type=int, default=TARGET_SR)
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--tokenizer_path", type=str, default=TOKENIZER_PATH)
    parser.add_argument("--codec_model_path", type=str, default=CODEC_MODEL_PATH)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--attn_impl", type=str, default=ATTN_IMPL)
    args = parser.parse_args()

    TARGET_SR = int(args.target_sr)
    MODEL_PATH = args.model_path
    TOKENIZER_PATH = args.tokenizer_path
    CODEC_MODEL_PATH = args.codec_model_path
    DEVICE = args.device
    ATTN_IMPL = args.attn_impl

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
