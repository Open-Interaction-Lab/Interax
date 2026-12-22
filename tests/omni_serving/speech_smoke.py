"""Smoke-test the SGLang-Omni speech servers: TTS streaming, abort on disconnect, and live ASR."""

import argparse
import asyncio
import json
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
import soxr

SENTENCES = [
    "今天天气不错，我们下午去公园散步吧。",
    "帮我做两页介绍太阳系的幻灯片，第一页讲八大行星。",
    "请把第二页的标题改短一点，字体再大一些。",
    "这个周末我想去北京看长城，你有什么建议吗？",
]
ASR_RATE = 16000
APPEND_MS = 200


async def synthesize(http: aiohttp.ClientSession, args: argparse.Namespace, text: str) -> dict:
    body = {
        "model": args.tts_model,
        "input": text,
        "voice": args.voice,
        "language": "Chinese",
        "seed": 42,
        "max_new_tokens": 600,
        "stream": True,
        "stream_format": "audio",
        "response_format": "pcm",
    }
    start = time.perf_counter()
    first_chunk = None
    pcm = bytearray()
    async with http.post(f"{args.tts}/v1/audio/speech", json=body) as response:
        assert response.status == 200, await response.text()
        async for chunk in response.content.iter_any():
            if first_chunk is None:
                first_chunk = time.perf_counter() - start
            pcm.extend(chunk)
    total = time.perf_counter() - start
    audio_s = len(pcm) / 2 / args.tts_rate
    return {"pcm": bytes(pcm), "ttfb_s": first_chunk, "total_s": total, "audio_s": audio_s}


async def abort_mid_stream(http: aiohttp.ClientSession, args: argparse.Namespace) -> float:
    body = {
        "model": args.tts_model,
        "input": "这是一段很长的文本，用来测试在合成过程中断开连接以后服务端是否会停止生成。" * 4,
        "voice": args.voice,
        "language": "Chinese",
        "max_new_tokens": 600,
        "stream": True,
        "stream_format": "audio",
        "response_format": "pcm",
    }
    start = time.perf_counter()
    async with http.post(f"{args.tts}/v1/audio/speech", json=body) as response:
        async for _ in response.content.iter_any():
            break
    return time.perf_counter() - start


async def transcribe(http: aiohttp.ClientSession, args: argparse.Namespace, pcm16k: bytes) -> dict:
    events: list[tuple[float, dict]] = []
    async with http.post(args.asr, json={"language": "Chinese"}) as response:
        response.raise_for_status()
        created = await response.json()
    session_id = created["session_id"]
    session_url = f"{args.asr.rstrip('/')}/{session_id}"
    async with http.get(f"{session_url}/events") as stream:
        step = ASR_RATE * 2 * APPEND_MS // 1000
        start = time.perf_counter()

        async def reader() -> None:
            async for line in stream.content:
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line[5:].strip())
                events.append((time.perf_counter() - start, event))
                if event.get("type") == "transcription.segment" and event.get("is_final"):
                    return

        reading = asyncio.create_task(reader())
        for offset in range(0, len(pcm16k), step):
            chunk = pcm16k[offset : offset + step]
            async with http.post(f"{session_url}/audio", data=chunk) as response:
                response.raise_for_status()
            await asyncio.sleep(APPEND_MS / 1000)
        committed_at = time.perf_counter() - start
        async with http.post(f"{session_url}/commit") as response:
            response.raise_for_status()
        await asyncio.wait_for(reading, timeout=30)
    async with http.post(f"{session_url}/done") as response:
        response.raise_for_status()
    segments = [(t, e) for t, e in events if e.get("type") == "transcription.segment"]
    partials = [(t, e["text"]) for t, e in segments if not e["is_final"]]
    final_t, final = next((t, e["text"]) for t, e in segments if e["is_final"])
    return {
        "session": created.get("session", {}),
        "partials": partials,
        "final": final,
        "first_partial_s": partials[0][0] if partials else None,
        "final_after_commit_s": final_t - committed_at,
        "event_types": sorted({e.get("type", "?") for _, e in events}),
    }


def cer(reference: str, hypothesis: str) -> float:
    ref = [c for c in reference if c.isalnum()]
    hyp = [c for c in hypothesis if c.isalnum()]
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(len(ref), 1)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", default="http://127.0.0.1:8000/v1/realtime/sessions")
    parser.add_argument("--tts", default="http://127.0.0.1:8006")
    parser.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--voice", default="Vivian", help="built-in CustomVoice speaker")
    parser.add_argument("--tts-rate", type=int, default=24000)
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()

    async with aiohttp.ClientSession() as http:
        for text in SENTENCES:
            tts = await synthesize(http, args, text)
            rtf = tts["total_s"] / tts["audio_s"]
            print(
                f"TTS ttfb={tts['ttfb_s']:.3f}s total={tts['total_s']:.2f}s "
                f"audio={tts['audio_s']:.2f}s rtf={rtf:.2f} | {text}"
            )
            samples = np.frombuffer(tts["pcm"], dtype="<i2")
            pcm16k = soxr.resample(samples, args.tts_rate, ASR_RATE).astype("<i2").tobytes()
            if args.save_dir:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                with wave.open(str(args.save_dir / f"{SENTENCES.index(text)}.wav"), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(ASR_RATE)
                    out.writeframes(pcm16k)
            asr = await transcribe(http, args, pcm16k)
            print(
                f"ASR interval={asr['session'].get('decode_interval_ms')}ms "
                f"first_partial={asr['first_partial_s']} partials={len(asr['partials'])} "
                f"final_after_commit={asr['final_after_commit_s']:.3f}s "
                f"cer={cer(text, asr['final']):.3f} | {asr['final']}"
            )
            for t, partial in asr["partials"]:
                print(f"    {t:5.2f}s {partial}")
        print(f"TTS abort after first chunk at {await abort_mid_stream(http, args):.3f}s")


if __name__ == "__main__":
    asyncio.run(main())
