import requests

URL = "http://127.0.0.1:8083/tts/stream"
OUT_PATH = "out.pcm"

payload = {
    "text": """大家好，今天天气真不错，我是雷军，我要开喷余承东了。""",
    "prompt_audio": "/inspire/ssd/project/embodied-multimodality/zhaoyiwei-p-zhaoyiwei/voice-agent-backend/src/xtalk/speech/tts/moss_tts_realtime/audio/lj2.wav",
}

with requests.post(URL, json=payload, stream=True, timeout=600) as resp:
    resp.raise_for_status()
    with open(OUT_PATH, "wb") as f:
        for chunk in resp.iter_content(chunk_size=4096):
            if chunk:
                f.write(chunk)

print(f"saved: {OUT_PATH}")
print("play with: ffmpeg -f s16le -ar 24000 -ac 1 -i output.pcm output.wav")