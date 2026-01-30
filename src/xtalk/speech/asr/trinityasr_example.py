import requests
import base64

# Use local WAV file (smaller one for quick test)
audio_file = "/home/fuhao/open-api/tests/康辉 vlog - isolated_16k.wav"

# Read and encode as base64
with open(audio_file, "rb") as f:
    b64_str = base64.b64encode(f.read()).decode('utf-8')
    audio_input = f"data:audio/wav;base64,{b64_str}"

print(f"Audio file size: {len(b64_str)} bytes (base64)")
print(f"Testing local API with base64 audio...")

payload = {
    "model": "moss-transcribe-diarize",
    "audio_data": audio_input,
    "sampling_params": {
        "max_new_tokens": 2048,
        "temperature": 0.0
    },
    "meta_info": True
}

response = requests.post(
    "http://localhost:6060/v1/audio/transcriptions",
    json=payload,
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-22833fa334ff36a4e84b91d55f7b66a8091b9f44ce4d9b6b"
    },
    timeout=300
)

print(f"\nStatus: {response.status_code}")
if response.status_code == 200:
    data = response.json()
    print(f"\n✅ Success!")
    text = data.get("text", "")
    print(f"\nTranscription ({len(text)} chars):")
    print("=" * 50)
    print(text[:500] + "..." if len(text) > 500 else text)
    print("=" * 50)

    if data.get("usage"):
        usage = data["usage"]
        print(f"\nUsage:")
        print(f"  Prompt tokens: {usage.get('prompt_tokens', 0)}")
        print(f"  Completion tokens: {usage.get('completion_tokens', 0)}")
        print(f"  Total tokens: {usage.get('total_tokens', 0)}")

    if data.get("meta_info"):
        meta = data["meta_info"]
        print(f"\nMeta info:")
        print(f"  E2E latency: {meta.get('e2e_latency', 0):.2f}s")
else:
    print(f"\n❌ Error: {response.text[:500]}")