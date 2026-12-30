# local-asr

Self-hosted speech-to-text with a web UI and an API for agents.

- **Local models.** [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) 1.7B and 0.6B run on your machine, so
  your audio stays there. They cover 30 languages and 22 Chinese dialects, and they handle speech over music.
- **OpenRouter models.** Any of [OpenRouter's speech-to-text models](https://openrouter.ai/collections/speech-to-text-models)
  (Whisper, GPT-4o Transcribe, Deepgram, ElevenLabs and others) works with your own key.
- **Word timestamps for every model.** The local
  [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) times each word, whichever model
  wrote the transcript. Subtitles are cut from those times.
- **Outputs.** Every transcript comes as text, SRT, VTT and JSON.
- **Input.** Audio and video files of any length. Long files are cut at pauses, so no word is split.
- **API.** The [OpenRouter transcription API](https://openrouter.ai/docs/guides/overview/multimodal/stt), so OpenAI and
  OpenRouter SDKs, agents and apps work by changing their base URL.

## Quick start

You need Docker.

```sh
git clone https://github.com/0xBeycan/local-asr.git
cd local-asr
docker compose up -d
```

Open <http://127.0.0.1:8000>. Drop a file, pick a model, and read, play or download the transcript.

On first use, a local model and the aligner download into the `models` volume. The 1.7B model is about 4.1 GB in bf16,
the 0.6B model about 1.6 GB, and the aligner about 1.8 GB. Later runs start right away.

The `models` volume lives on Docker's own disk, which is often small on macOS and Windows. To keep the models in your
Hugging Face cache instead (and reuse what `hf download` already fetched there):

```sh
LOCAL_ASR_MODELS_DIR=$HOME/.cache/huggingface docker compose up -d
```

**Hardware.** The `app` image ships the CPU build of torch, so it runs the models on the CPU, on any machine. On an
NVIDIA GPU, run the CUDA image instead; see [NVIDIA GPU](#nvidia-gpu). On a Mac, the Apple GPU (MPS) is used when you
run the app without Docker; see [Running without Docker](#running-without-docker).

**Speed and memory,** measured with `local/qwen3-asr-1.7b` plus the aligner (bf16, torch 2.16.0, Transformers 5.27.1)
on clips of 6 to 91 s, on an Apple M3 Pro with 18 GB:

| Where | Time per clip | Memory |
|---|---|---|
| Without Docker, Apple GPU (MPS) | about 0.2x the clip's length: 697 s of audio in 142 s over 48 clips; the first clip, which loads both models, took 24 s | 7.7 GB (process footprint) |
| Docker, CPU (`LOCAL_ASR_THREADS=4`, 8 CPUs for Docker) | about 8x the clip's length: 47 s of audio in 392 s over 3 clips | 6.3 GiB peak (`docker stats`) |

Both models stay loaded between jobs, which is most of the memory. NVIDIA GPUs are not measured yet.

## NVIDIA GPU

On a Linux host with an NVIDIA GPU:

```sh
docker compose --profile cuda up -d app-cuda
```

This builds `local-asr:cuda`, the same app with torch's CUDA 13.5 build, and gives it one GPU. It uses the same port,
settings and volumes as `app`, so stop `app` first (`docker compose stop app`). The build downloads over 3 GB of torch
and NVIDIA CUDA wheels.

The host needs:

- An NVIDIA GPU of the Turing generation or newer: compute capability 7.5 and up on x86_64, 8.0 and up on arm64. These
  are the GPUs torch 2.16.0's CUDA 13.5 wheels are built for.
- An NVIDIA driver of version 580 or newer. CUDA 13.5 comes with the R620 driver branch, and NVIDIA's CUDA minor version
  compatibility runs CUDA 13 applications on drivers from 580 on (see the
  [CUDA Toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/)).
- The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
  which hands the GPU to the container.

The image brings the CUDA libraries itself; the host needs no CUDA Toolkit. To check that the models run on the GPU:

```sh
curl -s http://127.0.0.1:8000/api/health
```

The answer has `"device": "cuda"`, and the UI shows `cuda` beside the version.

## OpenRouter

There are two ways to give the app an OpenRouter key:

- In the UI: **Settings → OpenRouter API key**. The key is stored on the server, in the `data` volume.
- On the server: `OPENROUTER_API_KEY=sk-or-... docker compose up -d`.

OpenRouter models then show up in the model list. Audio sent to them leaves your machine and is billed by OpenRouter;
local models never send anything out. local-asr sends no telemetry, and the image turns off Hugging Face's
(`HF_HUB_DISABLE_TELEMETRY=1`).

## API

The live reference is at <http://127.0.0.1:8000/docs>, and the schema at `/openapi.json`.

### OpenRouter-compatible

| Method | Path | |
|---|---|---|
| `POST` | `/api/v1/audio/transcriptions` | Transcribe. JSON with base64 `input_audio`, or an OpenAI-style multipart `file` upload |
| `GET` | `/api/v1/audio/transcriptions/models` | Local and OpenRouter models (also at `/api/v1/models`) |

Request fields are `model`, `language` (a code such as `en`; leave it out to detect the language), `prompt` (context
or names), `response_format` and `timestamp_granularities`. `response_format` can be `json`, `verbose_json`, `text`,
`srt` or `vtt`; `text`, `srt` and `vtt` are additions to OpenRouter's set. `verbose_json` returns `segments`, plus
`words` when `timestamp_granularities` includes `word`.

Model ids:

- Local models: `local/qwen3-asr-1.7b` and `local/qwen3-asr-0.6b`.
- OpenRouter models: any OpenRouter id, for example `openai/whisper-large-v3`.

```sh
curl http://127.0.0.1:8000/api/v1/audio/transcriptions \
  -F file=@talk.mp3 -F model=local/qwen3-asr-1.7b -F response_format=verbose_json -F "timestamp_granularities[]=word"
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/api/v1", api_key="unused")
with open("talk.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="local/qwen3-asr-1.7b", file=f).text)
```

An OpenRouter key can also come with each request, which lets a client use its own key:

- in an `X-OpenRouter-Key` header, or
- as a `Bearer sk-or-...` token, when the server has no `LOCAL_ASR_API_KEY`.

### Jobs

The UI uses these routes. They also suit long files and batches, because a request returns at once and the work runs
in the background. Local-model jobs run one at a time; OpenRouter jobs run in parallel.

| Method | Path | |
|---|---|---|
| `POST` | `/api/jobs` | Multipart: `file`, `model`, `language`, `prompt`, `align` (word times, default true). Returns the job |
| `GET` | `/api/jobs` | All jobs, newest first |
| `GET` | `/api/jobs/{id}` | Status, `stage`, `progress` (0 to 1), `error` |
| `GET` | `/api/jobs/{id}/transcript` | The transcript (verbose JSON with words) |
| `GET` | `/api/jobs/{id}/download/{fmt}` | `txt`, `srt`, `vtt` or `json` as a file |
| `GET` | `/api/jobs/{id}/media` | The uploaded file |
| `DELETE` | `/api/jobs/{id}` | Cancel and delete |

### Access

The compose file publishes the port on `127.0.0.1` only. Before you open it to a network, set `LOCAL_ASR_API_KEY`.
Every `/api` route then needs `Authorization: Bearer <key>` or `X-API-Key: <key>`, and the UI asks for the key under
**Settings → Access token**.

## Command line

The image also transcribes files without the server:

```sh
docker run --rm -v "$PWD:/work" -v local-asr_models:/models local-asr \
  local-asr transcribe /work/talk.mp3 /work/interview.mp4 --language en --format json,srt,txt
```

The outputs land beside each file, or in `--out`. Run `local-asr transcribe --help` for every option, and
`local-asr models` for the model list. On an NVIDIA GPU, use the `local-asr:cuda` image and add `--gpus all`.

## Configuration

Environment variables (the compose file passes the common ones):

| Variable | Default | |
|---|---|---|
| `OPENROUTER_API_KEY` | | Enables OpenRouter models |
| `LOCAL_ASR_API_KEY` | | Requires this key on every API call |
| `LOCAL_ASR_DEFAULT_MODEL` | `local/qwen3-asr-1.7b` | The model the UI and API use when none is given |
| `LOCAL_ASR_MODELS` | the two Qwen3-ASR models | Local models as `id=repo_or_path,...`, e.g. a mirror or a local folder |
| `LOCAL_ASR_ALIGNER` | `Qwen/Qwen3-ForcedAligner-0.6B-hf` | Aligner repo or path |
| `LOCAL_ASR_DEVICE` | `auto` | `auto` (CUDA, then MPS, then CPU), `cpu`, `cuda`, `mps`; `/api/health` reports the one in use |
| `LOCAL_ASR_DTYPE` | `bfloat16` | `bfloat16`, `float16` or `float32` |
| `LOCAL_ASR_THREADS` | `0` | CPU threads for torch; 0 lets torch decide |
| `LOCAL_ASR_CHUNK_SECONDS` | `120` | Longest piece a local model transcribes at once |
| `LOCAL_ASR_REMOTE_CHUNK_SECONDS` | `240` | Longest piece sent to OpenRouter in one request |
| `LOCAL_ASR_REMOTE_WORKERS` | `3` | OpenRouter jobs that run at once |
| `LOCAL_ASR_DATA` | `/data` in the image | Jobs and settings |
| `HF_HOME` | `/models` in the image | Model cache |
| `LOCAL_ASR_PORT` | `8000` | Host port (compose only) |
| `LOCAL_ASR_MODELS_DIR` | the `models` volume | Host folder mounted as the model cache (compose only) |
| `TORCH_EXTRA` | `cpu` | The torch the image installs: `cpu` or `cuda` (image build argument; `app-cuda` sets `cuda`) |

## Languages

Qwen3-ASR transcribes Arabic, Cantonese, Chinese, Czech, Danish, Dutch, English, Filipino, Finnish, French, German,
Greek, Hindi, Hungarian, Indonesian, Italian, Japanese, Korean, Macedonian, Malay, Persian, Polish, Portuguese,
Romanian, Russian, Spanish, Swedish, Thai, Turkish and Vietnamese.

The aligner times words in Chinese, Cantonese, English, French, German, Italian, Portuguese, Russian and Spanish.
Japanese and Korean need tokenizers that this image does not ship. In other languages a transcript still gets
segments: OpenRouter's segments where the model returns them, otherwise one segment per piece of audio.

## Running without Docker

You need Python 3.14, [uv](https://docs.astral.sh/uv/), ffmpeg, and Node 26 with pnpm for the UI.

```sh
cd frontend && pnpm install && pnpm run build && cd ..
mkdir -p src/local_asr/web && cp -r frontend/dist/* src/local_asr/web/
uv run --extra cpu local-asr serve
```

torch comes with an extra, and uv installs none by default, so pick one:

- `--extra cpu` on any machine. On a Mac this uses the Apple GPU (MPS) when it is available.
- `--extra cuda` on Linux with an NVIDIA GPU: `uv run --extra cuda local-asr serve`. The GPU and driver needs are
  those in [NVIDIA GPU](#nvidia-gpu), without the Container Toolkit.

Pass the same extra to every `uv sync` and `uv run`. Without one, torch is left out and local models fail with
`torch is not installed`; a `uv sync` without it also removes torch from the venv.

## Development

Development and tests run in Docker; see [docs/development.md](docs/development.md).

Pinned versions:

- Python 3.14.11, uv 0.14.0
- torch 2.16.0: the CPU build (`cpu` extra) and the CUDA 13.5 build, `cu135` (`cuda` extra)
- Transformers 5.27.1, FastAPI 0.169.1
- Node 26.15.1, pnpm 12.31.0
- React 19.3.1, Vite 8.4.6, Tailwind CSS 4.3.5, TypeScript 7.1.2

## License

Apache-2.0. The Qwen3-ASR and Qwen3-ForcedAligner weights are Apache-2.0 too, published by the Qwen team. OpenRouter
models follow their providers' terms.
