# AGENTS.md

These are this project's rules. They add to the user's own instructions for the agent and never override them.

## Project in one sentence

local-asr is a self-hosted speech-to-text app: a web UI, a job API and an OpenRouter-compatible transcription API over
local Qwen3-ASR models and OpenRouter's speech-to-text models, with word times from the local forced aligner.

## Rules

- Read `README.md` (what it does, API, configuration) and `docs/development.md` (gate, layout) when the task needs them.
- One home per fact: what code does lives in the code, configuration in README.md, the gate in docs/development.md.
- English only in the repo: code, comments, docs, UI copy, commit messages.
- Never commit runtime data (`local/`, `data/`), model files, secrets (`.env`, keys), anyone's real recordings or
  transcripts, or personal names and paths. Test audio is generated in the tests.
- Tests never load a real model or call OpenRouter: use the fake engine and `httpx.MockTransport`.
- The API follows OpenRouter's `/audio/transcriptions` request and response shapes; an addition is named in README.md.
- A figure (speed, memory) in the docs states its hardware, input and versions, and comes from a measurement.
