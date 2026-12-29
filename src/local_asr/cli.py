"""Command line: `serve` starts the web UI and API; `transcribe` writes transcripts for files; `models` lists models."""

import argparse
import json
import sys
from pathlib import Path

from .audio import AudioError, decode
from .config import Settings
from .engines.base import EngineError, Request
from .languages import is_known, to_code
from .transcript import FORMATS


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .server import create_app

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")
    return 0


def _transcribe(args: argparse.Namespace, settings: Settings) -> int:
    from .service import Transcriber

    if not is_known(args.language):
        print(f"unknown language {args.language!r}", file=sys.stderr)
        return 2
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    bad = [f for f in formats if f != "json" and f not in FORMATS]
    if bad:
        print(f"unknown format(s): {', '.join(bad)} (json, srt, vtt, txt)", file=sys.stderr)
        return 2
    transcriber = Transcriber(settings)
    request = Request(
        model=args.model or settings.default_model,
        language=to_code(args.language),
        prompt=args.prompt or None,
        align=not args.no_align,
    )
    transcriber.engine_for(request.model)
    failed = done = 0
    for path in args.files:
        out_dir = Path(args.out) if args.out else path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        targets = {f: out_dir / f"{path.stem}.{f}" for f in formats}
        if args.skip_existing and all(t.exists() for t in targets.values()):
            done += 1
            continue
        try:
            transcript = transcriber.transcribe(decode(path), request)
        except (AudioError, EngineError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed += 1
            continue
        for fmt, target in targets.items():
            if fmt == "json":
                target.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=1))
            else:
                target.write_text(FORMATS[fmt][0](transcript))
        done += 1
        print(f"{done}/{len(args.files)} {path.name} [{transcript.language or '?'}] {transcript.text[:80]}", flush=True)
    print(f"transcribed {done}/{len(args.files)}, failed {failed}")
    return 1 if failed else 0


def _models(_: argparse.Namespace, settings: Settings) -> int:
    from .service import Transcriber

    transcriber = Transcriber(settings)
    for model in transcriber.models():
        print(f"{model.id}\t{model.engine}\t{model.name}")
    if transcriber.remote.catalog_error:
        print(transcriber.remote.catalog_error, file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local-asr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="start the web UI and the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)

    tr = sub.add_parser("transcribe", help="transcribe files and write the results beside them (or into --out)")
    tr.add_argument("files", nargs="+", type=Path)
    tr.add_argument("--model", default="", help="a local/ id or an OpenRouter model id (default: the server default)")
    tr.add_argument("--language", default="auto", help="a code such as en, or auto (default)")
    tr.add_argument("--prompt", default="", help="context or hotwords to bias the transcription")
    tr.add_argument("--no-align", action="store_true", help="skip word timestamps")
    tr.add_argument("--format", default="json,srt,txt", help="comma list of json, srt, vtt, txt")
    tr.add_argument("--out", default="", help="output folder (default: beside each file)")
    tr.add_argument("--skip-existing", action="store_true", help="skip files whose outputs all exist")
    tr.set_defaults(run=_transcribe)

    models = sub.add_parser("models", help="list the local and OpenRouter models")
    models.set_defaults(run=_models)

    args = parser.parse_args(argv)
    try:
        return args.run(args, Settings.from_env())
    except (EngineError, ValueError) as exc:
        print(f"local-asr: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
