"""Command-line interface for running visit analysis, evaluation benchmarks, and web server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .pipeline import SalesCoachPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="sales-coach", description="Zeex AI Field Sales Coach CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze a single field-sales audio file")
    p_analyze.add_argument("audio_path", help="Path to .wav / .m4a / .mp3 audio recording")
    p_analyze.add_argument("--rep-id", default="REP-101")
    p_analyze.add_argument("--rep-name", default="Rahul Verma")
    p_analyze.add_argument("--store-name", default="City Care Pharmacy")
    p_analyze.add_argument("--language", default="auto", help="auto | en | hi | ta | te | mr | gu | bn")
    p_analyze.add_argument("--checklist", default=None, help="Path to checklist YAML")
    p_analyze.add_argument("--asr", default=None, help="faster_whisper | gemini | sarvam")
    p_analyze.add_argument("--out", default=None, help="Optional path to save structured JSON output")
    p_analyze.add_argument("--no-persist", action="store_true")

    p_serve = sub.add_parser("serve", help="Start the FastAPI dashboard & API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "analyze":
        pipe = SalesCoachPipeline(Settings())
        res = pipe.analyze(
            audio_path=args.audio_path,
            rep_id=args.rep_id,
            rep_name=args.rep_name,
            store_name=args.store_name,
            language=args.language,
            checklist_path=args.checklist,
            asr_provider_override=args.asr,
            persist=not args.no_persist,
        )
        out_json = res.model_dump_json(indent=2)
        if args.out:
            Path(args.out).write_text(out_json, encoding="utf-8")
            print(f"Saved structured output to {args.out}")
        else:
            print(out_json)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("sales_coach.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
