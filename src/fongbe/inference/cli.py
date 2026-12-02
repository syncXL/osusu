from __future__ import annotations

import argparse
from typing import Sequence


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline single-thread CPU/GPU inference CLI for Fongbe Parakeet ASR."
    )
    parser.add_argument("--model-dir", required=True, help="Path to local quantized/FP HF or ONNX Parakeet directory.")
    parser.add_argument("--subfolder", default=None, help="Optional HF repo subfolder for ONNX models.")
    parser.add_argument("--csv", required=True, help="Input CSV with columns id/ID and audio_path.")
    parser.add_argument("--root", default=None, help="Root directory for relative audio_path entries.")
    parser.add_argument("--output", required=True, help="Output Zindi submission CSV path (ID,Target).")
    parser.add_argument("--lm-path", default=None, help="Optional binary KenLM trie path.")
    parser.add_argument("--beam-size", type=int, default=1, help="Beam width (1 runs fast greedy TDT).")
    parser.add_argument("--lm-alpha", type=float, default=0.3, help="KenLM shallow-fusion weight.")
    parser.add_argument("--lm-beta", type=float, default=0.0, help="Token insertion bonus.")
    parser.add_argument("--use-vad", action="store_true", help="Enable offline Silero VAD segmentation.")
    parser.add_argument("--vad-onnx-path", default=None, help="Optional explicit path to silero_vad.onnx.")
    parser.add_argument(
        "--target-format",
        default="diacritics",
        choices=("diacritics", "syllables"),
        help="Output orthography format (default: diacritics).",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (default: cpu).")
    parser.add_argument("--batch-size", type=int, default=1, help="Micro-batch size (kept 1 for low RSS).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max utterances to process.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from fongbe.inference.runner import FongbeInferenceEngine

    engine = FongbeInferenceEngine(
        model_dir=args.model_dir,
        subfolder=args.subfolder,
        lm_path=args.lm_path,
        beam_size=args.beam_size,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
        use_vad=args.use_vad,
        vad_onnx_path=args.vad_onnx_path,
        device=args.device,
        local_files_only=True,
    )
    _, summary = engine.transcribe_csv(
        csv_path=args.csv,
        root_dir=args.root,
        output_csv=args.output,
        target_format=args.target_format,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    print(
        f"Wrote {summary['num_rows']} rows ({summary['empty_count']} empty) to {summary['output_csv']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
