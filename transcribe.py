"""
한국어 속삭임 인식 (Whisphone 외이도 속삭임용 Whisper Small)
==========================================================
m4a/wav/mp3 속삭임 파일 -> 16kHz wav 변환 -> 외이도 가공 -> KD Small 모델 추론

사용법:
    python transcribe.py 속삭임.m4a
    python transcribe.py 속삭임.m4a --compare   # 기본 Small 모델과 비교
    python transcribe.py 속삭임.m4a --keep      # 중간 wav 파일 보존
    python transcribe.py 속삭임.m4a --raw       # 외이도 가공 없이 추론
"""
import sys
import argparse
import tempfile
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "model"
BASE_MODEL = "openai/whisper-small"
LANGUAGE = "korean"
TASK = "transcribe"
SAMPLING_RATE = 16000
MAX_NEW_TOKENS = 444


def to_wav(input_path, out_wav):
    import librosa
    import soundfile as sf
    audio, _ = librosa.load(input_path, sr=SAMPLING_RATE, mono=True)
    sf.write(out_wav, audio, SAMPLING_RATE, subtype="PCM_16")
    return out_wav


def transcribe_one(model, processor, audio, sr, device, dtype):
    import torch
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    input_features = inputs.input_features.to(device, dtype=dtype)
    forced_decoder_ids = processor.get_decoder_prompt_ids(language=LANGUAGE, task=TASK)
    with torch.no_grad():
        pred_ids = model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    return processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()


def main():
    parser = argparse.ArgumentParser(description="한국어 속삭임 인식 (Whisper Small KD)")
    parser.add_argument("audio", help="입력 음성 파일 (m4a, wav, mp3 등)")
    parser.add_argument("--model", default=str(MODEL_DIR), help="KD 모델 폴더 경로")
    parser.add_argument("--compare", action="store_true",
                        help="기본 Whisper Small 모델과 결과를 비교")
    parser.add_argument("--keep", action="store_true", help="중간 wav 파일 보존")
    parser.add_argument("--raw", action="store_true", help="외이도 가공 생략")
    args = parser.parse_args()

    in_path = Path(args.audio)
    if not in_path.exists():
        print(f"[오류] 파일을 찾을 수 없습니다: {in_path}")
        sys.exit(1)

    model_dir = Path(args.model)
    if not (model_dir / "model.safetensors").exists():
        print(f"[오류] 모델을 찾을 수 없습니다: {model_dir}/model.safetensors")
        print("       먼저 python3 download_model.py 를 실행하세요.")
        sys.exit(1)

    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    from ear_canal import process_file
    import soundfile as sf

    workdir = Path(tempfile.mkdtemp(prefix="whisper_"))
    converted = workdir / "converted.wav"
    processed = workdir / "ear_canal.wav"

    try:
        print(f"[1/3] 음성 변환: {in_path.name} -> 16kHz wav")
        to_wav(str(in_path), str(converted))

        if args.raw:
            print(f"[2/3] 외이도 가공 생략 (--raw)")
            audio_for_model = converted
        else:
            print(f"[2/3] 외이도 가공 적용 (Whisphone 음향 특성)")
            process_file(str(converted), str(processed))
            audio_for_model = processed

        print(f"[3/3] 추론 중...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        processor = WhisperProcessor.from_pretrained(BASE_MODEL, language=LANGUAGE, task=TASK)
        audio, sr = sf.read(str(audio_for_model), dtype="float32")

        kd_model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        kd_model.eval()
        kd_text = transcribe_one(kd_model, processor, audio, sr, device, dtype)
        del kd_model
        if device == "cuda":
            torch.cuda.empty_cache()

        base_text = None
        if args.compare:
            print(f"      기본 Whisper Small 다운로드/추론 중...")
            base_model = WhisperForConditionalGeneration.from_pretrained(
                BASE_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
            base_model.eval()
            base_text = transcribe_one(base_model, processor, audio, sr, device, dtype)
            del base_model
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"\n{'='*60}")
        print(f"  인식 결과")
        print(f"{'='*60}")
        if args.compare:
            print(f"  [기본 Small]   {base_text}")
            print(f"  [KD Small]     {kd_text}")
        else:
            print(f"  {kd_text}")
        print(f"{'='*60}\n")

        if args.keep:
            import shutil
            out = in_path.with_name(in_path.stem + "_earcanal.wav")
            shutil.copy(str(audio_for_model), str(out))
            print(f"  가공된 음성 저장: {out}")

    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
