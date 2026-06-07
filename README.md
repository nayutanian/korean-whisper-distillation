# 한국어 속삭임 인식 (Korean Whisper Distillation)

외이도(귀 안쪽)에서 녹음되는 한국어 속삭임을 인식하는 Whisper Small 모델입니다.
Whisphone 방식의 골전도 속삭임 음향 특성에 맞춰, Whisper Large 교사 모델을
LoRA로 파인튜닝한 뒤 그 지식을 Whisper Small 학생 모델로 지식 증류(Knowledge
Distillation)하여 만들었습니다.

음성 파일을 넣으면 16kHz 변환 → 외이도 음향 가공 → 모델 추론을 거쳐 인식 결과를
터미널에 출력합니다.

## 설치

```bash
git clone https://github.com/nayutansn/korean-whisper-distillation.git
cd korean-whisper-distillation

# (선택) 가상환경
python3 -m venv venv && source venv/bin/activate

pip install -r requirements.txt
```

모델 파일(`model/`)은 Git LFS로 관리됩니다. LFS가 설치되어 있어야 모델이 함께
받아집니다.

```bash
git lfs install
git lfs pull
```

## 사용법

```bash
python transcribe.py 속삭임.m4a
```

m4a, wav, mp3 등 librosa가 읽을 수 있는 형식이면 됩니다.

옵션:
- `--raw` : 외이도 가공을 생략하고 원본 음성 그대로 추론합니다. 이미 외이도
  마이크로 녹음한 파일이라면 이 옵션을 씁니다.
- `--keep` : 외이도 가공을 거친 중간 wav 파일을 입력 파일 옆에 저장합니다.
- `--model <경로>` : 모델 폴더 경로를 직접 지정합니다. (기본값: `model/`)

예시 출력:

```
[1/3] 음성 변환: 속삭임.m4a -> 16kHz wav
[2/3] 외이도 가공 적용 (Whisphone 음향 특성)
[3/3] Whisper Small (KD) 추론 중...

============================================================
  인식 결과
============================================================
  내일 아침 일곱 시에 알람 맞춰줘
============================================================
```

## 외이도 가공이란

일반 마이크로 녹음한 속삭임과 외이도 안쪽 마이크가 잡는 속삭임은 음향 특성이
다릅니다. 이 모델은 후자에 맞춰 학습되었으므로, 일반 녹음 파일은 학습 분포에
맞도록 다음 가공을 거칩니다(`ear_canal.py`).

- 외이도 폐쇄 효과에 의한 저주파(200~500Hz) 증폭
- 골전도 특성에 의한 고주파(2kHz 이상) 감쇠
- 외이도 공명(3kHz 부근) 강조
- 미세 배경 노이즈 추가 및 음량 정규화

## 구성

```
korean-whisper-distillation/
├── transcribe.py      메인 실행 스크립트
├── ear_canal.py       외이도 음향 가공
├── requirements.txt
└── model/             Whisper Small KD 모델 (Git LFS)
```

## 참고

음성 입력 처리에는 GPU가 없어도 동작하지만, CPU에서는 추론이 느릴 수 있습니다.
CUDA가 있으면 자동으로 GPU(fp16)를 사용합니다.
