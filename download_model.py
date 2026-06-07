"""모델 다운로드: kd2_small_best.zip을 Google Drive에서 받아 model/ 폴더에 풉니다."""
import sys, subprocess, zipfile, shutil
from pathlib import Path

FILE_ID = "1D8xy0H5qHTFWG70LQFM4v7X2BPQqJhuu"
MODEL_DIR = Path(__file__).parent / "model"
ZIP_PATH = Path(__file__).parent / "kd2_small_best.zip"


def main():
    if (MODEL_DIR / "model.safetensors").exists():
        print(f"모델이 이미 있습니다: {MODEL_DIR}")
        return
    try:
        import gdown
    except ImportError:
        print("gdown 설치 중...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "-q"])
        import gdown
    print("모델 다운로드 중... (약 850MB)")
    gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", str(ZIP_PATH), quiet=False)
    if not ZIP_PATH.exists():
        print("다운로드 실패. 링크 공유 설정을 확인하세요.")
        sys.exit(1)
    print("압축 해제 중...")
    tmp = Path(__file__).parent / "_tmp_model"
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(tmp)
    found = list(tmp.rglob("model.safetensors"))
    if not found:
        print("압축 안에서 model.safetensors를 찾지 못했습니다.")
        sys.exit(1)
    src_dir = found[0].parent
    MODEL_DIR.mkdir(exist_ok=True)
    for f in src_dir.iterdir():
        shutil.copy(str(f), str(MODEL_DIR / f.name))
    shutil.rmtree(tmp, ignore_errors=True)
    ZIP_PATH.unlink(missing_ok=True)
    print(f"완료. 모델 위치: {MODEL_DIR}")


if __name__ == "__main__":
    main()
