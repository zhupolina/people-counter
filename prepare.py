"""Prepare the Windows CPU environment and the YOLO11n-Person-Face model for this project."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ENVIRONMENT = ROOT / ".venv"
MODELS = ROOT / "models"
WEIGHTS = MODELS / "yolov11n-person-face.pt"
EXPORTED = MODELS / "yolo11n_person_face_320_openvino_model"
WEIGHTS_URL = "https://drive.google.com/uc?export=download&id=12QB7NNB1HNcg9DZxVig1a6NWkZN99N1W"
WEIGHTS_SHA256 = "6f9d0bb02758dec4fab9c5ff6e52297a9a3965e44c0c24400abcae6696092bd0"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_model(weights_path, directory):
    import openvino as ov
    import torch
    from torch.nn import BatchNorm2d, Conv2d, Identity, MaxPool2d, ModuleList, Sequential, SiLU, Upsample
    from ultralytics.nn.modules import Concat, Conv, Detect, DWConv
    from ultralytics.nn.modules.block import Attention, Bottleneck, C2PSA, C3k, C3k2, DFL, PSABlock, SPPF
    from ultralytics.nn.tasks import DetectionModel

    torch.set_num_threads(4)
    allowed = [DetectionModel, Attention, Bottleneck, C2PSA, C3k, C3k2, DFL, PSABlock, SPPF,
               Concat, Conv, DWConv, Detect, SiLU, BatchNorm2d, ModuleList, Sequential,
               Conv2d, Identity, MaxPool2d, Upsample, set]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    source = checkpoint["model"]
    if source.names != {0: "person", 1: "face"}:
        raise RuntimeError("Веса должны содержать классы person и face.")

    model = DetectionModel("yolo11n.yaml", nc=2, verbose=False)
    model.load_state_dict(source.state_dict(), strict=True)
    model.eval().fuse(verbose=False)
    for tensor in model.parameters():
        tensor.requires_grad_(False)
    head = model.model[-1]
    head.export, head.format, head.dynamic = True, "openvino", False
    frame = torch.zeros(1, 3, 320, 320)
    with torch.inference_mode():
        model(frame)
        converted = ov.convert_model(model, example_input=frame, input=[tuple(frame.shape)])
        ov.save_model(converted, str(directory / "det.xml"))


def prepare_model():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if all((EXPORTED / name).is_file() for name in ("det.xml", "det.bin")):
        return

    MODELS.mkdir(exist_ok=True)
    if not WEIGHTS.is_file() or sha256(WEIGHTS) != WEIGHTS_SHA256:
        print("Скачиваю готовые веса YOLO11n-Person-Face.", flush=True)
        with tempfile.TemporaryDirectory(dir=MODELS) as temporary:
            pending = Path(temporary) / WEIGHTS.name
            with urlopen(WEIGHTS_URL, timeout=90) as response, pending.open("wb") as file:
                shutil.copyfileobj(response, file)
            if sha256(pending) != WEIGHTS_SHA256:
                raise RuntimeError("Контрольная сумма скачанной модели не совпала.")
            pending.replace(WEIGHTS)
    if sha256(WEIGHTS) != WEIGHTS_SHA256:
        raise RuntimeError(f"Контрольная сумма {WEIGHTS.name} не совпала.")

    print("Подготавливаю вариант модели для OpenVINO.", flush=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as temporary:
        stage = Path(temporary)
        export_model(WEIGHTS, stage)
        EXPORTED.mkdir(exist_ok=True)
        for name in ("det.bin", "det.xml"):
            (stage / name).replace(EXPORTED / name)


def main():
    if sys.version_info[:2] != (3, 11) or os.name != "nt":
        raise RuntimeError("Для этой сборки нужен Python 3.11 на Windows.")
    if sys.argv[1:] == ["--model"]:
        prepare_model()
        return

    python = ENVIRONMENT / "Scripts" / "python.exe"
    if not python.is_file():
        print("Создаю окружение Python.", flush=True)
        venv.create(ENVIRONMENT, with_pip=True)
    print("Устанавливаю зависимости из requirements.txt.", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", "--no-compile", "--disable-pip-version-check",
                    "-r", str(ROOT / "requirements.txt")], cwd=ROOT, check=True)
    subprocess.run([str(python), "-B", str(Path(__file__).resolve()), "--model"],
                   cwd=ROOT, check=True)
    print(r"Подготовка завершена. Запуск в PowerShell: .\.venv\Scripts\python.exe app.py", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Подготовка остановлена. {error}", file=sys.stderr)
        raise SystemExit(1)

