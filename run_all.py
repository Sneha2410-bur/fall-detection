"""Launch the available fall-detection workflows from one menu."""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence


PROJECTS_ROOT = Path(__file__).resolve().parents[2]
PRIMARY_PROJECT = Path(__file__).resolve().parent
SENSOR_PROJECT_NAME = (
    "Elderly-Fall-Detection-Using-Deep-Learning-Models-LSTM-CNN-Bi-LSTM-and-GRU-main"
)
YOLO_PROJECT_NAME = "Real-Time-Person-Elderly-Fall-Detection-System-main"


def find_project(name: str) -> Path:
    outer = PROJECTS_ROOT / name
    nested = outer / name
    return nested if nested.is_dir() else outer


def run_process(script: Path, cwd: Path, arguments: Sequence[str]) -> int:
    if not script.is_file():
        print("Required project file not found: {}".format(script), file=sys.stderr)
        return 2
    return subprocess.run(
        [sys.executable, str(script)] + list(arguments),
        cwd=str(cwd),
        check=False,
    ).returncode


def missing_modules(modules: Sequence[str]) -> list:
    return [module for module in modules if importlib.util.find_spec(module) is None]


def run_transformer(source: str) -> int:
    app_dir = PRIMARY_PROJECT / "deployment" / "raspberry_pi"
    script = app_dir / "fall-detector.py"
    if source.isdigit():
        arguments = ["--source", "webcam"]
    else:
        video = Path(source).expanduser().resolve()
        if not video.is_file():
            print("Video file not found: {}".format(video), file=sys.stderr)
            return 2
        arguments = ["--source", "file", "--file", str(video)]
    return run_process(script, app_dir, arguments)


def run_yolo(source: str, device: Optional[str]) -> int:
    project = find_project(YOLO_PROJECT_NAME)
    missing = missing_modules(("torch", "ultralytics"))
    if missing:
        requirements = project / "requirements.txt"
        print(
            'YOLO dependencies missing ({}). Install them with:\n"{}" -m pip install -r "{}"'.format(
                ", ".join(missing), sys.executable, requirements
            ),
            file=sys.stderr,
        )
        return 2
    script = project / "main.py"
    if source != "demo" and not source.isdigit():
        video = Path(source).expanduser().resolve()
        if not video.is_file():
            print("Video file not found: {}".format(video), file=sys.stderr)
            return 2
        source = str(video)
    arguments = ["--source", source, "--show"]
    if device:
        arguments.extend(["--device", device])
    return run_process(script, project, arguments)


def run_sensor_training() -> int:
    project = find_project(SENSOR_PROJECT_NAME)
    script = project / "falldetection_models.py"
    dataset = PROJECTS_ROOT / "MobiAct_Dataset_v2.0" / "MobiAct_Dataset_v2.0" / "Annotated Data"
    if not dataset.is_dir():
        print(
            "Sensor training needs the MobiAct annotated dataset at:\n{}".format(dataset),
            file=sys.stderr,
        )
        return 2
    missing = missing_modules(("tensorflow", "pandas", "sklearn", "matplotlib", "seaborn"))
    if missing:
        requirements = project / "requirements.txt"
        print(
            'Sensor-training dependencies missing ({}). Install them with:\n"{}" -m pip install -r "{}"'.format(
                ", ".join(missing), sys.executable, requirements
            ),
            file=sys.stderr,
        )
        return 2
    print("Starting sensor-model training; it may take a long time.")
    return run_process(script, project, [])


def check_setup() -> int:
    sensor_project = find_project(SENSOR_PROJECT_NAME)
    yolo_project = find_project(YOLO_PROJECT_NAME)
    checks = [
        ("MediaPipe/TFLite app", PRIMARY_PROJECT / "deployment" / "raspberry_pi" / "fall-detector.py"),
        ("Transformer model", PRIMARY_PROJECT / "deployment" / "raspberry_pi" / "fall_detection_transformer.tflite"),
        ("YOLO application", yolo_project / "main.py"),
        ("YOLO pose weights", yolo_project / "yolov8n-pose.pt"),
        ("Sensor training script", sensor_project / "falldetection_models.py"),
        ("MobiAct dataset", PROJECTS_ROOT / "MobiAct_Dataset_v2.0" / "MobiAct_Dataset_v2.0" / "Annotated Data"),
    ]
    for label, path in checks:
        print("[{}] {}".format("OK" if path.exists() else "missing", label))

    required_modules = {
        "MediaPipe/TFLite": ("cv2", "mediapipe", "tensorflow"),
        "YOLO": ("cv2", "torch", "ultralytics"),
        "Sensor training": ("tensorflow", "pandas", "sklearn", "matplotlib", "seaborn"),
    }
    for workflow, modules in required_modules.items():
        missing = missing_modules(modules)
        if missing:
            print("[missing] {} dependencies: {}".format(workflow, ", ".join(missing)))
        else:
            print("[OK] {} dependencies".format(workflow))
    return 0


def choose_mode() -> str:
    while True:
        print(
            "\nFall Detection Suite\n"
            "  [1] MediaPipe + Transformer (webcam/video)\n"
            "  [2] YOLO pose + real-time fall pipeline (webcam/video/demo)\n"
            "  [3] Train wearable-sensor models (requires MobiAct dataset)\n"
            "  [4] Check setup\n"
            "  [0] Exit"
        )
        choice = input("Select a workflow: ").strip()
        choices = {"1": "transformer", "2": "yolo", "3": "sensor-train", "4": "check", "0": "exit"}
        if choice in choices:
            return choices[choice]
        print("Please choose 0, 1, 2, 3, or 4.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("transformer", "yolo", "sensor-train", "check"),
        help="Run a workflow directly instead of opening the menu.",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Camera index, video path, or 'demo' for --mode yolo.",
    )
    parser.add_argument("--device", help="Optional YOLO device, such as cpu or cuda.")
    args = parser.parse_args(argv)
    mode = args.mode or choose_mode()
    if mode == "exit":
        return 0
    if mode == "check":
        return check_setup()
    source = args.input or "0"
    if args.mode is None and mode in ("transformer", "yolo"):
        prompt = (
            "Enter a camera index, video path"
            + (", or 'demo'" if mode == "yolo" else "")
            + " [default: 0]: "
        )
        source = input(prompt).strip() or "0"
    if mode == "transformer":
        return run_transformer(source)
    if mode == "yolo":
        return run_yolo(source, args.device)
    if mode == "sensor-train":
        return run_sensor_training()
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        raise SystemExit(130)
