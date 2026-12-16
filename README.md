# Raspberry Pi 5 · SeaFormer-Tiny 실시간 다중 클래스 분할

AI반도체설계혁신특론 설계 프로젝트. Raspberry Pi 5 CPU에서 카메라 영상을 받아 ADE20K 150개 클래스 중 하나를 각 픽셀에 할당합니다. FP32 ONNX 모델 세 개와 영어 웹 UI를 포함합니다.

[모델과 출처](NOTICE.md)

## 빠른 시작

Raspberry Pi OS 64-bit Desktop, CPython 3.11~3.13, C 컴파일러, Chromium 또는 Firefox가 필요합니다. CSI 모듈에는 rpicam-apps가 필요합니다. 처음 설치할 때는 인터넷에 연결합니다. 정지 이미지나 동영상 파일로 테스트할 때는 카메라가 필요 없습니다. 설치가 끝나면 로컬에서 오프라인으로 실행할 수 있습니다.

저장소를 복제하거나 다운로드한 ZIP을 풀고 `setup.sh`가 있는 폴더에서 실행합니다.


```bash
sudo apt update
sudo apt install -y build-essential python3-venv
bash setup.sh
```

## 실시간 카메라 실행

USB 카메라를 연결한 뒤 실행합니다. 장치가 `/dev/video1`이면 `--camera 1`을 사용합니다. 설치 후에는 이 명령만 다시 실행하면 됩니다.

```bash
bash run_camera.sh --camera 0 --model 416x320 --stability fast --threads 3 --mask-threads 4
```

설치 스크립트가 가상환경을 만들고 C 커널을 컴파일한 뒤 3개 모델과 4개 안정화 모드를 카메라 없이 검사합니다. 브라우저가 열리지 않으면 같은 Pi에서 http://127.0.0.1:8765/ 로 접속합니다. Ctrl+C로 종료하면 results/live_stats.json과 시각별 사본이 저장됩니다.

## 실시간 실행 옵션

```bash
# 384×288 실행 예시
bash run_camera.sh --camera 0 --model 384x288 --threads 4 --mask-threads 4 --stability fast
# CSI 또는 로컬 동영상
bash run_camera.sh --csi 0
bash run_camera.sh --video /path/to/video.mp4
# 카메라 없는 회귀 검사
.venv/bin/python tests/smoke.py
```

Resolution에서 384×288, 416×320, 512×384를 선택합니다. 모델 전환 시 세션을 교체하고 안정화 기록을 초기화합니다. 640×480 카메라 입력은 416×320 모델에서 위아래 각 4픽셀을 패딩합니다. Fast는 움직임에 따라 EMA 가중치를 조절합니다. Balanced와 Strong은 클래스 점수 차이를 추가로 반영하고 정적 영역에서 각각 2회, 3회 연속 예측을 확인합니다. Off는 시간 필터를 끕니다.

Original, Overlay, Mask 모드로 비교합니다. Original에서도 추론은 계속되며 Pause는 브라우저 표시에만 적용됩니다. 범례는 4픽셀 간격으로 추정한 면적 비율입니다. 모델에는 키보드와 마우스가 독립 클래스로 없으며, 작은 물체나 근접 장면에서 오분류가 발생할 수 있습니다.

## 벤치마크 실행

설치 후 저장소 루트에서 실행합니다. `bash benchmark.sh` 또는 `.venv/bin/python scripts/run_optimized.py`만 실행하면 사용법과 예시가 표시됩니다. 입력은 이미지, USB 카메라, 동영상 중 하나를 선택합니다. 아래 파일 경로는 실제 파일 위치로 바꿔 주세요.

```bash
# 정지 이미지 한 장을 반복 처리
bash benchmark.sh --image /path/to/image.jpg --variants 416x320 --threads 3 --mask-threads 4 --overlay

# USB 카메라를 사용하기 전에 실행 중인 라이브 앱을 Ctrl+C로 종료
bash benchmark.sh --camera 0 --variants 416x320 --threads 3 --mask-threads 4 --overlay

# 로컬 동영상
bash benchmark.sh --video /path/to/clip.mp4 --variants 416x320 --threads 3 --mask-threads 4 --overlay
```

- 이미지에서 `--variants`를 생략하면 세 모델을 모두 실행합니다. 카메라와 동영상은 모델 하나와 추론 스레드 수 하나를 지정합니다.
- 기본값은 준비 5회와 측정 20회입니다. `--warmup`과 `--iterations`로 조절합니다. 동영상은 준비 구간보다 길어야 하며 파일이 끝나면 그때까지 처리한 프레임으로 계산합니다.
- 결과는 `results/benchmark.json`과 마스크 PNG에 저장됩니다. `--overlay`를 사용하면 합성 시간도 포함하고 합성 PNG를 저장합니다. 영상 입력은 마지막 처리 프레임을 저장합니다. 같은 이름의 결과는 덮어쓰므로 보존하려면 `--output-dir`로 다른 폴더를 지정합니다.
- `pipeline_fps`는 입력을 읽은 뒤 수행하는 처리의 속도입니다. 영상과 카메라의 `capture_pipeline_fps`는 프레임 읽기까지 포함합니다. 이 벤치마크는 순차 처리하며 라이브 앱의 시간 필터, JPEG 전송, 브라우저 표시는 포함하지 않습니다.
