# 배경 차분과 중심점 추적, ORB 평면 물체 재인식

[실험 보고서](reports/analysis.md) · [학습률·거리](reports/rates.csv) · [특징점](reports/features.csv) · [검토된 사건](reports/events.csv)

## 설치와 실행

Python 3.13.5와 requirements의 OpenCV·NumPy를 사용했다. 새 clone 루트에서 다음 명령을 실행한다. Linux/macOS에서는 source .venv/bin/activate로 바꾼다.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare.py
python main.py --video data/crossing.mp4 --target data/target.png --headless
python evaluate.py --manifest data/clips.csv --rates 0.001 0.01 0.1
python report.py --events local/events.csv
python evaluate.py --replay data/crossing.mp4 --start 145 --end 180
```

[OpenCV 공개 예제](https://github.com/opencv/opencv/tree/4.x/samples/data)의 vtest.avi와 box.png를 원 출처에서 내려받는다. 원본·파생 영상은 Git에서 제외했다. SHA-256은 각각 45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf와 1094629c1e2ebbc8a9ae2c9c63e18c1dff0f5f1481146e02f3b11a3d30feb20a다. 촬영 자료는 사용 권한이 있는 자료로 한정한다. 10fps, 25초씩 세 구간이며 마지막 45프레임은 사용하지 않는다.

실시간 GUI는 --headless를 빼거나 `python main.py --camera 0 --target data/target.png`로 연다. p는 정지·재개, s는 스냅샷, q는 종료다. 재생 모드는 공백 또는 n으로 한 장 전진한다. GUI·웹캠은 수동 확인 대상이다. output/overlay.mp4와 frames.csv에 현재 관측과 미관측 보존 ID를 분리했다. 첫 클립 250프레임의 처리 속도는 34.58fps로 측정됐다. I/O와 일시정지는 제외했다.

## 검증과 한계

7개 테스트는 ID 재사용 방지, 매칭, 재등장, 임계 경계, 무특징 입력과 중복 사건을 확인한다. 3개 클립×3개 학습률에서 궤적을 기록했다. 0.01의 첫 구간은 928개 박스 관측, 60px에서 ID 16개다. ORB 정면 865/865, 60° 302/865, 절반 가림 56/865다. ORB는 영상의 추적 ID를 배정하지 않는다.

local/sequence.jpg와 local/클립명-0.01.csv를 보며 local/events.csv의 0부터 시작하는 양끝 포함 프레임 범위, 물체 구분, 전후 ID, 최장 오배정·미관측 길이, 가림 프레임 수, 사건 수와 근거를 적는다. 50% 이상 가림은 구간을 끊고 notes에 명시한다. 오배정 5장과 미관측 10장마다 최초 도달 시 한 번 센다. 모든 칸을 채우고 reviewed를 yes로 바꾼 뒤 report.py를 다시 실행한다. 부족하면 data/clips.csv에 추가 영상과 정확한 길이를 등록한다. 같은 구간 반복은 인정하지 않는다. 단일·겹침·정지·조명 10/10/5/5건은 사람 관찰 대기, 현재 분모는 0이다. 합성 대조는 별도 표로 표시했다. Hungarian·Kalman 등 보너스는 미수행이다.
