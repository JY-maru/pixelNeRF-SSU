# pixel-NeRF를 활용한 차량 이미지 증강 및 모델 최적화

> Research on 3D Reconstruction and View Synthesis in Google Colab

[](https://colab.research.google.com/github/JY-maru/pixelNeRF-SSU/blob/main/infer.ipynb)

본 프로젝트는 Pixel-NeRF (Yu et al., 2021) 아키텍처를 기반으로, 제한된 컴퓨팅 환경인 Google Colab 내에서 다중 뷰 피처 병합 전략과 3D 공간 기하학 분석을 통한 데이터 파이프라인 최적화를 수행한 모델 고도화 프로젝트입니다.

기존 모델이 요구하는 방대한 연산량과 렌더링 병목을 수학적 기법과 구조 개선으로 해결하였으며, 자율주행 및 CV 분야의 차량 데이터 증강 파이프라인으로 실제 활용될 수 있도록 객체 복원 디테일과 학습 효율을 높이고자 했습니다.

<br>

## Demo Results

<p align="center">
<img src="https://raw.githubusercontent.com/JY-maru/pixelNeRF-SSU/main/images/rendering_demo.gif" alt="Demo Results" width="800">
</p>

<br>

-----

## Context & Optimization Strategy

본 프로젝트의 핵심 목표는 자율주행 및 컴퓨터 비전 모델의 학습 데이터 확보를 위한 고품질 차량 데이터 증강입니다. 현실 세계에서 차량의 모든 각도 데이터를 수집하는 것은 막대한 비용이 소요되므로, 소수의 차량 이미지(3~4 views)만으로 3D 형상을 복원하고 새로운 시점의 이미지를 생성하는 것을 목표로 합니다. 제한된 클라우드 자원(Google Colab)에서 학습하기 위해 배치 크기와 MLP 규모를 줄여야 했고, 그 과정에서 관찰된 문제와 이에 대응해 수정한 구조를 아래에 정리합니다.

> **참고**: 아래 PSNR 수치는 단일 학습 run의 관찰값이며, 각 변경을 개별로 끄고 비교한 ablation은 수행하지 않았습니다. 따라서 "해당 변경이 원인이다"가 아니라 "해당 변경을 포함한 구성에서 이런 결과가 관찰되었다"로 읽어 주세요.

### 1.  Early Fusion with Variance + Feature Re-injection : 피처 활용도 개선
- **관찰된 문제** : 원본 pixelNeRF는 소스 뷰별 피처를 MLP에서 개별 처리한 뒤 중간 층에서 평균 풀링으로 합칩니다. Colab 제약으로 MLP 블록 수와 배치를 줄인 설정에서는 학습 초반(5만 스텝 시점) PSNR이 13.65에 머물렀고, 차량 경계가 흐려져 배경과의 구분이 모호했습니다. 원인은 검증하지 않았으나, 입력 피처가 깊은 층과 색상 출력부까지 충분히 전달되지 않는 것을 가설로 삼았습니다.
- **변경 (코드: `models/nerf.py`)** :
  1. *Early Fusion* : 뷰별 피처를 MLP 입력 이전에 View Attention 가중 평균(mean)과 가중 분산(variance)으로 합쳐 `[mean, var]`를 입력으로 사용합니다. (뷰 attention 점수는 학습되며, 분산은 별도의 가중치 규칙이 아니라 MLP가 활용할 수 있는 추가 입력 채널입니다.)
  2. *Feature Re-injection* : 합쳐진 `[mean, var]` 피처를 입력층 외에 MLP 중간 블록과 RGB head 입력에도 한 번씩 다시 연결(concat)합니다. 여기서 재주입되는 것은 소스 이미지에서 샘플링한 이미지 피처(원본 RGB 3채널 + FPN 피처)이며, 네트워크가 출력하는 밀도($\sigma$)나 RGB를 입력으로 되돌리는 것이 아닙니다.
- **분산의 의도와 한계** : 여러 뷰의 피처가 서로 일치하는 점(낮은 분산)은 표면일 가능성이 높고, 불일치하는 점(높은 분산)은 허공이거나 가려진 점일 수 있다는 multi-view 일치도(photo-consistency) 단서를 MLP에 제공하려는 목적입니다. 다만 분산만으로 "허공"과 "가림"을 구분할 수는 없습니다. 예를 들어 흰 배경(ShapeNet 렌더)에서는 허공 샘플도 모든 뷰에서 비슷한 피처를 가져 분산이 낮고, 자기 가림이 있는 표면 점은 분산이 높습니다. 따라서 분산은 확정적 규칙이 아니라 학습이 참고하는 보조 신호입니다.
- **관찰된 결과** : 위 변경을 적용한 구성에서 5만 스텝 시점 PSNR이 13.65 → 18.61로 올랐습니다(변경 간 개별 기여도는 분리하지 못함).

### 2.  Feature Pyramid Network(FPN) : 멀티스케일 피처 활용
- **관찰된 문제** : 단일 해상도 피처 사용 시 렌더링이 흑백으로 나오는 현상이 지속되었고, 차량 문·바퀴·사이드미러 같은 세부 형상이 흐려졌습니다. (원인 가설: RGB 색상 정보가 색상 출력부에 충분히 전달되지 않음. 코드 버그 가능성은 별도로 배제하지 않았습니다.)
- **변경 (코드: `models/encoder.py`, `models/pixelnerf.py`)** : ResNet 위에 FPN을 붙여 4개 스케일의 피처(각 64채널)와 원본 RGB(3채널)를 얻고, 투영된 위치에서 각 스케일 피처를 샘플링해 채널 방향으로 이어 붙여(259채널) Coarse/Fine MLP 입력으로 사용합니다. 위 1번의 재주입과 결합되어 원본 RGB와 멀티스케일 피처가 RGB head까지 직접 전달됩니다.
- **관찰된 결과** : 이 구성에서 학습 초기의 흑백 현상이 사라졌고 최종 21.16 PSNR을 기록했습니다. FPN 단독의 효과는 분리 검증하지 않았습니다. 
- **한계** : FPN은 입력 이미지에 없는 정보를 복원하지 않습니다. 128x128 입력에서 소실된 디테일은 FPN이 아니라 입력 해상도를 높인 256x256 결과(아래 Model Performance)에서 개선됩니다. FPN 도입으로 파라미터 수는 증가합니다.

| 구분 | Original Pixel-NeRF | Optimized Model (Ours) |
| :--- | :--- | :--- |
| Objective | General 3D Reconstruction | Vehicle Data Generation for CV |
| Input Views | 1 ~ 3 Views (Sparse) | 3~4 Views |
| Environment | Heavy Workstation | Google Colab (Resource Constrained) |
| Feature Fusion | 뷰별 MLP 처리 후 중간 층 Average Pooling | MLP 입력 전 Attention-weighted Mean + Variance (Early Fusion), 중간·RGB head 재주입, FPN 피처 |
| Data Control | All Angles | 고도각 필터링 (config의 `min/max_elevation`) |
<!-- TODO(작성자 확인): 실제 학습에 쓴 소스 뷰 수(config 기본값은 1)와 고도각 범위(config 기본값 5~85도)를 yaml 기준으로 확인해 표와 Model Performance 표를 일치시킬 것 -->

<br>

-----

## Project Structure

```text
pixelNeRF-SSU/
├── config/               # Model 파라미터 설정 파일 (.yaml)
├── data/                 # 데이터 로더 및 기하학적 필터링 로직
├── model/                # PixelNeRF, encoder, Early Fusion 모듈 소스 코드
├── utils/                # Projection, 렌더링 관련 유틸리티 함수
├── train.py              # 학습용 소스코드 
├── inference.py          # novel-view 생성 관련 추론용 소스코드 
└── fetch2local.sh        # 데이터 다운로드 스크립트
```

## Dataset Details

본 프로젝트는 3D 객체 인식 및 복원 분야의 표준 벤치마크인 ShapeNet Core V2 데이터셋을 기반으로 합니다. 자율주행 환경 시뮬레이션이라는 목적에 맞춰, Cars 카테고리를 선별하여 학습을 진행합니다.

  * Dataset Source: ShapeNet Core V2 (Cars Category)
  * Target Object: Vehicles
  * Data Format: 각 3D 객체에 대해 사전 렌더링된 다각도 RGB 이미지와 Camera Pose 정보

<br>

-----

## Model Architecture & Pipeline

제한된 환경에서 다중 뷰 정보를 효과적으로 처리하기 위해 모델 아키텍처를 FPN 기반 멀티스케일 피처와 multi-view 분산 단서를 활용하도록 수정했습니다. 전체 파이프라인은 아래의 순서로 진행됩니다.

### 1. Multi-Scale Feature Extraction (FPN)
기존 ResNet의 단일 레이어 특징맵만 사용할 경우 발생하는 정보 손실을 막기 위해 FPN을 도입했습니다.

<p align="center">
<img src="https://raw.githubusercontent.com/JY-maru/pixelNeRF-SSU/main/images/1-2.encoder(FPN).jpg" alt="FPN structure" width="800">
</p>

- 구조: ResNet Backbone을 통해 4가지 해상도의 특징맵과 원본 RGB를 추출합니다.
- 효과: 저해상도(큰 receptive field)와 고해상도 피처를 함께 사용해 전역 형상과 국소 디테일을 모두 참조할 수 있습니다. (입력 이미지에 없는 해상도 정보를 만들어 내지는 않습니다.)

### 2. World-to-Pixel Projection & Feature Fetching
타겟 뷰의 픽셀에 대응하는 3D 좌표를 소스 뷰로 투영하여 특징을 추출하는 과정입니다.

<p align="center">
<img src="https://raw.githubusercontent.com/JY-maru/pixelNeRF-SSU/main/images/1-1.world2source.jpg" alt="World to Source Projection" width="800">
</p>

- Target Ray 위의 3D 샘플 포인트들을 Source View의 2D 평면으로 투영합니다. 투영된 위치에서 FPN으로 추출한 Multi-scale Feature를 가져옵니다.

### 3. Early Fusion with Variance
여러 뷰에서 가져온 특징들을 MLP에 넣기 전에 View Attention 가중 평균과 가중 분산으로 합치고, 이 `[mean, var]` 피처를 MLP 중간 블록과 RGB head에도 다시 연결합니다.

<p align="center">
<img src="https://raw.githubusercontent.com/JY-maru/pixelNeRF-SSU/main/images/1-3.mean%2Bvar.jpg" alt="Mean and Variance Fusion" width="800">
</p>

분산은 여러 카메라가 동일한 색상 및 특징을 보고 있는가(multi-view 일치도)를 나타내는 보조 단서이며, 가중치를 직접 정하는 규칙이 아니라 MLP가 활용하도록 입력에 추가한 채널입니다. (stereo matching을 직접 수행하지는 않습니다.)
- Low Variance: 뷰 간 일치 → 물체 표면일 가능성이 높음 (단, 흰 배경 허공도 낮게 나올 수 있음).
- High Variance: 뷰 간 불일치 → 허공이거나 일부 뷰에서 가려진 점일 수 있음 (자기 가림이 있는 표면도 높게 나옴). 최종 판단은 MLP가 학습합니다.

### 4. Volume Rendering Pipeline
추출된 특징들은 Coarse/Fine MLP를 거쳐 밀도와 색상으로 변환되며, 이를 Volume Rendering 적분을 통해 최종 픽셀 색상으로 합성합니다.

<p align="center">
<img src="https://raw.githubusercontent.com/JY-maru/pixelNeRF-SSU/main/images/1-4.volume_rendering.jpg" alt="Volume Rendering Pipeline" width="800">
</p>

최종 픽셀의 색상은 광선 상의 모든 샘플 포인트의 기여도를 합산하여 계산됩니다.

$$
\hat{C} = \sum_{i} T_i \cdot (1 - e^{-\sigma_i \delta_i}) \cdot c_i
$$

- $T_i$ (도달 확률): 광선이 i번째 지점까지 장애물 없이 도달할 확률.
- $(1 - e^{-\sigma_i \delta_i})$ (불투명도): 해당 구간에서 입자가 존재하여 광선이 부딪힐 확률 (여기서 밀도 기호는 NeRF 학계 표준에 따라 $\sigma$를 사용합니다).
- $c_i$ (색상): 해당 지점의 RGB 색상.

### 5. Training Strategy (Coarse-to-Fine)
렌더링된 이미지는 Ground Truth 이미지와 비교되어 학습됩니다.

<p align="center">
<img src="https://raw.githubusercontent.com/JY-maru/pixelNeRF-SSU/main/images/1-5.pred_GT.jpg" alt="Training and Loss" width="800">
</p>

- Coarse Pass: 전체 영역을 균일하게 샘플링하여 대략적인 형상을 파악.
- Fine Pass: Coarse 단계에서 물체가 있을 확률이 높은 곳을 집중적으로 샘플링하여 디테일 보정.
- Loss: Coarse와 Fine 출력 모두에 대해 MSE Loss를 계산하여 최적화를 수행합니다.

<br>

-----

## Model Performance

본 모델은 제한된 클라우드 컴퓨팅 환경 내에서 위와 같은 파이프라인 최적화를 거쳐 30시간의 학습으로 아래와 같은 정량적 수치를 기록했습니다. 고도각 필터링과 FPN + Early Fusion 구성으로 128x128 해상도에서 평균 PSNR 21.30, 256x256 해상도에서 평균 PSNR 24.50 dB (SSIM 0.9649)를 기록했습니다. 해상도가 다른 두 PSNR은 직접 비교할 수 없으며(흰 배경 비중 등 평가 조건이 달라짐), 원본 pixelNeRF를 동일한 데이터·스텝·환경에서 학습한 베이스라인 수치는 아직 측정하지 않았습니다. 필터링된 데이터셋은 원 논문의 평가 조건과도 달라 논문 수치와 직접 비교하지 않습니다.

| Input Views | Resolution | Training Steps | Feature Fusion | PSNR (dB) | SSIM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 3~4 Views | 128x128 | 120,000 | Early Fusion + FPN | 21.30 | 0.9523 |
| 3~4 Views | 256x256 | 120,000 | Early Fusion + FPN | 24.50 | 0.9649 |

<br>

-----

## Getting Started

이 코드는 Google Colab 환경에 최적화되어 있습니다. 데이터 로드부터 학습까지 간편하게 실행 가능합니다.

### 1\. Data Loading

  - Google Drive 공유 폴더 활용

<!-- end list -->

1.  ShapeNet Cars Dataset 폴더에 접속합니다.
2.  자신의 드라이브에 추가한 뒤, 데이터 경로를 저장된 경로로 지정하여 사용하면 됩니다. 필터링이 자동으로 적용됩니다.

### 2\. Training

최초 실행 시 기하학적 필터링을 위한 캐시 생성으로 인해 시작에 약 5에서 10분이 소요될 수 있습니다.

> Argv Guide

  - config/default\_config.yaml 파일에서 주요 학습 파라미터를 수정할 수 있습니다.
  - \-- resume : 설정한 가중치부터 학습 재개
  - \-- config: 지정한 config파일로 학습

<!-- end list -->

```bash
 python train.py --config config/default_config.yaml
```

### 3\. Inference (Video Generation)

> Argv Guide

  - \--mode : views 또는 video
  - \--size: 모델 해상도 지정
  - \--num\_frames: 생성 이미지 수

<!-- end list -->

```bash
!python -u inference.py --input_folder <INPUT_ROOT> \
                        --mode video \					
                        --output_dir ./outputs \
                        --size 256 \
                        --num_frames 120 \
                        --obj_id <selected_obj_id> \
                        --n_fine 256
```

<br>

-----

## Acknowledgement & Citation

This project builds upon the official implementation of [PixelNeRF](https://github.com/sxyu/pixel-nerf). We optimized it for constrained environments by introducing FPN encoders, Variance-based Early Fusion, and Geometric data pruning.

If you use this code for your research, please cite the original Pixel-NeRF paper:

```bibtex
@inproceedings{yu2021pixelnerf,
  title={pixelNeRF: Neural Radiance Fields from One or Few Images},
  author={Yu, Alex and Ye, Vickie and Tancik, Matthew and Kanazawa, Angjoo},
  booktitle={CVPR},
  year={2021}
}
```

> License
> This project is released under the MIT License.
