# reCAPTCHA 이미지 인식 보안 개선을 위한 적대적 공격

2023년 경산과학고등학교(GSSH) 과학탐사 활동으로 진행한 프로젝트입니다.

## 개요

reCAPTCHA v2의 이미지 문제는 사람은 쉽게 풀지만 봇은 풀기 어렵다는 전제 위에서 동작하는데 이미지 분류 모델이 발전하면서 이 전제가 점점 성립하기 어려워지고 있습니다. 이 프로젝트에서는 적대적 공격(adversarial attack)을 reCAPTCHA 이미지 보안에 활용할 수 있는지 실험했습니다. 이미지에 사람 눈에는 거의 보이지 않는 섭동(perturbation)을 더해 분류 모델만 이미지를 잘못 인식하도록 만드는 공격입니다.

기준선으로 FGSM을 구현하고 반복형 공격인 PGD에 모멘텀을 더한 **MiPGD**와, 여기에 기울기 제곱 항을 곱한 **MiPGDGradS**를 직접 설계해 비교했습니다.

## 구현한 방법

| 노트북 | 방법 | 섭동 갱신 방식 |
|---|---|---|
| `01_fgsm.ipynb` | FGSM (기준선) | 기울기 부호 방향으로 한 번 이동 |
| `02_mipgd.ipynb` | MiPGD | 기울기 부호를 모멘텀으로 누적하며 반복 |
| `03_mipgd_grads.ipynb` | MiPGDGradS | MiPGD의 누적 항에 기울기 제곱을 곱함 |

**FGSM**

$$x_{adv} = \mathrm{clip}_{[-1, 1]}\big(x + \varepsilon \cdot \mathrm{sign}(\nabla_x L)\big)$$

**MiPGD** (반복 $T$회)

$$v \leftarrow \beta v + (1-\beta)\ \varepsilon\ \mathrm{sign}(\nabla_x L), \quad v \leftarrow \mathrm{clip}_{[-\varepsilon, \varepsilon]}(v), \quad x \leftarrow x + \alpha\ \mathrm{sign}(v)$$

**MiPGDGradS**

$$v \leftarrow \beta v + (1-\beta)\ \varepsilon\ \mathrm{sign}(\nabla_x L)\odot(\nabla_x L)^2$$

나머지 단계는 MiPGD와 같습니다.

## 실험 설정

- **대상 모델**: ImageNet으로 사전학습된 MobileNetV2 (TensorFlow/Keras, 가중치 고정)
- **전처리**: 224×224로 크기 조정 후 MobileNetV2 전처리 적용 (픽셀 범위 [-1, 1])
- **손실 함수**: 원본 이미지에 대해 모델이 예측한 클래스를 정답으로 둔 categorical cross-entropy. 이 손실을 키우는 방향으로 섭동을 만듭니다(비표적 공격).
- **하이퍼파라미터**

| 방법 | ε | 반복 횟수 $T$ | 감쇠 계수 β | 스텝 크기 α |
|---|---|---|---|---|
| FGSM | 0, 0.01, 0.05, 0.1, 0.15, 0.2 | 1 | - | - |
| MiPGD | 1e-6, 1e-5, 1e-3, 0.1 | 10 | 0.9 | 0.01 |
| MiPGDGradS | 1e-6, 1e-5, 1e-3, 0.1 | 10 | 0.9 | 0.01 |

각 노트북은 ε마다 생성된 섭동과 공격 이미지를 시각화하고 공격 이미지에 대한 MobileNetV2의 예측 클래스와 신뢰도를 출력합니다.

## 데이터셋

`dataset/Google_Recaptcha_V2_Images_Dataset`에는 reCAPTCHA v2에서 수집된 이미지가 들어 있습니다. Mike Mazurov가 2022년에 공개한 Google Recaptcha Image Dataset(CC0 1.0)과 같은 구성입니다.

| 카테고리 | 이미지 수 | 카테고리 | 이미지 수 |
|---|---|---|---|
| Car | 3,558 | Palm | 911 |
| Other | 1,340 | Traffic Light | 791 |
| Crosswalk | 1,240 | Bicycle | 780 |
| Bus | 1,209 | Bridge | 533 |
| Hydrant | 952 | Stair | 211 |
| Chimney | 124 | Motorcycle | 81 |

`labels` 폴더에는 Chimney, Crosswalk, Stair 세 카테고리에 대한 YOLO 형식 바운딩 박스 라벨이 들어 있습니다.

## 실행 방법

1. Google Colab에서 노트북을 엽니다.
2. 노트북은 Google Drive를 마운트한 뒤 공유 드라이브의 `test.jpg` 한 장을 입력으로 사용합니다. `#Call Data` 셀의 경로를 `dataset` 폴더 안의 원하는 이미지로 바꿔서 실행하세요.
3. 위에서부터 차례로 셀을 실행합니다. TensorFlow, NumPy, Matplotlib, Pillow, tqdm이 필요하며(`requirements.txt`) Colab에는 기본으로 설치되어 있습니다.

## 폴더 구조

```
.
├── dataset/
│   └── Google_Recaptcha_V2_Images_Dataset/
│       ├── images/        # 카테고리별 이미지 (12개 카테고리)
│       └── labels/        # Chimney, Crosswalk, Stair 바운딩 박스 라벨
├── 01_fgsm.ipynb          # FGSM
├── 02_mipgd.ipynb         # MiPGD
├── 03_mipgd_grads.ipynb   # MiPGDGradS
└── requirements.txt
```
