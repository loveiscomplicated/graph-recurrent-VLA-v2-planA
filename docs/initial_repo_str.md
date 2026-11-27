VLA/
├── configs/          # 모델 및 실험 설정
├── src/
│   ├── perception/   # Detection, Tracking, Graph 생성
│   ├── models/       # GNN, Transformer, GRU, Mamba 등
│   ├── policies/     # 행동 결정 및 상태 관리
│   ├── datasets/     # 데이터 로딩 및 전처리
│   ├── training/     # 학습 루프 및 Loss
│   ├── evaluation/   # Rollout 및 성능 평가
│   ├── envs/         # 시뮬레이션 환경
│   ├── robots/       # 실제 로봇 인터페이스
│   └── utils/        # 공통 함수
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── deploy.py
├── tests/
├── data/
├── checkpoints/
├── outputs/
├── README.md
├── pyproject.toml
└── .gitignore



VLA/
├── src/
│   ├── training/
│   │   ├── trainer.py       # Trainer 클래스
│   │   └── losses.py
│   ├── evaluation/
│   │   ├── evaluator.py     # Evaluator 클래스
│   │   ├── rollout.py       # Episode 실행
│   │   └── metrics.py       # 성공률, 추론 속도 등
│   ├── models/
│   ├── policies/
│   └── envs/
└── scripts/
    ├── train.py
    └── evaluate.py