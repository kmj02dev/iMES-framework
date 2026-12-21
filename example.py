class Client:
    """모델 학습과 추론을 수행하는 간단한 클라이언트입니다.

    Attributes:
        model_name: 사용할 모델 이름.
        is_trained: 학습 완료 여부.
    """

    def __init__(self, model_name: str = "default") -> None:
        """클라이언트를 초기화합니다.

        Args:
            model_name: 사용할 모델 이름. 기본값은 "default"입니다.
        """

    def train(
        self,
        inputs: list[list[float]],
        labels: list[int],
        *,
        epochs: int = 10,
        lr: float = 0.01,
    ) -> dict[str, float]:
        """주어진 데이터로 모델을 학습합니다.

        `inputs`와 `labels`의 길이는 같아야 합니다.

        Args:
            inputs: 학습 입력 데이터. 각 원소는 샘플 하나의 특성 벡터입니다.
            labels: 각 샘플의 정답 레이블.
            epochs: 학습 반복 횟수(1 이상). 기본값은 10입니다.
            lr: 학습률(0 초과). 기본값은 0.01입니다.

        Returns:
            학습 결과 지표. `"loss"`와 `"accuracy"` 키를 가집니다.

        Raises:
            ValueError: `inputs`와 `labels`의 길이가 다르거나,
                `epochs` 또는 `lr`이 범위를 벗어난 경우.

        Examples:
            >>> client = Client()
            >>> metrics = client.train([[0.1, 0.2], [0.3, 0.4]], [0, 1], epochs=5)
            >>> sorted(metrics)
            ['accuracy', 'loss']
        """

    def predict(
        self,
        inputs: list[list[float]],
        *,
        threshold: float = 0.5,
    ) -> list[int]:
        """학습된 모델로 입력 데이터의 레이블을 추론합니다.

        Args:
            inputs: 추론할 입력 데이터.
            threshold: 양성(1)으로 판단하는 확률 기준(0.0 이상 1.0 이하).
                기본값은 0.5입니다.

        Returns:
            샘플마다 하나씩 담긴 예측 레이블 목록.

        Raises:
            RuntimeError: `train`을 호출하기 전에 추론하려는 경우.
            ValueError: `threshold`가 범위를 벗어난 경우.

        Examples:
            >>> client.predict([[0.3, 0.4]])
            [1]
        """
 
# 1. 클라이언트 생성
client = Client(model_name="simple-classifier")

# 2. 학습
train_inputs = [[0.1, 0.2], [0.3, 0.4], [0.8, 0.9], [0.7, 0.6]]
train_labels = [0, 0, 1, 1]

metrics = client.train(train_inputs, train_labels, epochs=20, lr=0.05)
print(f"loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.2%}")

# 3. 추론
preds = client.predict([[0.2, 0.3], [0.9, 0.8]])
print(preds)  # 예: [0, 1]
