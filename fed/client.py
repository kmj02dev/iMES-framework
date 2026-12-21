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

class FLClient(Client):
    """연합학습(Federated Learning)에 참여하는 클라이언트입니다.

    서버에서 받은 전역 파라미터로 로컬 데이터를 학습한 뒤,
    갱신된 파라미터를 서버로 돌려줍니다. 원본 데이터는 외부로 보내지 않습니다.

    Attributes:
        client_id: 서버가 클라이언트를 구분하는 고유 ID.
        model_name: 사용할 모델 이름.
        is_trained: 로컬 학습을 한 번 이상 마쳤는지 여부.
    """

    def __init__(self, client_id: str, model_name: str = "default") -> None:
        """연합학습 클라이언트를 초기화합니다.

        Args:
            client_id: 클라이언트 고유 ID. 빈 문자열은 허용하지 않습니다.
            model_name: 사용할 모델 이름. 기본값은 "default"입니다.

        Raises:
            ValueError: `client_id`가 빈 문자열인 경우.
        """

    def get_parameters(self) -> list[float]:
        """현재 로컬 모델의 파라미터를 반환합니다.

        Returns:
            모델 파라미터 목록.
        """

    def set_parameters(self, parameters: list[float]) -> None:
        """서버에서 받은 파라미터로 로컬 모델을 덮어씁니다.

        Args:
            parameters: 적용할 모델 파라미터.

        Raises:
            ValueError: `parameters`의 길이가 모델 구조와 맞지 않는 경우.
        """

    def fit(
        self,
        global_parameters: list[float],
        inputs: list[list[float]],
        labels: list[int],
        *,
        local_epochs: int = 1,
        lr: float = 0.01,
    ) -> tuple[list[float], int, dict[str, float]]:
        """전역 파라미터를 받아 로컬 데이터로 한 라운드를 학습합니다.

        Args:
            global_parameters: 서버가 보낸 전역 모델 파라미터.
            inputs: 로컬 학습 입력 데이터.
            labels: 각 샘플의 정답 레이블.
            local_epochs: 로컬 학습 반복 횟수(1 이상). 기본값은 1입니다.
            lr: 학습률(0 초과). 기본값은 0.01입니다.

        Returns:
            `(갱신된 파라미터, 학습에 쓴 샘플 수, 학습 지표)` 튜플.
            샘플 수는 서버가 가중 평균(FedAvg)을 낼 때 씁니다.

        Raises:
            ValueError: `inputs`와 `labels`의 길이가 다르거나,
                `local_epochs` 또는 `lr`이 범위를 벗어난 경우.

        Examples:
            >>> fl_client = FLClient(client_id="hospital-01")
            >>> params = fl_client.get_parameters()
            >>> new_params, num_samples, metrics = fl_client.fit(
            ...     params, [[0.1, 0.2], [0.3, 0.4]], [0, 1]
            ... )
            >>> num_samples
            2
        """

    def evaluate(
        self,
        parameters: list[float],
        inputs: list[list[float]],
        labels: list[int],
    ) -> dict[str, float]:
        """주어진 파라미터로 로컬 검증 데이터를 평가합니다.

        로컬 모델의 파라미터는 바꾸지 않습니다.

        Args:
            parameters: 평가할 모델 파라미터.
            inputs: 검증 입력 데이터.
            labels: 각 샘플의 정답 레이블.

        Returns:
            평가 지표. `"loss"`와 `"accuracy"` 키를 가집니다.

        Raises:
            ValueError: `inputs`와 `labels`의 길이가 다른 경우.
        """


class RLClient(Client):
    """환경과 상호작용하며 보상으로 학습하는 간단한 강화학습 에이전트입니다.

    Attributes:
        n_actions: 선택할 수 있는 행동의 개수.
        epsilon: 무작위 탐색 확률.
        gamma: 미래 보상 할인율.
    """

    def __init__(
        self,
        n_actions: int,
        *,
        epsilon: float = 0.1,
        gamma: float = 0.99,
    ) -> None:
        """에이전트를 초기화합니다.

        Args:
            n_actions: 행동의 개수(1 이상).
            epsilon: 무작위 탐색 확률(0.0 이상 1.0 이하). 기본값은 0.1입니다.
            gamma: 할인율(0.0 이상 1.0 이하). 기본값은 0.99입니다.

        Raises:
            ValueError: 인자가 범위를 벗어난 경우.
        """

    def act(self, observation: list[float], *, explore: bool = True) -> int:
        """현재 관측값을 보고 수행할 행동을 고릅니다.

        Args:
            observation: 환경에서 받은 현재 상태.
            explore: `True`면 `epsilon` 확률로 무작위 행동을 고릅니다.
                평가할 때는 `False`로 두어 가장 좋은 행동만 고릅니다.
                기본값은 `True`입니다.

        Returns:
            선택한 행동의 인덱스(0 이상 `n_actions` 미만).

        Examples:
            >>> agent = RLAgent(n_actions=4)
            >>> action = agent.act([0.0, 1.0], explore=False)
            >>> 0 <= action < 4
            True
        """

    def learn(
        self,
        observation: list[float],
        action: int,
        reward: float,
        next_observation: list[float],
        done: bool,
    ) -> dict[str, float]:
        """한 번의 상호작용 결과로 정책을 갱신합니다.

        Args:
            observation: 행동하기 전의 상태.
            action: 수행한 행동의 인덱스.
            reward: 행동으로 받은 보상.
            next_observation: 행동한 뒤의 상태.
            done: 에피소드가 끝났는지 여부.

        Returns:
            학습 지표. `"loss"` 키를 가집니다.

        Raises:
            ValueError: `action`이 0 이상 `n_actions` 미만이 아닌 경우.

        Examples:
            >>> agent = RLAgent(n_actions=4)
            >>> metrics = agent.learn([0.0, 1.0], 2, 1.0, [0.5, 1.0], False)
            >>> "loss" in metrics
            True
        """


class LLMClient(Client):
    """언어 모델로 작업을 수행하고, 필요하면 도구를 호출하는 에이전트입니다.

    Attributes:
        model_name: 사용할 언어 모델 이름.
        system_prompt: 모든 요청에 앞서 모델에 주는 지시문.
        tools: 에이전트가 호출할 수 있는 함수 목록.
        max_steps: 답을 내기까지 허용하는 최대 추론·도구 호출 횟수.
    """

    def __init__(
        self,
        model_name: str,
        *,
        system_prompt: str = "",
        tools: list[Callable[..., str]] | None = None,
        max_steps: int = 5,
    ) -> None:
        """LLM 에이전트를 초기화합니다.

        Args:
            model_name: 사용할 언어 모델 이름. 빈 문자열은 허용하지 않습니다.
            system_prompt: 모델에 줄 기본 지시문. 기본값은 빈 문자열입니다.
            tools: 호출할 수 있는 함수 목록. 각 함수의 docstring이 모델에
                도구 설명으로 전달됩니다. 기본값은 `None`(도구 없음)입니다.
            max_steps: 최대 단계 수(1 이상). 기본값은 5입니다.

        Raises:
            ValueError: `model_name`이 빈 문자열이거나 `max_steps`가 1 미만인 경우.
        """

    def run(self, task: str, *, temperature: float = 0.0) -> str:
        """주어진 작업을 수행하고 최종 답변을 반환합니다.

        모델이 도구가 필요하다고 판단하면 도구를 호출하고, 그 결과를 다시
        모델에 넣는 과정을 `max_steps`번까지 반복합니다.

        Args:
            task: 수행할 작업 설명. 빈 문자열은 허용하지 않습니다.
            temperature: 생성 무작위성(0.0 이상 2.0 이하). 기본값은 0.0입니다.

        Returns:
            모델의 최종 답변.

        Raises:
            ValueError: `task`가 빈 문자열이거나 `temperature`가 범위를 벗어난 경우.
            RuntimeError: `max_steps` 안에 최종 답변을 내지 못한 경우.

        Examples:
            >>> agent = LLMAgent("small-llm")
            >>> answer = agent.run("1 더하기 1은?")
            >>> isinstance(answer, str)
            True
        """

    def fine_tune(
        self,
        examples: list[dict[str, str]],
        *,
        epochs: int = 3,
        lr: float = 1e-5,
    ) -> dict[str, float]:
        """예시 대화로 모델을 미세조정합니다.

        Args:
            examples: 학습 예시 목록. 각 원소는 `"prompt"`와 `"response"`
                키를 가진 딕셔너리입니다.
            epochs: 학습 반복 횟수(1 이상). 기본값은 3입니다.
            lr: 학습률(0 초과). 기본값은 1e-5입니다.

        Returns:
            학습 지표. `"loss"` 키를 가집니다.

        Raises:
            ValueError: `examples`가 비어 있거나, 필요한 키가 없거나,
                `epochs` 또는 `lr`이 범위를 벗어난 경우.

        Examples:
            >>> agent = LLMAgent("small-llm")
            >>> metrics = agent.fine_tune([{"prompt": "안녕", "response": "안녕하세요!"}])
            >>> "loss" in metrics
            True
        """
    
