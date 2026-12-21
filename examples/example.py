"""Client, FLClient, RLAgent, LLMAgent 사용 예시입니다.

각 클래스는 `client.py`에 정의되어 있다고 가정합니다.
"""

from client import Client, FLClient, LLMAgent, RLAgent


# ── 1. Client: 기본 학습과 추론 ──────────────────────────────

def example_client() -> None:
    client = Client(model_name="simple-classifier")

    inputs = [[0.1, 0.2], [0.3, 0.4], [0.8, 0.9], [0.7, 0.6]]
    labels = [0, 0, 1, 1]

    metrics = client.train(inputs, labels, epochs=20, lr=0.05)
    print(f"[Client] loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.2%}")

    preds = client.predict([[0.2, 0.3], [0.9, 0.8]])
    print(f"[Client] 예측: {preds}")


# ── 2. FLClient: 서버 없이 연합학습 라운드 흉내 내기 ─────────

def fed_avg(results: list[tuple[list[float], int, dict[str, float]]]) -> list[float]:
    """클라이언트 결과를 샘플 수로 가중 평균합니다(FedAvg)."""
    total = sum(num_samples for _, num_samples, _ in results)
    dim = len(results[0][0])
    return [
        sum(params[i] * num_samples for params, num_samples, _ in results) / total
        for i in range(dim)
    ]


def example_fl_client() -> None:
    # 클라이언트마다 각자의 로컬 데이터를 가집니다.
    clients = {
        FLClient(client_id="hospital-01"): ([[0.1, 0.2], [0.3, 0.4]], [0, 0]),
        FLClient(client_id="hospital-02"): ([[0.8, 0.9], [0.7, 0.6], [0.9, 0.7]], [1, 1, 1]),
    }

    global_params = next(iter(clients)).get_parameters()

    for round_num in range(1, 4):
        results = [
            fl_client.fit(global_params, inputs, labels, local_epochs=2)
            for fl_client, (inputs, labels) in clients.items()
        ]
        global_params = fed_avg(results)

        # 갱신된 전역 모델을 각 클라이언트 데이터로 평가합니다.
        for fl_client, (inputs, labels) in clients.items():
            eval_metrics = fl_client.evaluate(global_params, inputs, labels)
            print(
                f"[FL] round {round_num} {fl_client.client_id}: "
                f"accuracy={eval_metrics['accuracy']:.2%}"
            )


# ── 3. RLAgent: 간단한 환경에서 에피소드 학습 ────────────────

class LineWorld:
    """0~4 칸짜리 직선 환경입니다. 오른쪽 끝(4)에 닿으면 보상 1을 받습니다.

    행동 0은 왼쪽, 1은 오른쪽으로 한 칸 이동입니다.
    """

    def reset(self) -> list[float]:
        self.pos = 0
        return [float(self.pos)]

    def step(self, action: int) -> tuple[list[float], float, bool]:
        self.pos = max(0, min(4, self.pos + (1 if action == 1 else -1)))
        done = self.pos == 4
        return [float(self.pos)], (1.0 if done else 0.0), done


def example_rl_agent() -> None:
    env = LineWorld()
    agent = RLAgent(n_actions=2, epsilon=0.2, gamma=0.9)

    for episode in range(1, 51):
        obs = env.reset()
        total_reward = 0.0

        for _ in range(20):  # 에피소드당 최대 20스텝
            action = agent.act(obs)
            next_obs, reward, done = env.step(action)
            agent.learn(obs, action, reward, next_obs, done)

            obs = next_obs
            total_reward += reward
            if done:
                break

        if episode % 10 == 0:
            print(f"[RL] episode {episode}: total_reward={total_reward}")

    # 학습 후에는 탐색을 끄고 가장 좋은 행동만 고릅니다.
    print(f"[RL] 0번 칸에서 고른 행동: {agent.act([0.0], explore=False)}")


# ── 4. LLMAgent: 도구 호출과 미세조정 ────────────────────────

def get_weather(city: str) -> str:
    """도시 이름을 받아 현재 날씨를 반환합니다."""
    return f"{city}: 맑음, 3°C"


def example_llm_agent() -> None:
    agent = LLMAgent(
        "small-llm",
        system_prompt="당신은 간결하게 답하는 한국어 비서입니다.",
        tools=[get_weather],
        max_steps=3,
    )

    try:
        answer = agent.run("서울 날씨 알려줘")
        print(f"[LLM] {answer}")
    except RuntimeError as e:
        print(f"[LLM] 답변 실패: {e}")

    metrics = agent.fine_tune(
        [
            {"prompt": "인사해줘", "response": "안녕하세요!"},
            {"prompt": "고마워", "response": "천만에요."},
        ],
        epochs=2,
    )
    print(f"[LLM] fine-tune loss={metrics['loss']:.4f}")


if __name__ == "__main__":
    example_client()
    example_fl_client()
    example_rl_agent()
    example_llm_agent()
