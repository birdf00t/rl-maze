import random

# ── 맵 설정 ──────────────────────────────────────────
# 0 = 빈 칸, 1 = 벽, 'S' = 시작, 'G' = 목표
GRID = [
    [0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 'G', 0],
    [0, 1, 0, 1, 0],
    ['S', 0, 0, 0, 0],
]

ROWS = len(GRID)
COLS = len(GRID[0])

# 시작/목표 좌표 자동 탐색
START = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == 'S')
GOAL  = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == 'G')

# 행동: 0=위, 1=아래, 2=왼쪽, 3=오른쪽
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ['위', '아래', '왼쪽', '오른쪽']


# ── 환경 함수들 ───────────────────────────────────────
def is_valid(r, c):
    """해당 좌표가 이동 가능한 칸인지 확인"""
    if r < 0 or r >= ROWS or c < 0 or c >= COLS:
        return False          # 맵 밖
    if GRID[r][c] == 1:
        return False          # 벽
    return True


def step(state, action):
    """
    현재 state에서 action을 취했을 때 결과 반환
    반환값: (next_state, reward, done)
    """
    r, c = state
    dr, dc = ACTIONS[action]
    nr, nc = r + dr, c + dc

    # 벽이나 맵 밖이면 제자리
    if not is_valid(nr, nc):
        nr, nc = r, c

    next_state = (nr, nc)

    # 보상 설계
    if next_state == GOAL:
        reward = +10     # 목표 도달
        done = True
    else:
        reward = -1      # 매 스텝마다 -1 (빨리 가도록 유도)
        done = False

    return next_state, reward, done


def reset():
    """에피소드 초기화 → 시작 위치 반환"""
    return START


def render(state, episode=None, step_num=None):
    """현재 상태를 텍스트로 출력"""
    if episode is not None:
        print(f"\n[Episode {episode}  Step {step_num}]")

    for r in range(ROWS):
        row_str = ''
        for c in range(COLS):
            if (r, c) == state:
                row_str += ' A '    # Agent
            elif GRID[r][c] == 1:
                row_str += ' # '    # 벽
            elif GRID[r][c] == 'G':
                row_str += ' G '    # 목표
            elif GRID[r][c] == 'S':
                row_str += ' S '    # 시작
            else:
                row_str += ' . '
        print(row_str)


# ── Q-Learning 설정 ───────────────────────────────────
alpha = 0.1      # 학습률: 새 정보를 얼마나 반영할지
gamma = 0.9      # 감가율: 미래 보상을 얼마나 중요하게 볼지
epsilon = 1.0    # 탐험률: 처음엔 100% 랜덤으로 탐험
epsilon_min = 0.01
epsilon_decay = 0.995

# Q 테이블: 모든 (state, action) 쌍의 Q값을 0으로 초기화
# Q[(row, col)][action] = Q값
Q = {}
for r in range(ROWS):
    for c in range(COLS):
        Q[(r, c)] = [0.0, 0.0, 0.0, 0.0]  # [위, 아래, 왼쪽, 오른쪽]


# ── epsilon-greedy 행동 선택 ──────────────────────────
def choose_action(state):
    """
    epsilon 확률로 랜덤 행동(탐험),
    1-epsilon 확률로 Q값 최대 행동(활용)
    """
    if random.random() < epsilon:
        return random.randint(0, 3)         # 탐험
    else:
        return Q[state].index(max(Q[state]))  # 활용


# ── 학습 루프 ─────────────────────────────────────────
EPISODES = 500
success_count = 0

print("=== Q-Learning 학습 시작 ===\n")

for episode in range(1, EPISODES + 1):
    state = reset()
    total_reward = 0

    for t in range(200):   # 한 에피소드 최대 200스텝
        action = choose_action(state)
        next_state, reward, done = step(state, action)

        # ── Q값 업데이트 (핵심!) ──────────────────────
        old_q = Q[state][action]
        target = reward + gamma * max(Q[next_state])
        Q[state][action] = old_q + alpha * (target - old_q)
        # 즉, Q += alpha * (TD Error)

        state = next_state
        total_reward += reward

        if done:
            success_count += 1
            break

    # epsilon 감소 (탐험 → 활용으로 점진적 전환)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # 100 에피소드마다 중간 결과 출력
    if episode % 100 == 0:
        print(f"Episode {episode:4d} | "
              f"epsilon: {epsilon:.3f} | "
              f"최근 성공률: {success_count}%")
        success_count = 0


# ── 학습 완료 후 최적 경로 시각화 ────────────────────
print("\n=== 학습 완료! 최적 경로 시뮬레이션 ===")
state = reset()
render(state, episode='완료', step_num=0)

for t in range(1, 30):
    action = Q[state].index(max(Q[state]))   # 항상 최선 행동
    next_state, reward, done = step(state, action)
    print(f"\n  → {ACTION_NAMES[action]} (reward: {reward})")
    state = next_state
    render(state, episode='완료', step_num=t)

    if done:
        print("\n목표 도달!")
        break