import random
import math
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

# ── CartPole 환경 ─────────────────────────────────────
GRAVITY = 9.8
CART_MASS = 1.0
POLE_MASS = 0.1
POLE_HALF_LEN = 0.5
FORCE_MAG = 10.0
DT = 0.02

ANGLE_LIMIT = 12 * math.pi / 180
POS_LIMIT = 2.4

ACTION_NAMES = ['왼쪽', '오른쪽']

def reset():
    return [random.uniform(-0.05, 0.05) for _ in range(4)]

def step(state, action):
    x, x_dot, theta, theta_dot = state
    force = FORCE_MAG if action == 1 else -FORCE_MAG

    total_mass = CART_MASS + POLE_MASS
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)

    temp = (force + POLE_MASS * POLE_HALF_LEN * theta_dot**2 * sin_theta) / total_mass
    theta_acc = (GRAVITY * sin_theta - cos_theta * temp) / \
                (POLE_HALF_LEN * (4/3 - POLE_MASS * cos_theta**2 / total_mass))
    x_acc = temp - POLE_MASS * POLE_HALF_LEN * theta_acc * cos_theta / total_mass

    x         = x + DT * x_dot
    x_dot     = x_dot + DT * x_acc
    theta     = theta + DT * theta_dot
    theta_dot = theta_dot + DT * theta_acc

    next_state = [x, x_dot, theta, theta_dot]
    done = (abs(x) > POS_LIMIT or abs(theta) > ANGLE_LIMIT)
    reward = 0.0 if done else 1.0

    return next_state, reward, done

def state_to_tensor(state):
    return torch.FloatTensor(state).unsqueeze(0)


# ── ① 신경망 ─────────────────────────────────────────
class DQNNetwork(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, output_size=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.net(x)


# ── ② Replay Buffer ───────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(states),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_states),
            torch.FloatTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


# ── ③ DQN 에이전트 ────────────────────────────────────
class DQNAgent:
    def __init__(self):
        self.policy_net = DQNNetwork()
        self.target_net = DQNNetwork()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.0005)
        self.buffer = ReplayBuffer()

        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.998
        self.gamma = 0.95
        self.batch_size = 64
        self.target_update_freq = 50
        self.step_count = 0

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 1)
        with torch.no_grad():
            return self.policy_net(state_to_tensor(state)).argmax().item()

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())


# ── ④ 학습 루프 ───────────────────────────────────────
def train():
    agent = DQNAgent()
    EPISODES = 1000
    recent_rewards = deque(maxlen=100)

    print("=== DQN CartPole 학습 시작 ===\n")

    for episode in range(1, EPISODES + 1):
        state = reset()
        total_reward = 0

        for t in range(500):
            action = agent.choose_action(state)
            next_state, reward, done = step(state, action)

            agent.buffer.push(list(state), action, reward, list(next_state), float(done))
            agent.learn()

            state = next_state
            total_reward += 1

            if done:
                break

        recent_rewards.append(total_reward)

        if episode % 100 == 0:
            avg = sum(recent_rewards) / len(recent_rewards)
            print(f"Episode {episode:5d} | epsilon: {agent.epsilon:.3f} | "
                  f"버퍼: {len(agent.buffer):6d} | 평균 생존: {avg:.1f}스텝")

    return agent


# ── ⑤ 시뮬레이션 ─────────────────────────────────────
def simulate(agent):
    print("\n=== 학습 완료! 시뮬레이션 ===")
    state = reset()
    total = 0

    for t in range(500):
        with torch.no_grad():
            action = agent.policy_net(state_to_tensor(state)).argmax().item()
        state, reward, done = step(state, action)
        total += 1
        if done:
            break

    print(f"생존 스텝: {total} / 500")
    if total >= 490:
        print("완벽하게 학습됨!")
    elif total >= 200:
        print("잘 학습됨!")
    else:
        print("학습 더 필요")


if __name__ == '__main__':
    agent = train()
    simulate(agent)