import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import deque
import random
from typing import List, Tuple
import warnings

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class AssetAllocationEnv:
    """
    Asset Allocation Environment with MAX TURNOVER CONSTRAINT (10% per period)
    State: Portfolio weights for each asset (including cash)
    Action: Adjustments to portfolio weights
    """

    def __init__(self, n_assets: int, horizon: int, r: float,
                 means: np.ndarray, variances: np.ndarray,
                 initial_portfolio: np.ndarray, risk_aversion: float = 1.0):
        """
        Args:
            n_assets: Number of assets (including cash)
            horizon: Time horizon (T)
            r: Cash interest rate
            means: Mean returns for each asset [n_assets]
            variances: Variance of returns for each asset [n_assets]
            initial_portfolio: Initial portfolio weights [n_assets]
            risk_aversion: Absolute risk aversion coefficient for CARA utility
        """
        self.n_assets = n_assets
        self.horizon = horizon
        self.r = r
        self.means = means
        self.variances = variances
        self.initial_portfolio = initial_portfolio
        self.risk_aversion = risk_aversion

        # Cash is at index 0 (risk-free, no volatility)
        self.means[0] = r
        self.variances[0] = 0.0

        # MAX TURNOVER PER PERIOD: 10% of total portfolio
        self.max_turnover = 0.1

        # State bounds: portfolio weights between 0 and 1
        self.state_low = np.zeros(n_assets)
        self.state_high = np.ones(n_assets)

        # Loose action bounds (turnover is controlled globally in step())
        self.action_low = -np.ones(n_assets)
        self.action_high = np.ones(n_assets)

        self.current_state = None
        self.current_step = 0

    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        self.current_state = self.initial_portfolio.copy()
        self.current_step = 0
        return self.current_state.copy()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take a step in the environment with TURNOVER LIMIT (max 10% per period)
        Args:
            action: Portfolio adjustments [n_assets]
        Returns:
            next_state, reward, done, info
        """
        # Clip action to valid range
        action = np.clip(action, self.action_low, self.action_high)

        # Calculate temporary new portfolio
        new_portfolio = self.current_state + action
        new_portfolio = np.clip(new_portfolio, 0.0, 1.0)
        new_portfolio /= new_portfolio.sum()

        # -------------------------- TURNOVER CONSTRAINT --------------------------
        # Calculate portfolio turnover: sum of absolute weight changes / 2
        weight_diff = new_portfolio - self.current_state
        turnover = np.sum(np.abs(weight_diff)) / 2.0

        # If turnover exceeds 10%, scale down all adjustments proportionally
        if turnover > self.max_turnover:
            scale_factor = self.max_turnover / turnover
            action = action * scale_factor
            new_portfolio = self.current_state + action
            new_portfolio = np.clip(new_portfolio, 0.0, 1.0)
            new_portfolio /= new_portfolio.sum()
        # -------------------------------------------------------------------------

        # Generate random returns from normal distribution
        returns = np.random.normal(self.means, np.sqrt(self.variances))

        # Calculate portfolio return
        portfolio_return = np.sum(new_portfolio * returns)

        # Reward function: CARA utility (maximizes risk-adjusted return)
        reward = -np.exp(-self.risk_aversion * portfolio_return)

        # Update state
        self.current_state = new_portfolio.copy()
        self.current_step += 1

        # Check if episode is finished
        done = self.current_step >= self.horizon

        info = {
            'step': self.current_step,
            'returns': returns,
            'portfolio_return': portfolio_return,
            'turnover': turnover  # Track actual turnover
        }

        return self.current_state.copy(), reward, done, info

    def get_valid_action_mask(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get valid action bounds based on current portfolio weights"""
        max_decrease = state.copy()
        max_increase = 1.0 - state.copy()
        valid_low = np.maximum(-max_decrease, self.action_low)
        valid_high = np.minimum(max_increase, self.action_high)
        return valid_low, valid_high


class DQNetwork(nn.Module):
    """Deep Q-Network for discrete action selection"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(DQNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer for DQN training"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Store transition tuple"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        """Sample random batch of experiences"""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN Agent for asset allocation with discrete action space"""

    def __init__(self, state_dim: int, action_dim: int,
                 learning_rate: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 batch_size: int = 64,
                 target_update: int = 10,
                 buffer_capacity: int = 10000):

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.update_counter = 0

        # Discrete action space: each asset can [-0.1, 0, +0.1]
        self.n_actions = 3 ** state_dim
        self.action_space = self._create_action_space()

        # DQN and target network
        self.policy_net = DQNetwork(state_dim, self.n_actions).to(device)
        self.target_net = DQNetwork(state_dim, self.n_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # Experience replay
        self.memory = ReplayBuffer(buffer_capacity)

        # Loss history
        self.losses = []

    def _create_action_space(self) -> np.ndarray:
        """Generate all possible discrete portfolio adjustment combinations"""
        actions = []
        for i in range(self.n_actions):
            action = np.zeros(self.state_dim)
            temp = i
            for j in range(self.state_dim):
                choice = temp % 3
                action[j] = (choice - 1) * 0.1
                temp //= 3
            actions.append(action)
        return np.array(actions)

    def select_action(self, state: np.ndarray, env: AssetAllocationEnv) -> int:
        """Epsilon-greedy action selection"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()

    def train(self):
        """Train DQN from experience replay"""
        if len(self.memory) < self.batch_size:
            return 0

        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Convert to PyTorch tensors
        states = torch.FloatTensor(states).to(device)
        actions = torch.LongTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.FloatTensor(dones).to(device)

        # Current Q-values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Target Q-values (fixed target network)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q

        # Loss and optimization
        loss = F.mse_loss(current_q.squeeze(), target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # Update target network periodically
        self.update_counter += 1
        if self.update_counter % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Decay exploration rate
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.losses.append(loss.item())
        return loss.item()


def train_agent(env: AssetAllocationEnv, agent: DQNAgent,
                n_episodes: int = 500, verbose: bool = True) -> Tuple[List[float], List[float]]:
    """
    Train DQN agent
    Returns: total rewards per episode, average loss per episode
    """
    episode_rewards = []
    episode_losses = []

    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0.0
        episode_loss = []
        done = False

        while not done:
            # Select action
            action_idx = agent.select_action(state, env)
            action = agent.action_space[action_idx]

            # Step environment
            next_state, reward, done, _ = env.step(action)

            # Store experience
            agent.memory.push(state, action_idx, reward, next_state, done)

            # Train
            loss = agent.train()
            if loss > 0:
                episode_loss.append(loss)

            total_reward += reward
            state = next_state

        episode_rewards.append(total_reward)
        if episode_loss:
            episode_losses.append(np.mean(episode_loss))

        # Print progress
        if verbose and (episode + 1) % 50 == 0:
            avg_r = np.mean(episode_rewards[-50:])
            avg_l = np.mean(episode_losses[-50:]) if episode_losses else 0.0
            print(f"Episode {episode + 1}/{n_episodes} | "
                  f"Avg Reward: {avg_r:.4f} | "
                  f"Avg Loss: {avg_l:.4f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    return episode_rewards, episode_losses


def evaluate_agent(env: AssetAllocationEnv, agent: DQNAgent, n_episodes: int = 100) -> Tuple[float, float]:
    """Evaluate trained agent (no exploration)"""
    total_rewards = []
    for _ in range(n_episodes):
        state = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            with torch.no_grad():
                s_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                action_idx = agent.policy_net(s_tensor).argmax().item()
            action = agent.action_space[action_idx]
            next_state, reward, done, _ = env.step(action)
            ep_reward += reward
            state = next_state
        total_rewards.append(ep_reward)
    return np.mean(total_rewards), np.std(total_rewards)


def plot_training_results(rewards: List[float], losses: List[float], save_path: str = None):
    """Plot training curves: reward and loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Reward plot
    ax1.plot(rewards, alpha=0.6, label='Episode Reward')
    window = min(50, len(rewards))
    if window > 1:
        ma = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax1.plot(range(window - 1, len(rewards)), ma, 'r-', label=f'{window}-episode MA')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Training Rewards')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss plot
    ax2.plot(losses, alpha=0.6, label='Loss')
    if len(losses) > window:
        ma_loss = np.convolve(losses, np.ones(window) / window, mode='valid')
        ax2.plot(range(window - 1, len(losses)), ma_loss, 'r-', label=f'{window}-episode MA')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Loss')
    ax2.set_title('Training Losses')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def main():
    print("=" * 60)
    print("Asset Allocation DQN with 10% Turnover Constraint")
    print("=" * 60)

    test_configs = [
        {
            'name': 'Test 1: 3 assets, horizon 4',
            'n_assets': 3,
            'horizon': 4,
            'r': 0.02,
            'means': np.array([0.02, 0.08, 0.12]),
            'variances': np.array([0.0, 0.1, 0.2]),
            'initial_portfolio': np.array([0.5, 0.3, 0.2]),
            'risk_aversion': 2.0
        },
        {
            'name': 'Test 2: 4 assets, horizon 8',
            'n_assets': 4,
            'horizon': 8,
            'r': 0.03,
            'means': np.array([0.03, 0.07, 0.15,0.10]),
            'variances': np.array([0.0, 0.03, 0.20,0.13]),
            'initial_portfolio': np.array([0.2, 0.3,0.4,0.1]),
            'risk_aversion': 1.5
        }
    ]

    results = {}

    for config in test_configs:
        print(f"\n{config['name']}")
        print("-" * 40)

        env = AssetAllocationEnv(
            n_assets=config['n_assets'],
            horizon=config['horizon'],
            r=config['r'],
            means=config['means'].copy(),
            variances=config['variances'].copy(),
            initial_portfolio=config['initial_portfolio'],
            risk_aversion=config['risk_aversion']
        )

        agent = DQNAgent(
            state_dim=config['n_assets'],
            action_dim=config['n_assets']
        )

        print("Training...")
        rewards, losses = train_agent(env, agent, n_episodes=1000, verbose=True)

        print("\nEvaluating...")
        mean_r, std_r = evaluate_agent(env, agent, n_episodes=100)
        print(f"Eval: Mean Reward = {mean_r:.4f} ± {std_r:.4f}")

        results[config['name']] = {
            'rewards': rewards,
            'losses': losses,
            'mean_reward': mean_r,
            'std_reward': std_r
        }

        # Show portfolio path
        print("\nExample Portfolio Path:")
        state = env.reset()
        for step in range(config['horizon']):
            with torch.no_grad():
                s_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                idx = agent.policy_net(s_tensor).argmax().item()
            action = agent.action_space[idx]
            next_state, _, done, info = env.step(action)
            print(f"Step {step + 1}: Portfolio = {next_state.round(3)}, Return = {info['portfolio_return']:.4f}")
            state = next_state
        print()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for name, res in results.items():
        print(f"{name}: Mean Reward = {res['mean_reward']:.4f} ± {res['std_reward']:.4f}")

    return results


if __name__ == "__main__":
    results = main()