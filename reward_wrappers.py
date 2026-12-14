import gymnasium as gym


class TimePenaltyWrapper(gym.Wrapper):
    """Subtracts a small fixed cost every frame, so waiting is never free."""

    def __init__(self, env, penalty=0.05):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = reward - self.penalty
        return obs, reward, terminated, truncated, info

class UprightSlowBonusWrapper(gym.Wrapper):
    """EXPLOIT: +1 every frame the rocket is upright and moving slowly."""

    def __init__(self, env, bonus=1.0):
        super().__init__(env)
        self.bonus = bonus

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x, y, vx, vy, angle = obs[0], obs[1], obs[2], obs[3], obs[4]
        if abs(angle) < 0.3 and abs(vx) < 0.5 and abs(vy) < 0.5:
            reward += self.bonus
        return obs, reward, terminated, truncated, info

class ImprovementWrapper(gym.Wrapper):
    """FIX: reward the CHANGE in how upright/slow the rocket is,
    plus a small per-frame fee."""

    def __init__(self, env, weight=10.0, fee=0.05, gamma=0.99):
        super().__init__(env)
        self.weight = weight
        self.fee = fee
        self.gamma = gamma
        self.prev_potential = 0.0

    def _potential(self, obs):
        vx, vy, angle = obs[2], obs[3], obs[4]
        return -self.weight * (abs(angle) + abs(vx) + abs(vy))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_potential = self._potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        new_potential = self._potential(obs)
        reward += self.gamma * new_potential - self.prev_potential
        reward -= self.fee
        self.prev_potential = new_potential
        return obs, reward, terminated, truncated, info