import numpy as np
# pyright: ignore[reportMissingImports]

class GridWorld:
    def __init__(self, n=4, gamma=1.0):
        self.n = n 
        self.num_states = n * n
        self.actions = [0, 1, 2, 3]
        self.gamma = gamma
        self.theta = 1e-6 
        self.terminal_states = [0, self.num_states - 1]

    def step(self, state, action):
        row, col = divmod(state, self.n)

        if action == 0:  
            row = max(row - 1, 0)
        elif action == 1:  
            row = min(row + 1, self.n - 1)
        elif action == 2:  
            col = max(col - 1, 0)
        elif action == 3:  
            col = min(col + 1, self.n - 1)

        new_state = row * self.n + col

        if new_state in self.terminal_states:
            reward = 0
        else:
            reward = -1

        return new_state, reward

def value_iteration(env):
    V = np.zeros(env.num_states)

    while True:
        delta = 0
        V_new = V.copy()
        for state in range(env.num_states):
            if state in env.terminal_states:
                continue

            values = []
            for a in env.actions:
                s2, r = env.step(state, a)
                values.append(r + env.gamma * V[s2])

            V_new[state] = max(values)
            delta = max(delta, abs(V_new[state] - V[state]))
        V = V_new
        if delta < env.theta:
            break

    policy = np.zeros(env.num_states, dtype=int)
    for state in range(env.num_states):
        if state in env.terminal_states:
            continue

        values = []
        for a in env.actions:
            s2, r = env.step(state, a)
            values.append(r + env.gamma * V[s2])

        policy[state] = np.argmax(values)

    return policy, V

def policy_evaluation(env, policy):
    V = np.zeros(env.num_states)
    
    while True:
        delta = 0
        V_new = V.copy()
        for state in range(env.num_states):
            if state in env.terminal_states:
                continue
            a = policy[state]
            s2, r = env.step(state, a)
            V_new[state] = r + env.gamma * V[s2]
            delta = max(delta, abs(V_new[state] - V[state]))
        V = V_new
        if delta < env.theta:
            break

    return V

def policy_improvement(env, V):
    policy = np.zeros(env.num_states, dtype=int)

    stable = True
    for state in range(env.num_states):
        if state in env.terminal_states:
            continue

        old_action = policy[state]

        values = []
        for a in env.actions:
            s2, r = env.step(state, a)
            values.append(r + env.gamma * V[s2])

        policy[state] = np.argmax(values)

        if old_action != policy[state]:
            stable = False

    return policy, stable

def policy_iteration(env):
    policy = np.zeros(env.num_states, dtype=int) 

    while True:
        V = policy_evaluation(env, policy)
        policy, stable = policy_improvement(env, V)
        if stable:
            break

    return policy, V

if __name__ == "__main__":
    env = GridWorld(n=4, gamma=1)

    pi_vi, V_vi = value_iteration(env)
    print("Policy (VI):\n", pi_vi.reshape(env.n, env.n))
    print("Values (VI):\n", V_vi.reshape(env.n, env.n))

    pi_pi, V_pi = policy_iteration(env)
    print("Policy (PI):\n", pi_pi.reshape(env.n, env.n))
    print("Values (PI):\n", V_pi.reshape(env.n, env.n))