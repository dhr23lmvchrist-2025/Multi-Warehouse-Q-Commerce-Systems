import numpy as np
import random
from scipy.stats import ttest_ind

# =============================
# REPRODUCIBILITY
# =============================
random.seed(42)
np.random.seed(42)

# =============================
# PARAMETERS
# =============================
NUM_WAREHOUSES = 2
EPISODES = 1200

ALPHA = 0.1
GAMMA = 0.9
EPSILON_START = 0.9
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

# =============================
# JOB GENERATION (SINGLE TIGHTNESS)
# =============================
def generate_jobs(n, tightness):
    jobs = []
    for _ in range(n):
        p = random.randint(5, 15)
        t = random.randint(3, 7)

        if tightness == "tight":
            factor = 1.1
        elif tightness == "medium":
            factor = 1.4
        else:
            factor = 1.8

        due = (p + t) * factor

        jobs.append({
            "proc": p + t,
            "due": due,
            "tightness": tightness
        })
    return jobs

# =============================
# JOB GENERATION (MIXED TIGHTNESS)
# =============================
def generate_jobs_mixed(n):
    jobs = []
    for _ in range(n):

        p = random.randint(5, 15)
        t = random.randint(3, 7)

        tightness = random.choice(["tight", "loose"])

        if tightness == "tight":
            factor = 1.1
        else:
            factor = 1.8

        due = (p + t) * factor

        jobs.append({
            "proc": p + t,
            "due": due,
            "tightness": tightness
        })

    return jobs

# =============================
# DISPATCHING RULES
# =============================
def select_job(queue, rule):
    if rule == 0:  # FCFS
        return queue.pop(0)
    elif rule == 1:  # EDD
        idx = np.argmin([job["due"] for job in queue])
        return queue.pop(idx)
    else:  # SPT
        idx = np.argmin([job["proc"] for job in queue])
        return queue.pop(idx)

# =============================
# ENVIRONMENT
# =============================
class WarehouseEnv:

    def __init__(self, congestion):
        self.congestion = congestion

    def get_state(self, loads, tightness):
        load_level = 0 if max(loads) < 400 else 1

        if tightness == "tight":
            tight = 0
        elif tightness == "medium":
            tight = 1
        else:
            tight = 2

        return load_level * 3 + tight

# =============================
# FULL RL AGENT
# =============================
class QLearningAgent:

    def __init__(self):
        self.q_table = np.zeros((6, 3))
        self.epsilon = EPSILON_START

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        return np.argmax(self.q_table[state])

    def learn(self, state, action, reward, next_state):
        predict = self.q_table[state][action]
        target = reward + GAMMA * np.max(self.q_table[next_state])
        self.q_table[state][action] += ALPHA * (target - predict)

# =============================
# RL WITHOUT TIGHTNESS
# =============================
class QLearningNoTightness:

    def __init__(self):
        self.q_table = np.zeros((2, 3))
        self.epsilon = EPSILON_START

    def choose_action(self, state):
        reduced_state = state // 3
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        return np.argmax(self.q_table[reduced_state])

    def learn(self, state, action, reward, next_state):
        s = state // 3
        s_next = next_state // 3
        predict = self.q_table[s][action]
        target = reward + GAMMA * np.max(self.q_table[s_next])
        self.q_table[s][action] += ALPHA * (target - predict)

# =============================
# TRAIN FUNCTION (STANDARD)
# =============================
def train_agent(agent, env):
    for ep in range(EPISODES):
        agent.epsilon = max(EPSILON_END,
                            EPSILON_START * (EPSILON_DECAY ** ep))

        loads = [0 for _ in range(NUM_WAREHOUSES)]
        queue = generate_jobs(env.congestion,
                              random.choice(["tight", "medium", "loose"]))

        while queue:
            job = queue[0]
            tightness = job["tightness"]
            state = env.get_state(loads, tightness)
            action = agent.choose_action(state)

            job = select_job(queue, action)
            selected = loads.index(min(loads))
            completion = loads[selected] + job["proc"]
            loads[selected] = completion

            tard = max(0, completion - job["due"])
            reward = -tard

            next_state = env.get_state(loads, tightness)
            agent.learn(state, action, reward, next_state)

# =============================
# RUN MIXED TEST
# =============================
def run_mixed(env, agent=None, policy="RL"):

    loads = [0 for _ in range(NUM_WAREHOUSES)]
    total_tardiness = 0
    queue = generate_jobs_mixed(env.congestion)

    while queue:

        job = queue[0]
        tightness = job["tightness"]

        if policy == "RL":
            state = env.get_state(loads, tightness)
            action = agent.choose_action(state)
        elif policy == "FCFS":
            action = 0
        elif policy == "Deterministic":
            action = 1
        else:
            action = 0

        job = select_job(queue, action)

        selected = loads.index(min(loads))
        completion = loads[selected] + job["proc"]
        loads[selected] = completion

        tard = max(0, completion - job["due"])
        total_tardiness += tard

    return total_tardiness

# =============================
# TRAIN BOTH AGENTS
# =============================
env_train = WarehouseEnv(100)

agent_full = QLearningAgent()
train_agent(agent_full, env_train)

agent_no_tight = QLearningNoTightness()
train_agent(agent_no_tight, env_train)

# =============================
# ABLATION STUDY
# =============================
print("\nAblation Study (100 Jobs, Mixed Tightness):")

vals_full = []
vals_no_tight = []
vals_edd = []

for _ in range(30):
    env = WarehouseEnv(100)

    vals_full.append(run_mixed(env, agent_full, "RL"))
    vals_no_tight.append(run_mixed(env, agent_no_tight, "RL"))
    vals_edd.append(run_mixed(env, None, "Deterministic"))

print("Full RL:", np.mean(vals_full))
print("RL without Tightness:", np.mean(vals_no_tight))
print("Static EDD:", np.mean(vals_edd))

t_stat, p_value = ttest_ind(vals_full, vals_no_tight)
print("P-value (Full RL vs No-Tightness):", p_value)
