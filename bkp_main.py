import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ttest_ind

# =============================
# GLOBAL PLOT STYLE (Journal Quality)
# =============================
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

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
CONGESTION_LEVELS = [50, 100, 150]
TIGHTNESS_LEVELS = ["tight", "medium", "loose"]

ALPHA = 0.1
GAMMA = 0.9
EPSILON_START = 0.9
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

# =============================
# JOB GENERATION
# =============================
def generate_jobs(n, tightness):

    jobs = []

    for _ in range(n):

        processing_time = random.randint(5, 15)
        transport_time = random.randint(3, 7)

        if tightness == "tight":
            factor = 1.1
        elif tightness == "medium":
            factor = 1.4
        else:
            factor = 1.8

        due_date = (processing_time + transport_time) * factor

        jobs.append({
            "proc": processing_time + transport_time,
            "due": due_date
        })

    return jobs

# =============================
# DISPATCHING RULES
# =============================
def select_job(queue, rule):

    if rule == 0:
        return queue.pop(0)

    elif rule == 1:
        idx = np.argmin([job["due"] for job in queue])
        return queue.pop(idx)

    else:
        idx = np.argmin([job["proc"] for job in queue])
        return queue.pop(idx)

# =============================
# ENVIRONMENT
# =============================
class WarehouseEnv:

    def __init__(self, congestion):
        self.congestion = congestion

    def run(self, agent=None, tightness="medium", policy="RL"):

        loads = [0 for _ in range(NUM_WAREHOUSES)]
        total_tardiness = 0
        queue = generate_jobs(self.congestion, tightness)

        while queue:

            if policy == "RL":
                state = self.get_state(loads, tightness)
                action = agent.choose_action(state)
            elif policy == "FCFS":
                action = 0
            elif policy == "Deterministic":
                action = 1
            else:
                action = 0

            job = select_job(queue, action)

            selected_wh = loads.index(min(loads))
            completion = loads[selected_wh] + job["proc"]
            loads[selected_wh] = completion

            tardiness = max(0, completion - job["due"])
            total_tardiness += tardiness

            if policy == "RL":
                reward = -tardiness
                next_state = self.get_state(loads, tightness)
                agent.learn(state, action, reward, next_state)

        return total_tardiness

    def get_state(self, loads, tightness):

        load_level = 0 if max(loads) < 400 else 1

        if tightness == "tight":
            tight_level = 0
        elif tightness == "medium":
            tight_level = 1
        else:
            tight_level = 2

        return load_level * 3 + tight_level

# =============================
# Q-LEARNING AGENT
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
# TRAIN RL
# =============================
agent = QLearningAgent()
env_train = WarehouseEnv(100)
learning_curve = []

for ep in range(EPISODES):

    agent.epsilon = max(EPSILON_END,
                        EPSILON_START * (EPSILON_DECAY ** ep))

    tard = env_train.run(agent=agent,
                         tightness=random.choice(TIGHTNESS_LEVELS),
                         policy="RL")

    learning_curve.append(tard)

# -------- Convergence Plot (Smoothed) --------
plt.figure()

window = 50
smoothed = pd.Series(learning_curve).rolling(window).mean()

plt.plot(learning_curve, alpha=0.3, label="Raw")
plt.plot(smoothed, color='red', linewidth=2, label="Moving Avg (50)")

plt.title("RL Convergence Behavior")
plt.xlabel("Episode")
plt.ylabel("Total Tardiness")
plt.legend()

plt.savefig("learning_curve.png", dpi=600, bbox_inches="tight")
plt.savefig("learning_curve.pdf", bbox_inches="tight")
plt.close()

# =============================
# FULL EXPERIMENT
# =============================
methods = ["Deterministic", "FCFS", "RL"]
results = []

for congestion in CONGESTION_LEVELS:
    for tightness in TIGHTNESS_LEVELS:
        for method in methods:

            vals = []
            for _ in range(30):
                env = WarehouseEnv(congestion)
                if method == "RL":
                    vals.append(env.run(agent, tightness, "RL"))
                else:
                    vals.append(env.run(None, tightness, method))

            results.append([
                method,
                congestion,
                tightness,
                np.mean(vals),
                np.std(vals)
            ])

df = pd.DataFrame(results,
                  columns=["Method", "Congestion",
                           "Tightness", "Avg Tardiness", "Std Dev"])

df.to_csv("final_results_table.csv", index=False)

# -------- Performance Plots --------
for congestion in CONGESTION_LEVELS:

    subset = df[df["Congestion"] == congestion]

    plt.figure()

    for method in methods:
        mdata = subset[subset["Method"] == method]
        plt.plot(mdata["Tightness"],
                 mdata["Avg Tardiness"],
                 marker='o',
                 linewidth=2,
                 label=method)

    plt.legend()
    plt.title(f"Performance Comparison (Congestion={congestion})")
    plt.xlabel("Due-Date Tightness")
    plt.ylabel("Average Total Tardiness")

    plt.savefig(f"comparison_congestion_{congestion}.png",
                dpi=600, bbox_inches="tight")
    plt.savefig(f"comparison_congestion_{congestion}.pdf",
                bbox_inches="tight")
    plt.close()

# -------- Stability Boxplot --------
medium_tight_data = {}

for method in methods:
    vals = []
    for _ in range(30):
        env = WarehouseEnv(100)
        if method == "RL":
            vals.append(env.run(agent, "tight", "RL"))
        else:
            vals.append(env.run(None, "tight", method))
    medium_tight_data[method] = vals

plt.figure()
plt.boxplot([medium_tight_data[m] for m in methods],
            tick_labels=methods)

plt.title("Stability Analysis (Medium Load, Tight)")
plt.ylabel("Total Tardiness")

plt.savefig("boxplot_medium_tight.png", dpi=600, bbox_inches="tight")
plt.savefig("boxplot_medium_tight.pdf", bbox_inches="tight")
plt.close()

# =============================
# STATISTICAL TEST
# =============================
rl_vals = medium_tight_data["RL"]
fcfs_vals = medium_tight_data["FCFS"]

t_stat, p_value = ttest_ind(rl_vals, fcfs_vals)

print("\nP-value (RL vs FCFS, Medium Load, Tight):", p_value)
