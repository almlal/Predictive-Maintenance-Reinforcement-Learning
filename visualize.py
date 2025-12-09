import numpy as np
import matplotlib.pyplot as plt
import pickle
from env import MaintenanceEnv

def plot_learning_curve():
    try:
        rewards = np.load('output/rewards_history.npy')

        window_size = 50
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        
        plt.figure(figsize=(10, 5))
        plt.plot(rewards, alpha=0.3, label='Raw Rewards')
        plt.plot(range(window_size-1, len(rewards)), moving_avg, color='red', label='Moving Average (50)')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Training Learning Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig('output/rewards.png')
        plt.close()
        print("Generated output/rewards.png")
    except FileNotFoundError:
        print("Error: output/rewards_history.npy not found. Run train.py first.")

def run_inference_episode():

    try:
        with open('output/q_table.pkl', 'rb') as f:
            q_table = pickle.load(f)
    except FileNotFoundError:
        print("Error: output/q_table.pkl not found. Run train.py first.")
        return

    env = MaintenanceEnv()
    state, _ = env.reset()
    done = False
    truncated = False
    
    health_history = []
    action_history = []
    
    while not (done or truncated):
        wear_idx, torque_idx, temp_idx, rpm_idx = state
        
        action = np.argmax(q_table[wear_idx, torque_idx, temp_idx, rpm_idx])
        
        health_history.append(env.current_wear)
        action_history.append(action)
        
        state, _, done, truncated, _ = env.step(action)

    return health_history, action_history

def plot_inference_metrics():
    health, actions = run_inference_episode()

    plt.figure(figsize=(10, 5))
    plt.plot(health, label='Tool Wear (Health Proxy)', color='orange')
    plt.axhline(y=0, color='green', linestyle='--', label='Healthy')

    maint_indices = [i for i, a in enumerate(actions) if a == 1]
    plt.scatter(maint_indices, [health[i] for i in maint_indices], color='red', label='Maintenance Action', zorder=5)
    
    plt.xlabel('Time Step')
    plt.ylabel('Tool Wear (Lower is Better)')
    plt.title('Machine Health Over Time (Inference Episode)')
    plt.legend()
    plt.grid(True)
    plt.savefig('output/health_series.png')
    plt.close()
    print("Generated output/health_series.png")

    plt.figure(figsize=(10, 3))
    plt.step(range(len(actions)), actions, where='post')
    plt.yticks([0, 1], ['Wait (0)', 'Maintain (1)'])
    plt.xlabel('Time Step')
    plt.title('Agent Actions Over Time')
    plt.grid(True, axis='x')
    plt.savefig('output/actions.png')
    plt.close()
    print("Generated output/actions.png")

if __name__ == "__main__":
    plot_learning_curve()
    plot_inference_metrics()
