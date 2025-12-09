import numpy as np
import pickle
import random
from env import MaintenanceEnv

# Hyperparameters
ALPHA = 0.1 
GAMMA = 0.99 
EPSILON = 1.0 
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01
NUM_EPISODES = 1000
NUM_BINS = 10

def train():

    env = MaintenanceEnv(num_bins=NUM_BINS)
    
    q_table = np.zeros((NUM_BINS, NUM_BINS, NUM_BINS, NUM_BINS, env.action_space.n))
    
    rewards_history = []
    
    global EPSILON
    
    print("Starting Training (4D State Space)...")
    
    for episode in range(NUM_EPISODES):
        state, _ = env.reset()
        total_reward = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            wear_idx, torque_idx, temp_idx, rpm_idx = state
            
            if random.uniform(0, 1) < EPSILON:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[wear_idx, torque_idx, temp_idx, rpm_idx])
            
            next_state, reward, done, truncated, _ = env.step(action)
            nw, nt, ntemp, nrpm = next_state

            old_value = q_table[wear_idx, torque_idx, temp_idx, rpm_idx, action]
            next_max = np.max(q_table[nw, nt, ntemp, nrpm])
            
            new_value = (1 - ALPHA) * old_value + ALPHA * (reward + GAMMA * next_max)
            q_table[wear_idx, torque_idx, temp_idx, rpm_idx, action] = new_value
            
            state = next_state
            total_reward += reward
        
        rewards_history.append(total_reward)

        if EPSILON > EPSILON_MIN:
            EPSILON *= EPSILON_DECAY
            
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{NUM_EPISODES} - Reward: {total_reward:.2f} - Epsilon: {EPSILON:.4f}")

    print("Training Completed.")

    with open('output/q_table.pkl', 'wb') as f:
        pickle.dump(q_table, f)
    print("Q-Table saved to output/q_table.pkl")

    np.save('output/rewards_history.npy', np.array(rewards_history))
    print("Rewards history saved to output/rewards_history.npy")

if __name__ == "__main__":
    train()
