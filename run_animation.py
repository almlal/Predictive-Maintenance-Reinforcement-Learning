import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pickle
from env import MaintenanceEnv

def run_episode(q_table):
    env = MaintenanceEnv()
    state, _ = env.reset()

    wear_values = []
    states = []
    actions = []

    done = False
    truncated = False

    while not (done or truncated):
        wear_values.append(env.current_wear)
        states.append(state)

        action = np.argmax(q_table[state[0], state[1], state[2], state[3]])
        actions.append(action)

        state, _, done, truncated, _ = env.step(action)

    wear_values.append(env.current_wear)
    states.append(state)

    return wear_values, states, actions


def animate_episode():

    with open("output/q_table.pkl", "rb") as f:
        q_table = pickle.load(f)

    wear_values, states, actions = run_episode(q_table)

    fig = plt.figure(figsize=(8, 10))

    ax1 = fig.add_subplot(3, 1, 1)
    grid = np.zeros((10, 10))
    heatmap = ax1.imshow(grid, cmap="Blues", origin="lower", vmin=0, vmax=1)
    agent_dot = ax1.plot([], [], "s", color="yellow", markersize=12)[0]
    ax1.set_title("State Grid (Wear vs Torque)")

    ax2 = fig.add_subplot(3, 1, 2)
    ax2.set_title("Tool Wear Over Time")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Wear")
    wear_line, = ax2.plot([], [], color="orange")
    maint_scatter = ax2.scatter([], [], color="red", marker="x")

    ax3 = fig.add_subplot(3, 1, 3)
    ax3.set_title("Agent Actions")
    ax3.set_xlabel("Step")
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(["Wait", "Maintain"])
    action_line, = ax3.step([], [], where='post')

    def update(frame):
        wear_vals = wear_values[:frame+1]
        state = states[frame]
        action_hist = actions[:frame]

        grid = np.zeros((10, 10))
        grid[state[0], state[1]] = 1
        heatmap.set_data(grid)
        agent_dot.set_data([state[1]], [state[0]])

        wear_line.set_data(range(len(wear_vals)), wear_vals)
        ax2.set_xlim(0, len(wear_values))
        ax2.set_ylim(0, max(wear_values) + 10)

        maint_steps = [i for i, a in enumerate(actions[:frame]) if a == 1]
        maint_points = [wear_values[i] for i in maint_steps]
        maint_scatter.set_offsets(np.c_[maint_steps, maint_points])

        action_line.set_data(range(len(action_hist)), action_hist)
        ax3.set_xlim(0, len(actions))

        return heatmap, agent_dot, wear_line, maint_scatter, action_line

    anim = FuncAnimation(fig, update, frames=len(states)-1, interval=200)
    anim.save("output/animation.gif", writer="imagemagick")

    print("Saved output/animation.gif")


if __name__ == "__main__":
    animate_episode()
