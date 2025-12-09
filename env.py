import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from utils import load_data, get_state_bins, get_bin_ranges

class MaintenanceEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, df=None, num_bins=10):
        super(MaintenanceEnv, self).__init__()
        
        if df is None:
            self.df = load_data()
        else:
            self.df = df
            
        self.num_bins = num_bins
        
        self.wear_min, self.wear_max = get_bin_ranges(self.df, 'Tool wear [min]')
        self.torque_min, self.torque_max = get_bin_ranges(self.df, 'Torque [Nm]')
        self.temp_min, self.temp_max = get_bin_ranges(self.df, 'Air temperature [K]')
        self.rpm_min, self.rpm_max = get_bin_ranges(self.df, 'Rotational speed [rpm]')

        self.action_space = spaces.Discrete(2)

        self.observation_space = spaces.MultiDiscrete([num_bins, num_bins, num_bins, num_bins])

        self.current_wear = 0.0
        self.current_torque = 0.0
        self.current_temp = 0.0
        self.current_rpm = 0.0
        self.time_step = 0
        self.failure_wear_threshold = self.wear_max * 0.95 

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_wear = 0.0
        self.current_torque = np.random.normal(self.df['Torque [Nm]'].mean(), self.df['Torque [Nm]'].std())
        self.current_temp = np.random.normal(self.df['Air temperature [K]'].mean(), self.df['Air temperature [K]'].std())
        self.current_rpm = np.random.normal(self.df['Rotational speed [rpm]'].mean(), self.df['Rotational speed [rpm]'].std())
        self.time_step = 0
        
        return self._get_state(), {}

    def _get_state(self):
        wear_bin = get_state_bins(self.current_wear, self.wear_min, self.wear_max, self.num_bins)
        torque_bin = get_state_bins(self.current_torque, self.torque_min, self.torque_max, self.num_bins)
        temp_bin = get_state_bins(self.current_temp, self.temp_min, self.temp_max, self.num_bins)
        rpm_bin = get_state_bins(self.current_rpm, self.rpm_min, self.rpm_max, self.num_bins)
        return np.array([wear_bin, torque_bin, temp_bin, rpm_bin], dtype=np.int32)

    def step(self, action):
        reward = 0
        terminated = False
        truncated = False
        
        if action == 1:
            reward = -5 
            self.current_wear = 0.0
            
        elif action == 0:
            self.current_wear += np.random.uniform(2, 5)
            self.current_torque = np.random.normal(self.df['Torque [Nm]'].mean(), self.df['Torque [Nm]'].std())
            self.current_temp = np.random.normal(self.df['Air temperature [K]'].mean(), self.df['Air temperature [K]'].std())
            self.current_rpm = np.random.normal(self.df['Rotational speed [rpm]'].mean(), self.df['Rotational speed [rpm]'].std())

            if self.current_wear > self.failure_wear_threshold:
                reward = -100
                terminated = True
            else:
                reward = 1
        
        self.time_step += 1
        
        if self.time_step >= 200:
            truncated = True
            
        return self._get_state(), reward, terminated, truncated, {}
    
    def to_bin_from_value(self, value, feature):

        if feature == "wear":
            return get_state_bins(value, self.wear_min, self.wear_max, self.num_bins)
        elif feature == "torque":
            return get_state_bins(value, self.torque_min, self.torque_max, self.num_bins)
        elif feature == "temp":
            return get_state_bins(value, self.temp_min, self.temp_max, self.num_bins)
        elif feature == "rpm":
            return get_state_bins(value, self.rpm_min, self.rpm_max, self.num_bins)
        else:
            raise ValueError(f"Unknown feature name: {feature}")
    
