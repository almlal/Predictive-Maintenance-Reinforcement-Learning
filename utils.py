import pandas as pd
import numpy as np

def load_data(filepath='ai4i2020.csv'):

    try:
        df = pd.read_csv(filepath)
        drop_cols = ['UDI', 'Product ID', 'Type']
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        return df
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return None

def get_state_bins(val, min_val, max_val, num_bins):

    if val <= min_val:
        return 0
    if val >= max_val:
        return num_bins - 1

    bin_width = (max_val - min_val) / num_bins
    bin_idx = int((val - min_val) / bin_width)
    return min(max(bin_idx, 0), num_bins - 1)

def get_bin_ranges(df, column, num_bins=10):

    min_val = df[column].min()
    max_val = df[column].max()
    return min_val, max_val
