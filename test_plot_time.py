import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

file = "./demo_data/soxai_app_470.csv"

df = pd.read_csv(file)
df['_time'] = df['_time'].apply(lambda x: pd.to_datetime(x))
# df['_time'] = (df['_time'] - df['_time'][0]).dt.total_seconds()/3600
df['hr'] = df['hr'].replace(0, np.NaN)
df.plot(x='_time', y=['dc','chg'], marker='.', linestyle='none', subplots=True)
# plt.plot(df['_time'])

plt.show()

