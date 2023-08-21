import pandas as pd
import numpy as np

def filter_valid(features):
    df = pd.DataFrame(features)
    # fill nan into columns except time column
    df.loc[df['valid'] == 0, df.columns != 'time'] = np.NaN
    return df.to_dict('list')

def filter_to_5_10_15min(value):
    try:
        value = int(value)
        if value < 5:
            return 15
        elif value >= 5 and value < 10:
            return 5
        elif value >= 10 and value < 15:
            return 10
        else:
            return 15
    except:
        return 15