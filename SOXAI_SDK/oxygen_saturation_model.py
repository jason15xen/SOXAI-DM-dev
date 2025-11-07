import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def best_fit(lower_lim: int = 85) -> tuple[float, float, float, float, float]:
    '''
    Returns the coefficients for the linear and quadratic curves of best fit
    based on the specified lower limit of SpO2.
    
    Args:
        lower_lim (int): The lower limit of SpO2 used to determine the curve coefficients.
    
    Returns:
        quadratic_coefficient (float): The coefficient of the quadratic term (x²) in the second-degree polynomial curve.
        linear_coefficient (float): The coefficient of the linear term (x) in the second-degree polynomial curve.
        constant_term (float): The constant (intercept) term in the second-degree polynomial curve.
        slope (float): The slope (rate of change) of the linear curve.
        intercept (float): The y-intercept of the linear curve, i.e. the value of y when x = 0.
    '''
    
    if 60 <= lower_lim < 80:
        quadratic_coefficient, linear_coefficient, constant_term  = (np.float64(4.8653911095655955),np.float64(-45.707908371252394),np.float64(125.87520490219195))
        slope, intercept = (np.float64(-35.26755742612132), np.float64(120.43802483788423))
        
    elif 80 <= lower_lim < 85:
        quadratic_coefficient, linear_coefficient, constant_term = (np.float64(3.3183370128551903), np.float64(-26.257428432887398),np.float64(112.19665017664548))
        slope, intercept = (np.float64(-20.040411206028082), np.float64(109.34376099369196))
        
    elif 85 <= lower_lim < 90:
        quadratic_coefficient, linear_coefficient, constant_term  = (np.float64(21.36721761221416),np.float64(-49.97961969604236), np.float64(119.72341370548739))
        slope, intercept = (np.float64(-11.144242675223664), np.float64(102.42354087741579))

    elif 90 <= lower_lim:
        quadratic_coefficient, linear_coefficient, constant_term  = (np.float64(20.658373819621925),np.float64(-39.74777440256329),np.float64(113.08560153095155))
        slope, intercept = (np.float64(-3.240753265726363), np.float64(97.31150974761238))
        
    else:
        raise ValueError(f"Cannot determine coefficients: unsupported lower_lim value ({lower_lim}). Must be >= 60.")
    
    return quadratic_coefficient, linear_coefficient, constant_term, slope, intercept

def process_features_oxygen_saturation(df_acdc: pd.DataFrame, lower_lim: int = 85) -> pd.DataFrame:
    '''
    Processes the features for oxygen saturation for the ML model.
    
    Args:
        df_acdc (pd.DataFrame): The specified dataframe containing DC and AC parameters.
        lower_lim (int): The lower limit of SpO2 used in the model.
        
    Returns:
        df_acdc (pd.DataFrame): The normalized dataframe containing DC and AC parameters.
    '''
    
    # (1) Calculate quadratic and linear curves
    quadratic_coefficient, linear_coefficient, constant_term, slope, intercept = best_fit(lower_lim)
    
    qc = [quadratic_coefficient * i**2 + linear_coefficient*i +  constant_term for i in df_acdc['R-values']]    
    df_acdc['qc'] = [min(max(i, 60), 100) for i in qc]
    
    lc = [slope*i +  intercept for i in df_acdc['R-values']]
    df_acdc['lc'] = [min(max(i, 60), 100) for i in lc]

    return df_acdc

def linear_regression_function(X_test: np.array, normalization = False) -> np.array:
    '''
    Applies linear regression coefficients to data.
    Args:
        X_test (np.array): Array of features.
        normalization (binary): Whether to apply normalization.
        
    Returns:
        y_pred (np.array): Predicted SpO2 values using linear regression.
    '''
    
    # Order of features: 'dc_Red', 'dc_IR', 'ac_dc_IR', 'qc', 'lc'
    if normalization:
        coef = np.array([ 6.63532584, -1.3913266, 2.25281242, 
                         2.89239491, 2.29525501])  
        intercept = 86.5849812266762
    else:
        coef = np.array([5.90748367e-04, 7.96351619e-05, 
                         1.02863642e+01, 6.27277847e-01,
                         3.47794766e-01])
        intercept = -0.5506874882506025
    
    y_pred = np.dot(X_test, coef) + intercept
    
    return y_pred

def apply_ML_SpO2(df_acdc: pd.DataFrame, lower_lim: int = 85, model: str = 'linear regression', normalization = False) -> list:
    '''
    Applies multilayer perceptron (NN) model to obtain SpO2 from features.
    
    Args:
        df_acdc (pd.DataFrame): The specified dataframe containing DC and AC parameters.
        lower_lim (int): The lower limit of SpO2 used in the model.
        model (str): Specifies the model to use.
        normalization (binary): Whether to apply normalization.
        
    Returns:
        y_pred (list): The predicted SpO2 values.
    '''
    
    # Change to acceptable range
    features = ['dc_Red', 'dc_IR', 'ac_dc_IR', 'qc', 'lc']
    df_ML = df_acdc[features].copy()
    df_ML['qc'] = [min(max(i, lower_lim), 100) for i in list(df_ML['qc'])]
    df_ML['lc'] = [min(max(i, lower_lim), 100) for i in list(df_ML['lc'])]
    
    if normalization:
        scaler = MinMaxScaler()
        df_ML = df_ML.astype(float)
        df_ML[:] = scaler.fit_transform(df_ML)
        
    X_test = np.array(df_ML[features])
    if model == 'mlp':
        current_dir = os.path.dirname(__file__)
        model_file = 'spo2_mlp_regressor_model.pkl' 
        model_path = os.path.join(current_dir, 'utils', model_file)
        ML_model = joblib.load(model_path)
        y_pred = ML_model.predict(X_test)
    else:
        y_pred = linear_regression_function(X_test, normalization)        
    y_pred = [max(60, i) for i in y_pred]
    y_pred = [min(100, i) for i in y_pred]
    
    return y_pred

def rolling_window_R(R_window: float, r_step: float, 
                ring_ppg: dict, ring_ppg_f: dict, fs: float) -> pd.DataFrame:
    '''
    Calculate the R-value for every window using a for-loop.
    
    Args: 
        R_window(float): size of the window in seconds.
        r_step (int): step size of the rolling window.
        ring_ppg(dict): A dictionary of the combined PPG data.
        ring_ppg_f(dict): A dictionary of the bp filtered PPG data.
    
    Returns:
        features (pd.DataFrame): The features to be used in the ML model.
    '''
    
    window_size = int(R_window * fs)
    step_size = int(r_step * fs)
    
    time, features = [], []
    for i in range(0, len(ring_ppg['LED_IR']) - window_size + 1, step_size):
        start_indx = i
        end_indx = start_indx + window_size
        time.append(ring_ppg['Time'][start_indx])
        
        feat = R_calculate(crop_dict(ring_ppg, start_indx, end_indx), crop_dict(ring_ppg_f, start_indx, end_indx), window_size)
        features.append(feat)
    
    features = pd.DataFrame(features)
    features['time'] = time
    features = features.fillna(-1)
    
    return features

def R_calculate(ring_ppg: dict, ring_ppg_f: dict, window_size: int = 300) -> dict:
    '''
    Calculate the R-value from the PPG for every time window.
    
    Args: 
        ring_ppg(dict): A dictionary of the combined PPG data.
        ring_ppg_f(dict): A dictionary of the bp filtered PPG data.
        window_size (int): Size of the window according to fs.
        
    Returns:
        features (dict): A dictionary of the AC and DC features of the window.
    '''
    
    window = {}
    window['Time'] = ring_ppg_f['Time']
    window['ac_Red'] = [abs(x) for x in ring_ppg_f['BP_Red']]
    window['ac_IR'] = [abs(x) for x in ring_ppg_f['BP_IR']]
    window['dc_Red'] = ring_ppg['LED_Red']
    window['dc_IR'] = ring_ppg['LED_IR']
    
    features = {'ac_Red': sum(window['ac_Red'])/window_size,
                'ac_IR': sum(window['ac_IR'])/window_size,
                'dc_Red': sum(window['dc_Red'])/window_size,
                'dc_IR' : sum(window['dc_IR'])/window_size,
                'ac_dc_Red': (sum(window['ac_Red'])/sum(window['dc_Red'])),
                'ac_dc_IR':(sum(window['ac_IR'])/sum(window['dc_IR'])) 
                }
    
    if window['ac_Red'] != []: 
        features['R-values'] =  (sum(window['ac_Red'])/sum(window['dc_Red'])) / (sum(window['ac_IR'])/sum(window['dc_IR'])) 
    else:
        features['R-values'] =  0
    
    return features

def crop_dict(dictionary: dict, start_index: int, end_index: int) -> dict:
    '''
    Crop all lists in the dictionary to include only items 
    between start_index and end_index.
    
    Args:
        dictionary (dict): dictionary of lists
        start_index, end_index (int, int): start and end indices to append.
    
    Returns:
        newdic (dict): trimmed dictionary.
    '''
    
    newdic = {}
    for key, value in dictionary.items():
        newdic[key] = value[start_index:end_index + 1]
        
    return newdic