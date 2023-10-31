import pandas as pd
import numpy as np
from .time import utc_offset_mins
import statistics
from scipy import stats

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


def wakeup_temp(soxai_temp_data):
    '''The name is slightly misleading, 
        but it's the temperature during each night (sleep). '''
   
    from datetime import datetime, timedelta
    wakeup_temps = wearing_data_func(soxai_temp_data)
    wakeup_temps = wakeup_temps.dropna(how='all') #formatting
    wakeup_temps = wakeup_temps.rename(columns={'_time':'time'}) #formatting

    temp_state = wakeup_temps['temperature'].tolist(); time_state = wakeup_temps['time'].tolist()
    
    my_time = {}; my_temps = {}; my_sleep = {}
    ii = 1; my_time["Day" + str(ii)] = []; my_temps["Day" + str(ii)] = []; my_sleep["Day" + str(ii)] = []
    
    #Divide sleeps into nights of sleep
    for i in range(1,len(temp_state)):
        if (time_state[i]-time_state[i - 1]).seconds/60 > 60:
            ii += 1; my_time["Day"+str(ii)] = []; my_temps["Day" + str(ii)] = [];my_sleep["Day" + str(ii)] = []
        
        my_time["Day" + str(ii)].append(time_state[i]);
        my_temps["Day" + str(ii)].append(temp_state[i]); 

    #remove "naps", sleeps shorter than 4 hours
    leng = len(my_time)
    for i in range(leng):
        if len(my_time["Day" + str(i + 1)])*5 < 60*4: 
            my_time.pop("Day"+str(i + 1), None);
            my_temps.pop("Day"+str(i + 1), None);
    
    m = list(my_time.values()); len_m = len(m); i = 0
    n=list(my_temps.values())
    while i<len_m - 1:
        if str(m[i][0])[:-9] == str(m[i + 1][0])[:-9]:
            m[i] += m[i + 1]; del m[i + 1]; del n[i + 1]; len_m = len(m); 
        i += 1

    #Clean up list (remove na)
    newlist = []
    for l in n:
        newlist.append( [x for x in l if not np.isnan(x)])

    # Outlier removal and sleep temperature extraction
    x = []; 
    for i in range(len(newlist)):
        x.append(list(abs(stats.zscore(newlist[i])))) # z score
    outlier = 1.5
    r_max = max_temp(x, n, outlier)
    r_med = median_temp(x, n, outlier)

    # Change time stamp to dates
    # To avoid having the same date 2x, remove time and change to sleep day order
    # This is to avoid problems if someone goes to bed at 1 am and then 11 pm on the same day
    mylist = []; mylist2 = []; mylist3 = []
    for i in m:
        mylist.append(i[0])
        mylist3.append(i[-1])
    
    # Fall asleep time:
    mylist2 = [datetime.strptime(str(mylist[i])[0:10],'%Y-%m-%d') for i in range(len(mylist))]
    # Wakeup time:
    mylist3 = [datetime.strptime(str(mylist3[i])[0:10],'%Y-%m-%d') for i in range(len(mylist3))]

    for i in range(len(mylist) - 1):
        if mylist[i].hour < 5 and mylist3[i] != mylist3[i+1]: 
        # for people who go to bed in the early morning
            mylist2[i] = mylist2[i] - timedelta(1)

    # Format data into dataframes for output
    df_max = temperature_df(r_max, mylist2)
    df_med = temperature_df(r_med, mylist2)

    return df_max, df_med


def max_temp(x, n, outlier):
    '''This function returns data for the maximum temperature.'''
    r_max = []
    # Outlier removal
    for i in range(len(x)):
            s = [];
            for ii in range(len(x[i])):
                if x[i][ii] < outlier: #outlier removal (can edit this line)
                    s += [n[i][ii]]
            s = max(s)                # max temperatures
            r_max.append(s)
    return r_max
    

def median_temp(x, n, outlier):
    '''This function returns data for the median temperature.'''
    # Outlier removal
    r_med = []
    for i in range(len(x)):
            s = [];
            for ii in range(len(x[i])):
                if x[i][ii] < outlier: # outlier removal
                    s += [n[i][ii]]
            s = statistics.median(s) # median temperatures
            r_med.append(s)
    return r_med


def temperature_df(r, mylist2):
    '''This function formats the temperature data in a data frame.'''
    d = {"date":mylist2, 'Temperature Deviation (°C)':r}
    df = pd.DataFrame(data=d)
    df['date'] = pd.to_datetime(df['date'], format='%Y/%m/%d %H:%M:%S')
    return df


def wearing_data_func(soxai_temp_data):
    '''Only keeps the data when the user wears the ring
        Valid data only if sleep_sleep > -1 and sleep_sleep != None.'''
        
    wearing_data = soxai_temp_data.copy()    
    indx = []
    for i in range(len(wearing_data)):
        if not (wearing_data['sleep_sleep'].iloc[i] > -1 and wearing_data['sleep_sleep'].iloc[i] != None) :
            indx.append(i)
    indx.reverse()
    wearing_data = wearing_data.drop(indx).reset_index()
    wearing_data = utc_offset_mins(wearing_data)

    return wearing_data


def my_data(Temperature_seq):
    '''Removes 1NA from list (when there is no user input), but preserves indices for list calculations.'''
    import math
    a = [];ind = [];
    for x in range(len(Temperature_seq)):
        if isinstance(Temperature_seq[x], float) and not math.isnan(Temperature_seq[x]):
            a.append(Temperature_seq[x])
        elif isinstance(Temperature_seq[x], str) and Temperature_seq[x] != "1NA":
            a.append(Temperature_seq[x])
        else: ind.append(x)

    return a,ind


def my_find(l, x):
    'Finds the index of ovulation, returns 0 if no ovulation'
    if x in l:
        return l.index(x)
    else:
        return 0
