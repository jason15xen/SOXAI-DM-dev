import pandas as pd

def change_to_local_time(df, timedelta=540):
    import datetime
    tz_info = datetime.timezone(datetime.timedelta(minutes=timedelta))
    iso_time_str = lambda df_series: df_series.apply(
        lambda d: pd.Timestamp(d, tz=datetime.timezone.utc).replace(microsecond=0).tz_convert(tz_info).isoformat())
    df['time'] = iso_time_str(df['time'])
    return df


def generate_query_range(day_list, time_zone_offset_mins):
    # input: day_list: a list of day string in the format of 'YYYY-MM-DD'
    #        time_zone_offset_mins: the time zone offset in minutes
    # output: a list of query range in the format of [(start_time, end_time),...], start with preivous 20pm to today's 23:59pm
    import datetime
    if day_list is None:
        return None
    if isinstance(day_list, str):
        day_list = [day_list]
    tz_info = datetime.timezone(datetime.timedelta(minutes=time_zone_offset_mins))
    offset_local_time = lambda day, offset: pd.Timestamp(day, tz=tz_info) + pd.Timedelta( offset )
    query_range = [(offset_local_time(one_day, '-4h').isoformat(), offset_local_time(one_day, '+23h59m').isoformat())
                   for one_day in day_list]
    return query_range


def spilt_df_with_day_list(df, day_list, time_zone_offset_mins, to_feature_list=False):
    # input: df: a dataframe with a column named 'time'
    #        day_list: a list of day string in the format of 'YYYY-MM-DD'
    #        time_zone_offset_mins: the time zone offset in minutes
    # output: a dictionary of dataframe with key as day string and value as dataframe
    df_list = {}
    query_range = generate_query_range(day_list, time_zone_offset_mins)
    if query_range is None:
        return None
    for i in range(len(query_range)):
        print('queried df with time range:', query_range[i])
        one_df = df.query(
            'time>=\'{}\' and time<\'{}\''.format(query_range[i][0], query_range[i][1])).copy().reset_index(drop=True)
        if to_feature_list:
            df_list[day_list[i]] = one_df.to_dict('list')
        else:
            df_list[day_list[i]] = one_df
    return df_list


def convert_to_local_time(time_str,time_zone_mins=540):
    try:
        import datetime
        tz_info = datetime.timezone(datetime.timedelta(minutes=time_zone_mins))
        pd_time = pd.Timestamp(time_str)
        if pd_time.utcoffset() is None:
            pd_time = pd_time.tz_localize(tz_info)
        else:
            pd_time = pd_time.tz_convert(tz_info)
        return pd_time.isoformat()
    except:
        return None


def utc_offset_mins(wearing_data):
    '''Accounts for the local time. 
        Changes dates and time to local time'''
    from datetime import datetime, timedelta
    wearing_data['_time'] = pd.to_datetime( wearing_data['_time'], format='%Y-%m-%d %H:%M:%S%z')
    
    time = wearing_data['_time'].tolist(); 
    mins = wearing_data['utc_offset_mins'].tolist()
    mins = [timedelta(hours = x / 60) for x in mins]
    for i in range(len(time)):
        time[i] = time[i] +mins[i]  
    
    wearing_data = wearing_data.drop(['_time','utc_offset_mins','sleep_sleep'],axis = 1)
    wearing_data.insert(1,'_time',time,True)
    wearing_data = wearing_data.drop(['index'],axis=1)
    return wearing_data
