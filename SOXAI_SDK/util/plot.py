import matplotlib.pyplot as plt
import pandas as pd

def plot_data(data, title=""):
    # import matplotlib.dates as mdates
    pd.options.plotting.backend = "matplotlib"
    pd_plots = pd.DataFrame(data['detail']).plot(style='.-', x='time', subplots=True, figsize=(12, 8), title=title)

    if 'sleep' in pd.DataFrame(data['detail']).keys():
        index_sleep = list(pd.DataFrame(data['detail']).keys()).index('sleep')
        pd_plots[index_sleep-1].invert_yaxis()

    daily_info = data['daily_info']
    str_output = str(daily_info)
    ax = plt.gca()
    print(str_output)
    # # Set format, plot dailyinfo text
    # try:
    #     # ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    #     xbound = ax.get_xbound()
    #     ybound = ax.get_ybound()
    #     y_offset = ybound[0] - (ybound[1] - ybound[0])
    #     ax.text(xbound[0], y_offset, str_output, size=8)
    # except:
    #     return None
    # print(str_output)
    # plt.show()
