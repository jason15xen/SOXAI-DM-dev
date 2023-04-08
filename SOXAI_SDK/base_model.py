from .common import get_influx_db_feature, process, time_filter_feature, inplace_dict_keys, detail_keys_dict, daily_keys_dict


class BaseModel():
    def __init__(self, csv_file_name, day_list, day, local_time_zone_minus, model_type):
        self.csv_file_name = csv_file_name
        self.day_list = day_list
        self.day = day
        self.local_time_zone_minus = local_time_zone_minus
        self.model_type = model_type
    
    @staticmethod
    def pre_process(csv_file_name, day_list, day, local_time_zone_minus, model_type):
        features_list = get_influx_db_feature(csv_file_name, day_list, local_time_zone_minus)
        features = features_list[day]
        features = process(features)
        features = time_filter_feature(features, is_sleep=model_type=='sleep')
        return features

    @staticmethod
    def post_process(features, daily_info, model_type):
        return {'detail': {key: features[key] for key in detail_keys_dict[model_type]},
            'daily_info': {key: daily_info[key] for key in daily_keys_dict[model_type]}}
    
    def common_process(func):
        def wrapper(self, *args, **keywords):
            input_data = BaseModel.pre_process(self.csv_file_name, self.day_list, self.day, self.local_time_zone_minus,
                                               self.model_type)
            features, daily_info = func(input_data, *args, **keywords)
            if self.model_type=="sleep":    
                model_keys = ["start_time", "end_time", "total_sleep_time", "REM_time", "n1_time", "n2_time", "n3_time",
                      "sleep_score", "nap_time"]
                daily_info = inplace_dict_keys(daily_info, model_keys, daily_keys_dict['sleep'])
            output_data = BaseModel.post_process(features, daily_info, self.model_type)
            return output_data
        return wrapper
