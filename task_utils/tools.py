import yaml

class Config:
    def __init__(self, yaml_data):
        for key, value in yaml_data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)


def load_config(file_path):
    with open(file_path, 'r') as file:
        yaml_data = yaml.safe_load(file)
        return Config(yaml_data)


class dict2Obj(object):

    def __init__(self, dictionary):
        for key, value in dictionary.items():
            setattr(self, key, value)


def flatten_list(nested_list):

    # use list comprehension
    flattened_list = [x for l in nested_list for x in l]
    return flattened_list