import logging
import torch
import os


class PyTorchAlgorithm():

    def __init__(self, gpu, seed, cfg):

        self.logger = logging.getLogger(self.__class__.__name__)
        self.gpu = gpu
        self.seed = seed
        self.cfg = cfg

        if self.seed is not None:
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cudnn.benchmark = True
            os.environ["PYTHONHASHSEED"] = str(seed)

        self.trained_dir = os.path.join(self.cfg.proj_dir, self.cfg.model_dir)
        if not os.path.exists(self.trained_dir):
            os.makedirs(self.trained_dir)
            self.logger.info("creating the model directory as it does not exists...")

    @property
    def device(self):
        return self.gpu if self.gpu is not None else 'cpu'


def save_model(model_dict, trained_dir):

    for state_name, model in model_dict.items():
        state_dict = {'model_state_dict': model.state_dict()}
        ckpt_fn = os.path.join(trained_dir, state_name + ".pt")
        torch.save(state_dict, ckpt_fn)


def load_model(model_dict, trained_dir):

    for state_name, model in model_dict.items():
        path = os.path.join(trained_dir, state_name + ".pt")
        if os.path.exists(path):
            print(f"Loading model from {path}")
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        else:
            print(f"Model {path} does not exist")
            return None
        model_dict[state_name].load_state_dict(checkpoint['model_state_dict'])
    return model_dict
