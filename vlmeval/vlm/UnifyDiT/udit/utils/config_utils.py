import argparse
import json
import os, sys
from glob import glob
import importlib
from omegaconf import OmegaConf as Config


def parse_args(training=False):
    parser = argparse.ArgumentParser()

    # model config
    parser.add_argument("-cfg", "--config", required=True, help="config file path")
    parser.add_argument("-f", "--file_path", help="experiment file path")
    parser.add_argument("--class_name", default='Exp', help="Exp class name, default is Exp")
    parser.add_argument("--exp_name", default=None, help="experiment name, used to save logs and checkpoints")
    
    #inference config
    parser.add_argument("--ckpt_path", type=str, default=None, help="path to the checkpoint file")

    return parser.parse_args()


def read_config(config_path):
    cfg = Config.load(config_path)
    return cfg


def merge_args(cfg, args, training=False):
    if training:
        if args.exp_name is None:
            file_path = os.path.splitext(os.path.basename(args.file_path))[0]
            config = os.path.splitext(os.path.basename(args.config))[0]
            exp_name = f"{file_path}_{config}"
        else:
            exp_name = args.exp_name
            
        cfg.exp_name = exp_name
        args.exp_name = exp_name        
        cfg.datapipe.exp_name = exp_name
    else:
        args.exp_name = os.path.splitext(os.path.basename(args.config))[0] if args.exp_name is None else args.exp_name
        cfg.exp_name = args.exp_name 
    for k, v in vars(args).items():
        if v is not None:
            cfg[k] = v

    return cfg


def parse_configs(training=False):
    args = parse_args(training)
    cfg = read_config(args.config)
    cfg = merge_args(cfg, args, training)
    cfg.oss_dir = cfg.get('oss_dir', './outputs')
    cfg.pfs_dir = cfg.get('pfs_dir', './outputs')
    if training:
        cfg.tb_dir = cfg.get('tb_dir', os.path.join(cfg.pfs_dir, 'tb_dir', cfg.exp_name))
        cfg.log_dir = cfg.get('log_dir', os.path.join(cfg.pfs_dir, 'logs', cfg.exp_name))
        cfg.ckpt_dir = cfg.get('ckpt_dir', os.path.join(cfg.pfs_dir, 'ckpts', cfg.exp_name))
        
        os.makedirs(cfg.tb_dir, exist_ok=True)
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
    return cfg


def load_module_from_file(file_path, class_name):
    """
    Dynamically loads a module from a file and retrieves a class from it.

    Args:
        file_path (str): Path to the Python file containing the class.
        class_name (str): Name of the class to retrieve.

    Returns:
        type: The class object.
    """
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)

def define_experiment_workspace(cfg, get_last_workspace=False):
    """
    This function creates a folder for experiment tracking.

    Args:
        args: The parsed arguments.

    Returns:
        exp_dir: The path to the experiment folder.
    """
    # Make outputs folder (holds all experiment subfolders)
    os.makedirs(cfg.outputs, exist_ok=True)
    experiment_index = len(glob(f"{cfg.outputs}/*"))
    if get_last_workspace:
        experiment_index -= 1

    # Create an experiment folder
    model_name = cfg.model["type"].replace("/", "-")
    exp_name = f"{experiment_index:03d}-{model_name}"
    exp_dir = f"{cfg.outputs}/{exp_name}"
    return exp_name, exp_dir


def save_training_config(cfg, experiment_dir):
    with open(f"{experiment_dir}/config.txt", "w") as f:
        json.dump(cfg, f, indent=4)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")
