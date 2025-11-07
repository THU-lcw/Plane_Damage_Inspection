# YOLOv5 🚀 by Ultralytics, AGPL-3.0 license
"""
General utils
"""

import contextlib
import glob
import inspect
import logging
import logging.config
import math
import os
import platform
import random
import re
import signal
import subprocess
import sys
import time
import urllib
from copy import deepcopy
from datetime import datetime
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path
from subprocess import check_output
from tarfile import is_tarfile
from typing import Optional
from zipfile import ZipFile, is_zipfile

import cv2
import numpy as np
import pandas as pd
import pkg_resources as pkg
import torch
import torchvision
import yaml

# Import 'ultralytics' package or install if if missing
try:
    import ultralytics

    assert hasattr(ultralytics, '__version__')  # verify package is not directory
except (ImportError, AssertionError):
    os.system('pip install -U ultralytics')
    import ultralytics

from ultralytics.utils.checks import check_requirements

from utils import TryExcept, emojis
from utils.downloads import curl_download, gsutil_getsize
from utils.metrics import box_iou, fitness

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
RANK = int(os.getenv('RANK', -1))

# Settings
NUM_THREADS = min(8, max(1, os.cpu_count() - 1))  # number of YOLOv5 multiprocessing threads
DATASETS_DIR = Path(os.getenv('YOLOv5_DATASETS_DIR', ROOT.parent / 'datasets'))  # global datasets directory
NCOLS = 0 if float(os.getenv('NCOLS', 0)) == 0 else float(os.getenv('NCOLS', 0))  # console width
PIN_MEMORY = str(os.getenv('PIN_MEMORY', True)).lower() == 'true'  # global pin_memory for dataloaders
TQDM_BAR_FORMAT = '{l_bar}{bar:10}{r_bar}'  # tqdm bar format
FONT = 'Arial.ttf'  # https://ultralytics.com/assets/Arial.ttf

try:
    from utils.loggers.wandb.wandb_utils import WandbLogger

    WANDB_ARTIFACT_PREFIX = 'wandb-artifact://'
except ImportError:
    WMessageLogger = None
    WANDB_ARTIFACT_PREFIX = ''

# torch.set_printoptions(linewidth=320, precision=5, profile='long')
# np.set_printoptions(linewidth=320, formatter={'float_kind': '{:11.5g}'.format})  # format short g, %precision=5
# pd.options.display.max_rows = 10
# pd.options.display.max_columns = 10
# pd.options.display.width = 1000
# cv2.setNumThreads(0)  # prevent OpenCV from multithreading (incompatible with PyTorch DataLoader)
# os.environ['NUMEXPR_MAX_THREADS'] = str(min(os.cpu_count(), 8))  # NumExpr max threads
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # suppress tensorflow warnings


@contextlib.contextmanager
def torch_distributed_zero_first(local_rank: int):
    """
    Decorator to make all processes in distributed training wait for each local_master to do something.
    """
    if local_rank not in [-1, 0]:
        torch.distributed.barrier(device_ids=[local_rank])
    yield
    if local_rank == 0:
        torch.distributed.barrier(device_ids=[0])


class Profile(contextlib.ContextDecorator):
    # YOLOv5 Profile class. Usage: @Profile() def fn(): ...
    def __init__(self, t=0.0):
        self.t = t
        self.cuda = torch.cuda.is_available()

    def __enter__(self):
        self.start = self.time()
        return self

    def __exit__(self, type, value, traceback):
        self.dt = self.time() - self.start  # delta-time
        self.t += self.dt  # accumulate dt

    def time(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.time()


class WorkingDirectory(contextlib.ContextDecorator):
    # Usage: @WorkingDirectory(dir) def fn(): ...
    def __init__(self, new_dir):
        self.dir = new_dir  # new dir
        self.cwd = Path.cwd().resolve()  # current dir

    def __enter__(self):
        os.chdir(self.dir)

    def __exit__(self, type, value, traceback):
        os.chdir(self.cwd)


def set_logging(name=None, verbose=True):
    # Sets level and returns logger
    if verbose:
        level = logging.INFO
    else:
        level = logging.WARNING if RANK in [-1, 0] else logging.ERROR
    logging.config.dictConfig({
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            name: {
                'format': '%(message)s'}},
        'handlers': {
            name: {
                'class': 'logging.StreamHandler',
                'formatter': name,
                'level': level, }},
        'loggers': {
            name: {
                'level': level,
                'handlers': [name],
                'propagate': False, }}})
    return logging.getLogger(name)  # return logger


LOGGER = set_logging(__name__)  # define globally (used in train.py, val.py, detect.py, etc.)


def init_seeds(seed=0, deterministic=False):
    # Initialize random number generator (RNG) seeds https://pytorch.org/docs/stable/notes/randomness.html
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for Multi-GPU, exception safe
    # Speed-reproducibility tradeoff https://pytorch.org/docs/stable/notes/randomness.html
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


class Methods:
    # Class for defining methods
    def __init__(self):
        self.method_names = []

    def __call__(self, func):
        self.method_names.append(func.__name__)
        return func


def methods(instance):
    # Get class/instance methods
    return [f for f in dir(instance) if callable(getattr(instance, f)) and not f.startswith('__')]


def url2file(url):
    # Convert URL to filename, i.e. https://url.com/file.txt?auth -> file.txt
    return Path(urllib.parse.unquote(url)).name.split('?')[0]


def file_size(path):
    # Return file size in MB
    mb = 1 << 20  # bytes to MB
    return Path(path).stat().st_size / mb


def get_latest_run(search_dir='.'):
    # Return path to most recent 'last.pt' in /runs (i.e. to --resume from)
    last_list = glob.glob(f'{search_dir}/**/last*.pt', recursive=True)
    return max(last_list, key=os.path.getctime) if last_list else ''


def check_online():
    # Check internet connection
    try:
        urllib.request.urlopen('https://github.com', timeout=3)
        return True
    except urllib.error.URLError:
        return False


def check_file(file, suffix=''):
    # Search for file if not found
    if file and os.path.isfile(file):
        return file
    elif file and Path(file).is_file():  # file arg is Path object
        return file
    elif file and '*' in file:  # file is glob
        files = glob.glob(file, recursive=True)  # find files
        if len(files) == 1:  # unique match
            return files[0]
        elif len(files) > 1:  # multiple matches
            raise ValueError(f"Multiple files match '{file}', specify exact path: {files}")
        else:  # no match
            raise FileNotFoundError(f"File not found: {file}")
    elif file:  # file is missing
        raise FileNotFoundError(f"File not found: {file}")
    else:  # file not specified
        return ''


def check_is_path_safe(path):
    # Check path is safe for running a YOLOv5 process
    # Intended to prevent bad path settings like c:\ for Windows users
    return Path(path).resolve() != Path.cwd().resolve()


def check_yaml(file, suffix=('.yaml', '.yml')):
    # Search/download YAML file (if necessary) and return path, checking suffix
    return check_file(file, suffix)


def check_suffix(file='yolov5s.pt', suffix='.pt', msg=''):
    # Check file suffix
    if file:
        s = str(suffix)
        if s.startswith('.'):
            s = s[1:]
        ext = Path(file).suffix
        if ext.lower() != suffix.lower():
            raise TypeError(f"File extension '{ext}' does not match desired '{suffix}'{msg}")


def check_dataset(data, autodownload=True):
    # Check data.yaml backwards compatibility, download if missing
    if isinstance(data, (str, Path)):
        data = check_yaml(data)  # check YAML
        data = yaml.safe_load(Path(data).read_text())  # load YAML

    # Read paths
    for k in 'train', 'val', 'test':
        if k in data and data[k]:
            if isinstance(data[k], str):
                data[k] = [data[k]]
            data[k] = [str(DATASETS_DIR / x) if x.startswith('../') else x for x in data[k]]  # relative to datasets dir
            for i, p in enumerate(data[k]):
                if not os.path.exists(p):
                    if autodownload and (DATASETS_DIR / p).exists():
                        p = DATASETS_DIR / p  # use local copy
                    elif autodownload and p.startswith(('http://', 'https://', 'zip@http://', 'zip@https://')):
                        p = zip_safe_download(p, DATASETS_DIR, unzip=True)  # download and extract
                    else:
                        raise FileNotFoundError(emojis(f"{k} dataset not found ❌, missing path {p}"))
                data[k][i] = p  # update path

    # Parse yaml
    assert 'nc' in data, "Dataset 'nc' key missing. Please Add 'nc: <number of classes>' to your data.yaml file."
    if 'names' in data and data['names']:
        assert len(data['names']) == data['nc'], \
            f"Length of 'names' {len(data['names'])} does not match 'nc' {data['nc']} in {data}. " \
            f"Please ensure your data.yaml file reflects the correct number of classes and class names."
    return data  # dictionary


def zip_safe_download(url, dir, unzip=True):
    # Downloads zip file if not present, safely unzip
    f = dir / url2file(url)
    if not f.exists():
        curl_download(url, f)
    if unzip and f.exists():
        if is_zipfile(f):
            with ZipFile(f) as zipObj:
                zipObj.extractall(path=dir)  # extract files to dir
        elif is_tarfile(f):
            subprocess.run(['tar', 'xf', f, '--directory', dir])  # decompress tar file
    return f


def check_img_size(imgsz, s=32, floor=0):
    # Verify image size is a multiple of stride s in each dimension
    if isinstance(imgsz, int):  # integer i.e. --imgsz 640
        new_size = max(make_divisible(imgsz, int(s)), floor)
    else:  # list i.e. --imgsz 640 480
        imgsz = list(imgsz)  # convert to list if tuple
        new_size = [max(make_divisible(x, int(s)), floor) for x in imgsz]
    if new_size != imgsz:
        LOGGER.warning(f'WARNING ⚠️ --img-size {imgsz} must be multiple of max stride {s}, updating to {new_size}')
    return new_size


def check_imshow(warn=False):
    # Check if environment supports image displays
    try:
        cv2.imshow('test', np.zeros((8, 8, 3), dtype=np.uint8))
        cv2.waitKey(1)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        return True
    except Exception as e:
        if warn:
            LOGGER.warning(f'WARNING ⚠️ Environment does not support cv2.imshow() or similar functions, '
                           f'data loading issue or missing package? \n{e}')
        return False


def check_requirements(requirements=ROOT / 'requirements.txt', exclude=(), install=True, cmds=''):
    # Check installed dependencies meet requirements (pass requirements as path(s) or list(s))
    prefix = colorstr('red', 'bold', 'requirements:')
    if isinstance(requirements, (str, Path)):
        requirements = [requirements]
    check_passed = True
    for req_file in requirements:
        if isinstance(req_file, (str, Path)):
            req_file = Path(req_file)
            if not req_file.exists():
                LOGGER.warning(f"{prefix} {req_file} not found, check path is correct")
                check_passed = False
                continue
            reqs = req_file.read_text().splitlines()
        else:
            reqs = req_file

        for r in reqs:
            r = r.strip()  # strip leading/trailing spaces
            if r.startswith('#') or r.strip() == '':  # skip comments and empty lines
                continue
            if any(x in r for x in exclude):
                continue
            try:
                pkg.require(r)
            except Exception:
                # --- MODIFICATION: Branding ---
                print(f'{prefix} {r} not found and is required by Enhanced_YOLOv5, attempting auto-update...')
                # --- End Modification ---
                check_passed = False
                try:
                    if install and not os.system(f'pip install "{r}"'):
                        LOGGER.info(f'{prefix} {r} successfuly installed ✅')
                    else:
                        raise Exception
                except Exception:
                    LOGGER.info(f'{prefix} {r} failed to install ❌. Please install manually: $ pip install "{r}"')
    if not check_passed and cmds:
        LOGGER.info(f'{prefix} Command failure. Please see above error for help, or reinstall using command below:\n'
                    f'    $ {cmds}')
        sys.exit()


def check_python(minimum='3.7.0'):
    # Check current python version >= minimum
    check_version(platform.python_version(), minimum, name='Python ', hard=True)


@TryExcept()
def check_git_status(repo='ultralytics/yolov5', branch='master'):
    # Recommend pull if code is not up to date
    if platform.system() in ['Linux', 'Darwin'] and not os.getenv('CI_PIPELINE_ID'):
        s = subprocess.check_output(
            f'git remote show origin | grep "local out of date" && echo "Obsolete" || echo "Up-to-date"',
            shell=True).decode()[:-1]
        if 'Obsolete' in s:
            LOGGER.warning(
                f'CODE ⚠️ ({repo}) is obsolete. Use "git pull" to update or "git clone https://github.com/{repo}" to download latest.')


def check_sigterm():
    # Check if segment exit signal received
    if os.getenv('SYSTEM_EXIT_ON_SIGTERM', '1') == '1':
        def sigterm_handler(signum, frame):
            LOGGER.info('SIGTERM signal received, shutting down gracefully.')
            sys.exit(0)

        signal.signal(signal.SIGTERM, sigterm_handler)


def make_divisible(x, divisor):
    # Returns nearest x divisible by divisor
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor


def print_args(args=None, show_file=True, show_func=False):
    # Print function arguments (optional)
    if args is None:
        args = sys.argv[1:]
    f = Path(sys.argv[0]).name  # filename
    fn = ''  # function name
    if show_file:
        LOGGER.info(f"{colorstr('bold', 'blue', 'Args:')} {' '.join(args)}")
    if show_func:
        try:
            fn = f' -> {sys._getframe(1).f_code.co_name}'  # function name
        except Exception:
            pass
        LOGGER.info(f"{f}{fn}({', '.join(args)})")


def clean_str(s):
    # Cleans a string by removing special characters
    return re.sub(pattern="[|@#!¡·$€%&()=?¿^*<>{};:,./]", repl="_", string=s)


def print_mutation(keys, results, hyp, save_dir, bucket):
    # Print mutation results
    evolve_csv = save_dir / 'evolve.csv'
    evolve_yaml = save_dir / 'hyp_evolve.yaml'
    keys = ('metrics/precision', 'metrics/recall', 'metrics/mAP_0.5', 'metrics/mAP_0.5:0.95', 'val/box_loss',
            'val/obj_loss', 'val/cls_loss') + tuple(hyp.keys())
    evolve_csv.parent.mkdir(parents=True, exist_ok=True)  # make directory

    # Print to screen
    LOGGER.info(f"Hyperparameter evolution complete for generation {hyp.get('generation', 0)}\n"
                f"Best results observed at generation {int(results[0])} fitness {results[1]:.4f} with new hyperparameters:\n"
                f"{str(hyp.items()).replace('dict_items([', '').replace('])', '')}\n"
                f"Saving results to {evolve_csv.resolve()}")

    # Save to evolve.csv
    data = tuple(results) + tuple(hyp.values())
    if not evolve_csv.exists():
        with open(evolve_csv, 'w') as f:
            f.write(','.join(keys) + '\n')
    with open(evolve_csv, 'a') as f:
        f.write(','.join(str(x) for x in data) + '\n')

    # Save to evolve_yaml
    yaml_save(evolve_yaml, hyp)

    # Upload to GCS
    if bucket:
        gsutil_upload(evolve_csv, bucket)


def check_version(current='0.0.0', minimum='0.0.0', name='version ', hard=False, verbose=False):
    # Check version vs. minimum required version
    current, minimum = (pkg.parse_version(x) for x in (current, minimum))
    result = current >= minimum  # bool
    s = f'WARNING ⚠️ {name}{minimum} is required, but {name}{current} is currently installed'  # string
    if hard:  # hard check
        assert result, emojis(s)
    if verbose and not result:
        # --- MODIFICATION: Branding ---
        s = s.replace('YOLOv5', 'Enhanced_YOLOv5')  # 替换日志输出
        # --- End Modification ---
        LOGGER.warning(s)
    return result


def git_describe(path=ROOT, info=True):
    # Return git revision if available
    s = ''
    if (path.parent / '.git').is_dir():
        try:
            s = check_output(f'git -C {path} describe --tags --long --always', shell=True, stderr=subprocess.STDOUT)
            s = s.decode().strip()
        except Exception:
            pass
    if info:
        # --- MODIFICATION: Branding ---
        s = f"Enhanced_YOLOv5 {s}..."
        # --- End Modification ---
    return s


def labels_to_class_weights(labels, nc=80):
    # Get class weights (inverse frequency) from training labels
    if labels[0] is None:  # no labels loaded
        return torch.Tensor()

    labels = np.concatenate(labels, 0)  # labels.shape = (866643, 5)
    classes = labels[:, 0].astype(int)  # labels = [class xywh]
    weights = np.bincount(classes, minlength=nc)  # occurrences per class

    # Preprocess classes
    # weights = weights[weights > 0]  # remove empty classes
    # weights = 1 / weights  # inverse frequency
    # weights /= weights.sum()  # normalize

    weights[weights == 0] = 1  # replace empty classes with 1
    weights = 1 / weights  # inverse frequency
    weights /= weights.sum()  # normalize
    return torch.from_numpy(weights)


def labels_to_image_weights(labels, nc=80, class_weights=np.ones(80)):
    # Produces image weights based on class mAPs
    n = len(labels)
    class_counts = np.array([np.bincount(labels[i][:, 0].astype(int), minlength=nc) for i in range(n)])
    image_weights = (class_weights.reshape(1, nc) * class_counts).sum(1)
    # index = random.choices(range(n), weights=image_weights, k=1)  # weight image sample
    return image_weights


def coco80_to_coco91_class():  # converts 80-index (val2014) to 91-index (paper)
    # https://tech.amikelive.com/node-718/what-object-categories-labels-are-in-coco-dataset/
    # a = np.loadtxt('data/coco.names', dtype='str', delimiter='\n')
    # b = np.loadtxt('data/coco_paper.names', dtype='str', delimiter='\n')
    # x1 = [list(a[i] == b).index(True) + 1 for i in range(80)]  # darknet to coco
    # x2 = [list(b[i] == a).index(True) if any(b[i] == a) else None for i in range(91)]  # coco to darknet
    return [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
        35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def xyxy2xywh(x):
    # Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = (x[:, 0] + x[:, 2]) / 2  # x center
    y[:, 1] = (x[:, 1] + x[:, 3]) / 2  # y center
    y[:, 2] = x[:, 2] - x[:, 0]  # width
    y[:, 3] = x[:, 3] - x[:, 1]  # height
    return y


def xywh2xyxy(x):
    # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y


def xywhn2xyxy(x, w=640, h=640, padw=0, padh=0):
    # Convert nx4 boxes from [x, y, w, h] normalized to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = w * (x[:, 0] - x[:, 2] / 2) + padw  # top left x
    y[:, 1] = h * (x[:, 1] - x[:, 3] / 2) + padh  # top left y
    y[:, 2] = w * (x[:, 0] + x[:, 2] / 2) + padw  # bottom right x
    y[:, 3] = h * (x[:, 1] + x[:, 3] / 2) + padh  # bottom right y
    return y


def xyxy2xywhn(x, w=640, h=640, clip=False, eps=0.0):
    # Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] normalized where xy1=top-left, xy2=bottom-right
    if clip:
        clip_coords(x, (h - eps, w - eps))  # clip
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = ((x[:, 0] + x[:, 2]) / 2) / w  # x center
    y[:, 1] = ((x[:, 1] + x[:, 3]) / 2) / h  # y center
    y[:, 2] = (x[:, 2] - x[:, 0]) / w  # width
    y[:, 3] = (x[:, 3] - x[:, 1]) / h  # height
    return y


def xyn2xy(x, w=640, h=640, padw=0, padh=0):
    # Convert normalized segments into pixel segments, shape (n,2)
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = w * x[:, 0] + padw  # top left x
    y[:, 1] = h * x[:, 1] + padh  # top left y
    return y


def segment2box(segment, width=640, height=640):
    # Convert 1 segment label to 1 box label, applying inside-image constraint, i.e. (xy1, xy2)
    x, y = segment.T  # segment xy
    inside = (x >= 0) & (x <= width) & (y >= 0) & (y <= height)
    x, y = x[inside], y[inside]
    return np.array([x.min(), y.min(), x.max(), y.max()]) if any(x) else np.zeros(4)  # xyxy


def segments2boxes(segments):
    # Convert segment labels to box labels, i.e. (cls,xyxy)
    boxes = []
    for s in segments:
        x, y = s.T  # segment xy
        boxes.append([x.min(), y.min(), x.max(), y.max()])  # update boxes
    return xyxy2xywh(np.array(boxes))  # cls, xywh


def resample_segments(segments, n=1000):
    # Up-sample an (n,2) segment
    for i, s in enumerate(segments):
        s = np.concatenate((s, s[0:1, :]), axis=0)
        x = np.linspace(0, len(s) - 1, n)
        xp = np.arange(len(s))
        segments[i] = np.concatenate([np.interp(x, xp, s[:, 0])[:, None], np.interp(x, xp, s[:, 1])[:, None]], 1)
    return segments


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def scale_segments(img1_shape, segments, img0_shape, ratio_pad=None):
    # Rescale segments (xy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    segments[:, [0]] -= pad[0]  # x padding
    segments[:, [1]] -= pad[1]  # y padding
    segments /= gain
    clip_segments(segments, img0_shape)
    return segments


def clip_coords(boxes, shape):
    # Clip bounding xyxy boxes to image shape (height, width)
    if isinstance(boxes, torch.Tensor):  # faster individually
        boxes[:, 0].clamp_(0, shape[1])  # x1
        boxes[:, 1].clamp_(0, shape[0])  # y1
        boxes[:, 2].clamp_(0, shape[1])  # x2
        boxes[:, 3].clamp_(0, shape[0])  # y2
    else:  # np.array (faster grouped)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])  # x1, x2
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])  # y1, y2


def clip_segments(segments, shape):
    # Clip segments (xy) to image shape (height, width)
    if isinstance(segments, torch.Tensor):  # faster individually
        segments[:, 0].clamp_(0, shape[1])  # x
        segments[:, 1].clamp_(0, shape[0])  # y
    else:  # np.array (faster grouped)
        segments[:, [0]] = segments[:, [0]].clip(0, shape[1])  # x
        segments[:, [1]] = segments[:, [1]].clip(0, shape[0])  # y


def non_max_suppression(
        prediction,
        conf_thres=0.25,
        iou_thres=0.45,
        classes=None,
        agnostic=False,
        multi_label=False,
        labels=(),
        max_det=300,
        nm=0,  # number of masks
):
    """Non-Maximum Suppression (NMS) on inference results to reject overlapping detections

    Returns:
         list of detections, on (n,6) tensor per image [xyxy, conf, cls]
    """

    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - 5 - nm  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    # Checks
    assert 0 <= conf_thres <= 1, f'Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0'
    assert 0 <= iou_thres <= 1, f'Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0'

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.5 + 0.05 * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints
        # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x[xc[xi]]  # confidence

        # Cat apriori labels if autolabelling
        if labels and len(labels[xi]):
            lb = labels[xi]
            v = torch.zeros((len(lb), nc + 5 + nm), device=x.device)
            v[:, :4] = lb[:, 1:5]  # box
            v[:, 4] = 1.0  # conf
            v[range(len(lb)), lb[:, 0].long() + 5] = 1.0  # cls
            x = torch.cat((x, v), 0)

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        if nc == 1:
            x[:, 5:] = x[:, 4:5]  # for models with one class, cls_loss is 0 and cls_conf is always 0.5,
            # so we force conf = obj_conf
        else:
            x[:, 5:5 + nc] = x[:, 4:5] * x[:, 5:5 + nc]  # conf = obj_conf * cls_conf

        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh2xyxy(x[:, :4])

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 5:5 + nc] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, j + 5, None], j[:, None].float(), x[i, 5 + nc:]), 1)
        else:  # best class only
            conf, j = x[:, 5:5 + nc].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float(), x[:, 5 + nc:]), 1)[conf.view(-1) > conf_thres]

        # Filter by class
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        # Apply finite constraint
        # if not torch.isfinite(x).all():
        #     x = x[torch.isfinite(x).all(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        elif n > max_nms:  # excess boxes
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]  # sort by confidence
        else:
            x = x[x[:, 4].argsort(descending=True)]  # sort by confidence

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        if i.shape[0] > max_det:  # limit detections
            i = i[:max_det]
        if merge and (1 < n < 3E3):  # Merge NMS (boxes merged using weighted mean)
            # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
            iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
            weights = iou * scores[None]  # box weights
            x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
            if redundant:
                i = i[iou.sum(1) > 1]  # require redundancy

        output[xi] = x[i]
        if (time.time() - t) > time_limit:
            LOGGER.warning(f'WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded')
            break  # time limit exceeded

    return output


def strip_optimizer(f='best.pt', s=''):  # from utils.general import *; strip_optimizer()
    # Strip optimizer from 'f' to finalize training, optionally save as 's'
    x = torch.load(f, map_location=torch.device('cpu'))
    if x.get('ema'):
        x['model'] = x['ema']  # replace model with ema
    for k in 'optimizer', 'wandb_id', 'ema', 'updates':  # keys
        x[k] = None
    x['epoch'] = -1
    x['model'].half()  # to FP16
    for p in x['model'].parameters():
        p.requires_grad = False
    torch.save(x, s or f)
    mb = os.path.getsize(s or f) / 1E6  # file size
    LOGGER.info(f"Stripped optimizer from {f} ({mb:.1f}MB) -> {s or f} ({mb:.1f}MB)")


def yolov5_incompatible(saved_model, running_model):
    # Returns True if models are incompatible
    m = saved_model.keys()  # model dict
    r = running_model.keys()  # running dict
    mi = [i for i, k in enumerate(m) if k in r]  # matching indices
    my = [k for i, k in enumerate(m) if k in r]  # matching keys
    mr = [k for i, k in enumerate(r) if k in m]  # running keys
    if len(mi) > 0:
        if saved_model[my[0]].shape != running_model[mr[0]].shape:
            return True
    return False


def smart_load_state_dict(model, state_dict, f='', sig=True):
    # Loads state_dict, ignoring missing or size-mismatch layers
    s = f"'{f}'" if f else 'state_dict'
    with TryExcept(f"loading {s}"):
        if sig:
            # Detect missing and unexpected keys
            m, u = model.state_dict(), state_dict.keys()  # model dict, saved dict
            m_found = [k for k in m if k in u]  # model keys found in saved dict
            u_missing = [k for k in u if k not in m]  # saved keys missing in model dict
            if u_missing:
                LOGGER.warning(f"WARNING ⚠️ {s} missing keys: {u_missing}")

        # Detect size mismatches
        s_mismatch = []
        for k in m_found:
            if m[k].shape != state_dict[k].shape:
                s_mismatch.append(k)
        if s_mismatch:
            LOGGER.warning(f"WARNING ⚠️ {s} size mismatch: {s_mismatch}")
            for k in s_mismatch:
                del state_dict[k]  # Remove size-mismatched keys

        model.load_state_dict(state_dict, strict=False)


def time_sync():
    # PyTorch-accurate time
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def profile(input, ops, n=10, device=None):
    # YOLOv5 speed profiler
    # Usage:
    #     input = torch.randn(16, 3, 640, 640)
    #     m1 = lambda x: x * torch.sigmoid(x)
    #     m2 = nn.SiLU()
    #     profile(input, [m1, m2], n=100)  # profile over 100 iterations
    results = []
    if not isinstance(device, torch.device):
        device = select_device(device)
    LOGGER.info(f"{'Params':>12s}{'GFLOPs':>12s}{'GPU_mem (GB)':>16s}{'forward (ms)':>16s}{'backward (ms)':>16s}"
                f"{'input':>24s}{'output':>24s}")

    for x in input if isinstance(input, list) else [input]:
        x = x.to(device)
        x.requires_grad = True
        for m in ops if isinstance(ops, list) else [ops]:
            m = m.to(device) if hasattr(m, 'to') else m  # move model to device
            m.eval() if hasattr(m, 'eval') else None  # set model to eval mode
            m.half() if hasattr(m, 'half') and isinstance(x, torch.Tensor) and x.dtype is torch.float16 else None
            tf, tb, t = 0, 0, [0, 0, 0]  # dt forward, backward
            try:
                from thop import profile as thop_profile
                flops = thop_profile(m, inputs=(x,), verbose=False)[0] / 1E9 * 2  # GFLOPs
            except Exception:
                flops = 0
            try:
                for _ in range(n):
                    t[0] = time_sync()
                    y = m(x)
                    t[1] = time_sync()
                    try:
                        _ = y.sum().backward()
                        t[2] = time_sync()
                    except Exception:  # no backward method
                        t[2] = t[1]
                    tf += t[1] - t[0]
                    tb += t[2] - t[1]
                mem = torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0  # (GB)
                s_in = tuple(x.shape) if isinstance(x, torch.Tensor) else 'list'
                s_out = tuple(y.shape) if isinstance(y, torch.Tensor) else 'list'
                p = sum(list(x.numel() for x in m.parameters())) if isinstance(m, nn.Module) else 0  # parameters
                LOGGER.info(f'{p:12}{flops:12.4g}{mem:16.4g}{tf * 1000 / n:16.4g}{tb * 1000 / n:16.4g}'
                            f'{str(s_in):>24s}{str(s_out):>24s}')
                results.append([p, flops, mem, tf, tb])
            except Exception as e:
                LOGGER.info(e)
                results.append(None)
            torch.cuda.empty_cache()
    return results


def is_colab():
    # Check if running in Google Colab environment
    return 'COLAB_GPU' in os.environ


def is_kaggle():
    # Check if running in Kaggle environment
    return os.environ.get('USER', '') == 'kaggle' and os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '') == 'Interactive'


def is_docker() -> bool:
    """Check if the process is running inside a Docker container."""
    return Path('/.dockerenv').exists() or Path('/proc/1/cgroup').read_text().find('docker') > -1


def is_pip():
    # Check if installed with pip from PyPI
    return 'site-packages' in Path(__file__).resolve().parts


def is_writeable(dir):
    # Check if directory is writeable
    return os.access(dir, os.W_OK)


def user_config_dir(dir='Ultralytics', env_var='YOLOV5_CONFIG_DIR'):
    # Return path to user configuration directory
    if os.getenv(env_var):
        path = Path(os.environ[env_var])
    else:
        path = Path.home() / '.config' / dir

    # Create directory if it does not exist
    path.mkdir(parents=True, exist_ok=True)

    return path


def pandas_config(pd):
    # Modifies pandas settings to increase row width and prevent ellipses truncation
    pd.options.display.max_rows = 10
    pd.options.display.max_columns = 10
    pd.options.display.width = 1000
    pd.options.display.precision = 5
    pd.options.display.float_format = '{:,.5f}'.format  # Remove scientific notation
    # pd.set_option('display.max_colwidth', None)  # Prevent column truncation


def log_imgs_wandb(loggers, imgs, pred, paths, epoch):
    # Log images to wandb
    if loggers and loggers.wandb and loggers.wandb.plot_images:
        imgs = imgs.cpu().float().numpy()
        pred = pred.cpu().float().numpy()
        loggers.wandb.log_images(imgs, pred, paths, epoch)


def output_to_target(output):
    # Convert model output to target format [batch_id, class_id, x, y, w, h, conf]
    targets = []
    for i, o in enumerate(output):
        for *box, conf, cls in o:
            targets.append([i, cls, *list(*xyxy2xywh(np.array(box)[None])), conf])
    return np.array(targets)


def increment_path(path, exist_ok=False, sep='', mkdir=False):
    # Increment file or directory path, i.e. runs/exp --> runs/exp{sep}2, runs/exp{sep}3, ... etc.
    path = Path(path)  # os-agnostic
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(''), path.suffix) if path.is_file() else (path, '')

        # Method 1
        for n in range(2, 9999):
            p = f'{path}{sep}{n}{suffix}'  # increment path
            if not os.path.exists(p):  #
                break
        path = Path(p)

        # Method 2 (deprecated)
        # dirs = glob.glob(f"{path}{sep}*")  # similar paths
        # matches = [re.search(rf"{path.stem}{sep}(\d+)", d) for d in dirs]
        # i = [int(m.groups()[0]) for m in matches if m]  # indices
        # n = max(i) + 1 if i else 2  # increment number
        # path = Path(f"{path}{sep}{n}{suffix}")  # increment path

    if mkdir:
        path.mkdir(parents=True, exist_ok=True)  # make directory

    return path


# OpenCV Multilanguage-friendly functions ------------------------------------------------------------------------------------
imshow_ = cv2.imshow  # copy to avoid recursion errors


def imread(filename, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(filename, np.uint8), flags)


def imwrite(filename, img):
    try:
        cv2.imencode(Path(filename).suffix, img)[1].tofile(filename)
        return True
    except Exception:
        return False


def imshow(path, im):
    imshow_(path.encode('unicode_escape').decode(), im)


if Path(inspect.stack()[0].filename).parent.parent.as_posix() not in sys.path:
    # Add yolov5/ to path for external script usage, i.e. main(model='yolov5s.pt')
    sys.path.append(Path(inspect.stack()[0].filename).parent.parent.as_posix())