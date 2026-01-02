import copy
from typing import Any, Dict, Optional

import jittor as jt

from ...log_service import print_log
from .jt_utils import get_total_param, get_total_param_sum, get_unit


def singleton(class_):
    instances = {}
    def getinstance(*args, **kwargs):
        if class_ not in instances:
            instances[class_] = class_(*args, **kwargs)
        return instances[class_]
    return getinstance


def _as_shape(x) -> Optional[tuple]:
    """Best-effort: return shape tuple for jt.Var / torch.Tensor / np.ndarray / list."""
    if hasattr(x, "shape"):
        try:
            return tuple(x.shape)
        except Exception:
            return None
    return None


def _strict_load_state_dict(net: jt.Module, sd: Dict[str, Any], strict: bool = True) -> None:
    """
    Jittor 的 load_state_dict/load_parameters 本身会“尽量加载 + 打日志、不抛异常”。
    如果你希望像 PyTorch strict=True 那样强校验，这里做一个手动检查后再调用 net.load_state_dict。
    """
    if not strict:
        net.load_state_dict(sd)
        return

    net_sd = net.state_dict()  # dict[str, jt.Var]  :contentReference[oaicite:3]{index=3}
    net_keys = set(net_sd.keys())
    sd_keys = set(sd.keys())

    missing = sorted(net_keys - sd_keys)
    unexpected = sorted(sd_keys - net_keys)
    if missing or unexpected:
        raise KeyError(
            "Strict load failed:\n"
            f"  missing keys: {missing[:50]}{' ...' if len(missing) > 50 else ''}\n"
            f"  unexpected keys: {unexpected[:50]}{' ...' if len(unexpected) > 50 else ''}"
        )

    # shape check
    bad_shapes = []
    for k in net_keys:
        a = _as_shape(net_sd[k])
        b = _as_shape(sd[k])
        if (a is not None) and (b is not None) and (a != b):
            bad_shapes.append((k, a, b))
    if bad_shapes:
        k, a, b = bad_shapes[0]
        raise ValueError(
            f"Strict load failed due to shape mismatch, e.g.\n"
            f"  key={k}, expected={a}, got={b}\n"
            f"  total mismatched={len(bad_shapes)}"
        )

    # 通过校验后加载；Jittor 在内部会把 torch tensor 等转换成 jt.array 再 update :contentReference[oaicite:4]{index=4}
    net.load_state_dict(sd)


def preprocess_model_args(args):
    """
    - layer_units: 用 get_unit() 将字符串映射成对应的 layer/unit
    - backbone: 用 get_model() 构建 backbone
    """
    args = copy.deepcopy(args)
    if 'layer_units' in args:
        args.layer_units = [get_unit()(i) for i in args.layer_units]
    if 'backbone' in args:
        args.backbone = get_model()(args.backbone)
    return args


@singleton
class get_model(object):
    def __init__(self):
        self.model = {}

    def register(self, model, name: str):
        self.model[name] = model

    def __call__(self, cfg, verbose: bool = True):
        """
        Construct model based on the config.
        cfg 约定：
          - cfg.type: str
          - cfg.args: dict / AttrDict
          - cfg.get(key, default)
          - 可选：cfg.ckpt / cfg.pth / cfg.hfm
        """
        t = cfg.type

        # 保持你的“触发注册 side-effect import”逻辑
        if t.find('ldm') == 0:
            from .. import ldm
        elif t == 'autoencoderkl':
            from .. import autokl
        elif (t.find('clip') == 0) or (t.find('openclip') == 0):
            # Jittor backend: use jt_clip adapters (torch transformers -> jt.Var)
            from .. import jt_clip
        elif t.find('vd') == 0:
            from .. import jt_vd
        elif t.find('openai_unet') == 0:
            from .. import jt_openaimodel
        elif t.find('optimus') == 0:
            from .. import optimus

        args = preprocess_model_args(cfg.args)
        net = self.model[t](**args)

        strict_sd = cfg.get('strict_sd', True)

        # ---- load weights ----
        if 'ckpt' in cfg:
            # 典型：PyTorch Lightning / diffusion repo 的 ckpt: {"state_dict": ...}
            # 用 torch.load 读出来，再交给 Jittor 的 load_state_dict（它能接 torch tensor） :contentReference[oaicite:5]{index=5}
            import torch
            map_location = cfg.get('map_location', 'cpu')
            checkpoint = torch.load(cfg.ckpt, map_location=map_location)
            sd = checkpoint.get('state_dict', checkpoint)
            _strict_load_state_dict(net, sd, strict=strict_sd)
            if verbose:
                print_log(f'Load ckpt from {cfg.ckpt}')

        elif 'pth' in cfg:
            # Jittor 官方说明：Module.load 支持从 PyTorch .pth 文件加载 state_dict :contentReference[oaicite:6]{index=6}
            # 但 Module.load 不提供 strict 选项；所以 strict=True 时走手动 strict 校验。
            if strict_sd:
                import torch
                map_location = cfg.get('map_location', 'cpu')
                sd = torch.load(cfg.pth, map_location=map_location)
                _strict_load_state_dict(net, sd, strict=True)
            else:
                net.load(cfg.pth)  # 直接用 Jittor 的官方 load :contentReference[oaicite:7]{index=7}
            if verbose:
                print_log(f'Load pth from {cfg.pth}')

        elif 'hfm' in cfg:
            # HuggingFace 下载一般是 torch 存的权重文件
            from huggingface_hub import hf_hub_download
            import torch

            repo_id, filename = cfg.hfm[0], cfg.hfm[1]
            temppath = hf_hub_download(repo_id, filename)
            map_location = cfg.get('map_location', 'cpu')
            sd = torch.load(temppath, map_location=map_location)
            _strict_load_state_dict(net, sd, strict=strict_sd)

            if verbose:
                print_log(f'Load hfm from {repo_id}/{filename}')

        # ---- display stats ----
        if verbose:
            print_log(
                'Load {} with total {} parameters, {:.3f} parameter sum.'.format(
                    t, get_total_param(net), get_total_param_sum(net)
                )
            )

        return net


def register(name: str):
    def wrapper(class_):
        get_model().register(class_, name)
        return class_
    return wrapper
