import jittor as jt
from jittor import optim
import itertools

def singleton(class_):
    instances = {}
    def getinstance(*args, **kwargs):
        if class_ not in instances:
            instances[class_] = class_(*args, **kwargs)
        return instances[class_]
    return getinstance


@singleton
class get_optimizer(object):
    def __init__(self):
        self.optimizer = {}
        # Mirrors torch.optim.SGD/Adam/AdamW
        self.register(optim.SGD,  "sgd")
        self.register(optim.Adam, "adam")
        self.register(optim.AdamW,"adamw")

    def register(self, optim_cls, name: str):
        self.optimizer[name] = optim_cls

    def __call__(self, net, cfg):
        """
        Args:
            net: a jittor.Module or a wrapper (may have .module)
            cfg: an object with cfg.type / cfg.args, or a dict: {"type": "...", "args": {...}}
        """
        if cfg is None:
            return None

        # Support cfg being either an object or a dict
        if isinstance(cfg, dict):
            t = cfg.get("type", None)
            cfg_args = cfg.get("args", {}) or {}
        else:
            t = getattr(cfg, "type", None)
            cfg_args = getattr(cfg, "args", {}) or {}

        if t is None:
            raise ValueError("cfg.type is required (e.g., 'sgd'/'adam'/'adamw')")

        # Support "wrapped models": if net.module exists, use the underlying module
        # (similar to torch DDP/DataParallel)
        netm = getattr(net, "module", net)

        # If the model defines parameter_group:
        #   dict[group_name] = Module/Var or list[Module/Var]
        pg = getattr(netm, "parameter_group", None)

        if pg is not None:
            params = []
            for group_name, module_or_para in pg.items():
                if not isinstance(module_or_para, list):
                    module_or_para = [module_or_para]

                grouped_params = []
                for mi in module_or_para:
                    # If it's a module: take its parameters; otherwise treat it as a single Var
                    if hasattr(mi, "parameters") and callable(mi.parameters):
                        grouped_params.extend(list(mi.parameters()))
                    else:
                        grouped_params.append(mi)

                # Jittor Optimizer accepts list[dict] as parameter groups
                # (each dict must include at least 'params').
                params.append({
                    "params": grouped_params,
                    "name": group_name,  # Extra fields won't affect Optimizer; kept for metadata
                })
        else:
            params = list(netm.parameters())

        # The PyTorch version passes lr=0 then overrides via cfg.args; in Python, if cfg_args
        # also contains lr, you'd pass lr twice and crash. So we merge manually here.
        lr = cfg_args.pop("lr", 0.0)
        optim_cls = self.optimizer[t]
        return optim_cls(params, lr=lr, **cfg_args)
