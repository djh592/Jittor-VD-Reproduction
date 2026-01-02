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
        # 对应 torch.optim.SGD/Adam/AdamW
        self.register(optim.SGD,  "sgd")
        self.register(optim.Adam, "adam")
        self.register(optim.AdamW,"adamw")

    def register(self, optim_cls, name: str):
        self.optimizer[name] = optim_cls

    def __call__(self, net, cfg):
        """
        Args:
            net: jittor.Module 或包装器(可能有 .module)
            cfg: 形如 cfg.type / cfg.args 的对象，或 dict: {"type": "...", "args": {...}}
        """
        if cfg is None:
            return None

        # 兼容 cfg 是对象或 dict
        if isinstance(cfg, dict):
            t = cfg.get("type", None)
            cfg_args = cfg.get("args", {}) or {}
        else:
            t = getattr(cfg, "type", None)
            cfg_args = getattr(cfg, "args", {}) or {}

        if t is None:
            raise ValueError("cfg.type is required (e.g., 'sgd'/'adam'/'adamw')")

        # 兼容“包装模型”：如果有 net.module 就取内部模型（类似 torch DDP/DataParallel）
        netm = getattr(net, "module", net)

        # 如果模型定义了 parameter_group: dict[group_name] = Module/Var 或 list[Module/Var]
        pg = getattr(netm, "parameter_group", None)

        if pg is not None:
            params = []
            for group_name, module_or_para in pg.items():
                if not isinstance(module_or_para, list):
                    module_or_para = [module_or_para]

                grouped_params = []
                for mi in module_or_para:
                    # 如果是 module：取它的 parameters；否则当作单个参数 Var
                    if hasattr(mi, "parameters") and callable(mi.parameters):
                        grouped_params.extend(list(mi.parameters()))
                    else:
                        grouped_params.append(mi)

                # Jittor Optimizer 接受 list[dict] 作为参数组（dict 至少需要 'params'）:contentReference[oaicite:1]{index=1}
                params.append({
                    "params": grouped_params,
                    "name": group_name,  # 额外字段不会影响 Optimizer（只是保留信息）
                })
        else:
            params = list(netm.parameters())

        # PyTorch 版写 lr=0 并用 cfg.args 覆盖；在 Python 里如果 cfg_args 也含 lr，会重复传参报错
        # 所以这里手动合并：
        lr = cfg_args.pop("lr", 0.0)
        optim_cls = self.optimizer[t]
        return optim_cls(params, lr=lr, **cfg_args)
