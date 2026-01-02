import timeit
import numpy as np
import os
import os.path as osp
import shutil
import copy

import jittor as jt

from .jt_cfg_holder import cfg_unique_holder as cfguh
from . import sync

print_console_local_rank0_only = True


def print_log(*console_info):
    local_rank = sync.get_rank('local')
    if print_console_local_rank0_only and (local_rank != 0):
        return

    console_info = [str(i) for i in console_info]
    console_info = ' '.join(console_info)
    print(console_info)

    # 只让 rank0 写文件
    if local_rank != 0:
        return

    log_file = None
    try:
        log_file = cfguh().cfg.train.log_file
    except:
        try:
            log_file = cfguh().cfg.eval.log_file
        except:
            return

    if log_file is not None:
        with open(log_file, 'a') as f:
            f.write(console_info + '\n')


def _try_all_reduce_sum(x: jt.Var, world_size: int) -> jt.Var:
    """
    Best-effort all-reduce SUM for Jittor.
    - If jt.mpi is available, use jt.mpi.all_reduce.
    - Else, fall back to identity (single process).
    """
    try:
        # jittor.mpi only works when launched with MPI
        import jittor.mpi as mpi
        # mpi.all_reduce returns reduced tensor
        y = mpi.all_reduce(x, op=mpi.SUM)
        return y
    except Exception:
        # no distributed backend
        return x


class distributed_log_manager(object):
    def __init__(self):
        self.sum = {}
        self.cnt = {}
        self.time_check = timeit.default_timer()

        cfgt = cfguh().cfg.train
        use_tensorboard = getattr(cfgt, 'log_tensorboard', False)

        self.ddp = sync.is_ddp()
        self.rank = sync.get_rank('local')
        self.world_size = sync.get_world_size('local')

        self.tb = None
        if use_tensorboard and (self.rank == 0):
            import tensorboardX
            monitoring_dir = osp.join(cfguh().cfg.train.log_dir, 'tensorboard')
            self.tb = tensorboardX.SummaryWriter(osp.join(monitoring_dir))

    def accumulate(self, n, **data):
        if n < 0:
            raise ValueError

        for itemn, di in data.items():
            # di 可能是 float / np / jt.Var，都允许；统一成 float 进行累加最稳
            if isinstance(di, jt.Var):
                di_val = float(di.item())
            else:
                di_val = float(di)

            if itemn in self.sum:
                self.sum[itemn] += di_val * n
                self.cnt[itemn] += n
            else:
                self.sum[itemn] = di_val * n
                self.cnt[itemn] = n

    def get_mean_value_dict(self):
        keys = sorted(self.sum.keys())
        value_gather = [self.sum[k] / self.cnt[k] for k in keys]

        # torch.FloatTensor(...) -> jt.array(...).float32()
        value_tensor = jt.array(value_gather).float32()

        if self.ddp and self.world_size > 1:
            # all-reduce SUM then / world_size
            value_tensor = _try_all_reduce_sum(value_tensor, self.world_size)
            value_tensor = value_tensor / float(self.world_size)

        # jt.Var -> python
        value_np = value_tensor.data  # numpy array
        mean = {}
        for i, k in enumerate(keys):
            mean[k] = float(value_np[i])
        return mean

    def tensorboard_log(self, step, data, mode='train', **extra):
        if self.tb is None:
            return

        if mode == 'train':
            self.tb.add_scalar('other/epochn', extra['epochn'], step)
            if 'lr' in extra and extra['lr'] is not None:
                self.tb.add_scalar('other/lr', extra['lr'], step)

            for itemn, di in data.items():
                if itemn.find('loss') == 0:
                    self.tb.add_scalar('loss/' + itemn, di, step)
                elif itemn == 'Loss':
                    self.tb.add_scalar('Loss', di, step)
                else:
                    self.tb.add_scalar('other/' + itemn, di, step)

        elif mode == 'eval':
            if isinstance(data, dict):
                for itemn, di in data.items():
                    self.tb.add_scalar('eval/' + itemn, di, step)
            else:
                self.tb.add_scalar('eval', data, step)

    def train_summary(self, itern, epochn, samplen, lr, tbstep=None):
        console_info = [
            f'Iter:{itern}',
            f'Epoch:{epochn}',
            f'Sample:{samplen}',
        ]

        if lr is not None:
            console_info += [f'LR:{lr:.4E}']

        mean = self.get_mean_value_dict()

        tbstep = itern if tbstep is None else tbstep
        self.tensorboard_log(
            tbstep, mean, mode='train',
            itern=itern, epochn=epochn, lr=lr
        )

        loss = mean.pop('Loss')
        mean_info = [f'Loss:{loss:.4f}'] + [
            f'{k}:{mean[k]:.4f}'
            for k in sorted(mean.keys())
            if k.find('loss') == 0
        ]

        console_info += mean_info
        console_info.append(f'Time:{timeit.default_timer() - self.time_check:.2f}s')
        return ' , '.join(console_info)

    def clear(self):
        self.sum = {}
        self.cnt = {}
        self.time_check = timeit.default_timer()

    def tensorboard_close(self):
        if self.tb is not None:
            self.tb.close()


# ----- also include some small utils -----

def jt_to_numpy(*argv):
    """
    Jittor version of torch_to_numpy.
    - jt.Var -> numpy via .data
    """
    if len(argv) > 1:
        data = list(argv)
    else:
        data = argv[0]

    if isinstance(data, jt.Var):
        return data.data

    elif isinstance(data, (list, tuple)):
        return [jt_to_numpy(di) for di in data]

    elif isinstance(data, dict):
        return {k: jt_to_numpy(v) for k, v in data.items()}

    else:
        return data