import os

# Backend switch:
# - default: torch (original repo behavior)
# - set VD_BACKEND=jittor to route model/optim/sched registries to jt_* implementations
_BACKEND = os.environ.get('VD_BACKEND', 'torch').lower()

if _BACKEND in ('jt', 'jittor'):
	from .common.jt_get_model import get_model
	from .common.jt_get_optimizer import get_optimizer
	from .common.jt_get_scheduler import get_scheduler
	from .common.jt_utils import get_unit
else:
	from .common.get_model import get_model
	from .common.get_optimizer import get_optimizer
	from .common.get_scheduler import get_scheduler
	from .common.utils import get_unit
