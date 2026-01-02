import jittor as jt
from jittor import nn

class LitEma(nn.Module):
    def __init__(self, model: nn.Module, decay=0.9999, use_num_updates=True):
        super().__init__()
        if decay < 0.0 or decay > 1.0:
            raise ValueError('Decay must be between 0 and 1')
        
        self.m_name2s_name = {}

        with jt.no_grad():
            self.decay = jt.float32(decay)
            self.num_updates = jt.int32(0) if use_num_updates else jt.int32(-1)

        for name, v in model.named_parameters():
            if not v.is_stop_grad():
                s_name = name.replace('.', '_')
                self.m_name2s_name.update({name: s_name})
                shadow_param = v.clone().stop_grad()
                setattr(self, s_name, shadow_param)
        
        self.collected_params = []
        
    def execute(self, model: nn.Module):
        decay = self.decay

        if self.num_updates.data[0] >= 0:
            self.num_updates += 1
            decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

        one_minus_decay = 1.0 - decay

        with jt.no_grad():
            m_param = dict(model.named_parameters())
            shadow_params: dict[str, jt.Var] = {}
            for key in self.m_name2s_name:
                sname = self.m_name2s_name[key]
                shadow_params[sname] = getattr(self, sname)

            for key in m_param:
                if not m_param[key].is_stop_grad():
                    sname = self.m_name2s_name[key]
                    shadow_param = shadow_params[sname]
                    shadow_param.update(
                        shadow_param - one_minus_decay * (shadow_param - m_param[key])
                    )
                else:
                    assert not key in self.m_name2s_name

    def copy_to(self, model: nn.Module):
        m_param = dict(model.named_parameters())        
        with jt.no_grad():
            for key in m_param:
                if m_param[key].requires_grad:
                    shadow_param = getattr(self, self.m_name2s_name[key])
                    m_param[key].update(shadow_param)
                else:
                    assert key not in self.m_name2s_name

    def store(self, parameters):
        self.collected_params = [param.clone() for param in parameters]

    def restore(self, parameters):
        with jt.no_grad():
            for c_param, param in zip(self.collected_params, parameters):
                param.update(c_param)
