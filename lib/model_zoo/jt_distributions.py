import jittor as jt
import numpy as np
import torch


class AbstractDistribution:
    def sample(self):
        raise NotImplementedError()

    def mode(self):
        raise NotImplementedError()

class DiracDistribution(AbstractDistribution):
    def __init__(self, value):
        self.value = value

    def sample(self):
        return self.value
    
    def mode(self):
        return self.value
    
class DiagonalGaussianDistribution(AbstractDistribution):
    parameters: jt.Var
    mean: jt.Var
    logvar: jt.Var
    def __init__(self, parameters: jt.Var, deterministic: bool = False):
        self.parameters: jt.Var = parameters
        self.mean, self.logvar = jt.misc.chunk(parameters, 2, dim=1)
        self.logvar = jt.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = jt.exp(0.5 * self.logvar)
        self.var = jt.exp(self.logvar)
        if self.deterministic:
            self.var = jt.zeros_like(self.mean)
            self.std = jt.zeros_like(self.mean)

    def sample(self) -> jt.Var:
        v = self.mean + self.std * jt.randn_like(self.mean)
        return v
    
    def kl(self, other=None) -> jt.Var:
        if self.deterministic:
            return jt.array([0.])
        else:
            if other is None:
                return 0.5 * jt.sum(jt.pow(self.mean, 2)
                                       + self.var - 1.0 - self.logvar,
                                       dim=[1, 2, 3])
            else:
                return 0.5 * jt.sum(
                    jt.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var - 1.0 - self.logvar + other.logvar,
                    dim=[1, 2, 3])

    def nll(self, sample, dims=[1,2,3]):
        if self.deterministic:
            return jt.array([0.])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * jt.sum(
            logtwopi + self.logvar + jt.pow(sample - self.mean, 2) / self.var,
            dim=dims)

    def mode(self):
        return self.mean

def normal_kl(mean1, logvar1, mean2, logvar2):
    var = None
    for obj in (mean1, logvar1, mean2, logvar2):
        if isinstance(obj, jt.Var):
            var = obj
            break
    assert var is not None, "at least one argument must be a Var"

    def as_var(x) -> jt.Var:
        if isinstance(x, jt.Var):
            return x
        return jt.type_as(jt.array(x), var)
    
    logvar1 = as_var(logvar1)
    logvar2 = as_var(logvar2)
    mean1 = as_var(mean1)
    mean2 = as_var(mean2)

    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + jt.exp(logvar1 - logvar2)
        + ((mean1 - mean2) ** 2) * jt.exp(-logvar2)
    )
