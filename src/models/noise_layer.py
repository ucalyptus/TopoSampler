import torch
from models import abstract
import config
import utils
import pathlib

conf = config.Config().models
global_prefix = '' #pathlib.Path(__file__).stem

class NoiseLayer(abstract.Module):
  prefix = global_prefix

  def __init__(self):
    super(NoiseLayer, self).__init__(_type='noise_layer')
    self.confs = conf[self.type]
    input_dim = self.confs.dims.zdim
    self.scale = torch.nn.Parameter(torch.ones(1))
    self.attrs = []
    for key, value in self.confs.arch.items():
      if key.lower().startswith('dense'):
        attr = torch.nn.Linear(input_dim, value)
        input_dim = value
      else:
        attr = utils.get_layer(key)(value) \
            if value is not None \
            else utils.get_layer(key)()
      setattr(self, key, attr)
      self.attrs.append(key)

  def forward(self, inputs):
    x = inputs
    for attr in self.attrs:
      layer = getattr(self, attr)
      assert(callable(layer))
      x = layer(x)
    return x
