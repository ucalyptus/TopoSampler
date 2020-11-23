import torch
from models import abstract
import config
import utils
import pathlib
import losses

conf = config.Config()
global_prefix = pathlib.Path(__file__).stem


class Generator(abstract.Module):
  prefix = global_prefix

  def __init__(self):
    super(Generator, self).__init__(
        _type='%s.generator' % Generator.prefix)
    self.confs = conf.models
    for key in self.type.split('.'):
      self.confs = self.confs[key]
    input_dim = self.confs.dims.zdim
    self.attrs = []
    for key, value in self.confs.arch.items():
      if key.lower().startswith('dense'):
        attr = torch.nn.Linear(input_dim, value)
        if input_dim == input_dim: # For experimental purposes
          attr = torch.nn.utils.spectral_norm(attr)  # Lipschitz Constraining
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
    x = (x - x.min() / (x.max() - x.min())) * 2 - 1
    return x


class Discriminator(abstract.Module):
  prefix = global_prefix

  def __init__(self):
    super(Discriminator, self).__init__(
        _type='%s.discriminator' % Discriminator.prefix)
    self.confs = conf.models
    for key in self.type.split('.'):
      self.confs = self.confs[key]
    input_dim = self.confs.dims.input_dim
    self.attrs = []
    loss_type = losses.GANLoss(conf.train.gan_loss)
    for key, value in self.confs.arch.items():
      if key.lower().startswith('dense'):
        attr = torch.nn.Linear(input_dim, value)
        input_dim = value
      elif loss_type == losses.GANLoss.EMD \
           and key.lower().startswith("sigm"):
        continue
      else:
        attr = utils.get_layer(key)(value) \
            if value is not None \
            else utils.get_layer(key)()
      setattr(self, key, attr)
      self.attrs.append(key)

  def forward(self, inputs):
    x = inputs.view([inputs.size(0), -1])
    for attr in self.attrs:
      layer = getattr(self, attr)
      assert(callable(layer))
      x = layer(x)
    return x
