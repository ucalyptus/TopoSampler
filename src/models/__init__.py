from models.imports import *
from models.abstract import ModelRegister
import config

#conf = config.Config().models


def load_model(name, usenl=True):
  generator = ModelRegister.instances.get("%s.generator" % name)
  discriminator = ModelRegister.instances.get("%s.discriminator" % name)
  def noise_layer(): return None
  if usenl:
    noise_layer = ModelRegister.instances.get("noise_layer", noise_layer)
  return generator(), discriminator(), noise_layer()
