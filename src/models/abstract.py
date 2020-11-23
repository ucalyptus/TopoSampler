import re
import config
import torch


class ModelRegister(type):
  instances = {}

  def __init__(cls, *args, **kwargs):
    prefix = "" if not cls.prefix else cls.prefix
    prefix = config.snake_case(prefix)
    class_name = config.snake_case(cls.__name__)
    if prefix:
      class_name = "%s.%s" % (prefix, class_name)
    if class_name not in ModelRegister.instances and cls.prefix is not None:
      ModelRegister.instances[class_name] = cls


class Module(torch.nn.Module, metaclass=ModelRegister):
  prefix = None

  def __init__(self, _type='BaseModule', *args, **kwargs):
    super(Module, self).__init__(*args, **kwargs)
    self._type = _type

  @property
  def type(self):
    return self._type
