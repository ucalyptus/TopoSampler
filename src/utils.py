import uuid
import torch
import functools
import numpy as np
import absl.logging
import torch.utils.tensorboard
import pathlib
import shutil
import enum
import itertools
import config
import datetime

_LAYER_LOOKUP = {
    'elu': torch.nn.ELU,
    'relu': torch.nn.ReLU,
    'bn1d': torch.nn.BatchNorm1d,
    'bn2d': torch.nn.BatchNorm2d,
    'tanh': torch.nn.Tanh,
    'sigm': torch.nn.Sigmoid,
    'lrelu': torch.nn.LeakyReLU,
    'dropout': torch.nn.Dropout,

}


class LConstraint(enum.Enum):
  NA = 0
  CLIP = 1
  PENALTY = 2
  SPECTRAL = 3


def get_layer(name):
  layername = name.split("_")[0]
  layer_fn = _LAYER_LOOKUP[layername]

  def apply_fn(*args, mean, std):
    obj = layer_fn(*args)
    obj.weight.data.normal_(mean, std)
    if hasattr(obj, "bias"):
      obj.bias.data.fill_(0.0)
    return obj

  if layername.startswith("bn"):
    return functools.partial(apply_fn, mean=1.0, std=0.01)
  return layer_fn

def lipschitz_constraint(D, cons_type=LConstraint.CLIP):
  def clip_fn(*args, **kwargs):
    for param in D.parameters():
      param.data = torch.clip(param.data, -0.1, 0.1)
    return torch.zeros(0).cuda()

  def spectral_fn(*args, **kwargs):
    for child in D.children():
      if not hasattr(child, "weight_u"):
        torch.nn.utils.spectral_norm(child)
    return torch.zeros(0).cuda()

  def penalty_fn(real_samples, fake_samples):
    Tensor = torch.FloatTensor
    if torch.cuda.is_available():
      Tensor = torch.cuda.FloatTensor
    """Calculates the gradient penalty loss for WGAN GP"""
    alpha = Tensor(np.random.random((real_samples.size(0), 1)))
    real_size = real_samples.size()
    real_samples = real_samples.view([real_samples.size(0), -1])
    interpolates = (alpha * real_samples + ((1 - alpha)
                                            * fake_samples))
    interpolates = interpolates.view(real_size).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = torch.autograd.Variable(Tensor(real_samples.shape[0], 1).fill_(
        1.0), requires_grad=False)
    # Get gradient w.r.t. interpolates
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty
  if cons_type == LConstraint.CLIP:
    return clip_fn
  if cons_type == LConstraint.PENALTY:
    return penalty_fn
  if cons_type == LConstraint.SPECTRAL:
    return spectral_fn
  if cons_type == LConstraint.NA:
    return lambda *args, **kwargs: torch.zeros(1).cuda()

class TrainUtils:
  def __init__(self, exptid=None, exptroot=".", store_latest=False):
    self._logger = absl.logging
    self._config = config.Config()
    if not exptid:
      exptid = TrainUtils.newID()
    exptdir = pathlib.Path(exptroot).joinpath("expt-%s" % exptid)
    if exptdir.exists() and not self._config.train.resume:
      exptid = TrainUtils.newID()
      newexptdir = exptdir.parent.joinpath("expt-%s" % exptid)
      self._logger.warning("Expt directory: %s exists! "
                           "creating a new expt directory: %s " %
                           (exptdir, newexptdir))
      exptdir = newexptdir
    self._config.train.exptid = exptid
    self._exptdir = exptdir
    self._exptid = exptid
    self._vars = {}
    self._objects = {}
    self._gcvar = torch.tensor(0).float()
    self._gc = itertools.count()
    tbdir = self.exptdir.joinpath("tblog/")
    tbdir.mkdir(parents=True, exist_ok=True)
    self._ckptdir = self.exptdir.joinpath("checkpoints")
    self._ckptdir.mkdir(exist_ok=True)
    self.ckptpath = lambda: self._ckptdir.joinpath(
            "ckpt-%05d.pth" % (0 if store_latest else self.peek))
    self._tbwriter = torch.utils.tensorboard.SummaryWriter(tbdir)
    self._logger.info("Experiments Directory Initiated. "
                      "Can be found at: %s " % self.exptdir)
    self._config.dump(self._exptdir.joinpath("config.yaml"))
    self.warn = self._logger.warn
    self.debug = self._logger.debug
    self.fatal = self._logger.fatal
    self.info = self._logger.info
    self.log_verbosity = self._logger.set_verbosity
    self.verb_levels = [
        absl.logging.ERROR,
        absl.logging.WARN,
        absl.logging.INFO,
        absl.logging.DEBUG
    ]

  def step(self):
    self._gcvar.data = torch.tensor(next(self._gc)).float()

  @property
  def peek(self):
    return int(self._gcvar.data)

  @property
  def initiated(self):
    return bool(self._objects)

  def initcheckpoint(self, **kwargs):
    assert not self._objects, "Already Initialized"
    kwargs.update({"gc": self._gcvar})
    self._objects.update(kwargs)
    for obj in self._objects.values():
      assert isinstance(obj, torch.Tensor) or \
          isinstance(obj, torch.nn.Module)

  def loadcheckpoint(self, ckptpath):
    states = torch.load(ckptpath)
    try:
      for key, val in self._objects.items():
        if hasattr(val, "load_state_dict"):
          val.load_state_dict(states[key])
        else:
          val.data = states[key]
      self._gc = itertools.count(int(self._gcvar.data) + 1)
      self.info("Checkpoint Loaded Successfully!")
    except Exception as e:
      self.fatal("There was a problem loading checkpoint. "
                "Error: \"%s\"" % e)
      raise

  def loadlastcheckpoint(self):
    last_ckpt = list(self._ckptdir.glob("ckpt-*.pth"))
    if last_ckpt:
      last_ckpt = max(last_ckpt)
      self.info("Last Checkpoint: %s" % last_ckpt.name)
      return self.loadcheckpoint(last_ckpt)
    self.warn("No Last checkpoint found for experiment: \"%s\". "
              "Starting Fresh" % self.exptid)

  def savecheckpoint(self):
    state_dict = {}
    for key, value in self._objects.items():
      if hasattr(value, "state_dict"):
        state_dict[key] = value.state_dict()
      else:
        state_dict[key] = value.data
    self._last_ckpt = self.ckptpath()
    torch.save(state_dict, self._last_ckpt)

  @property
  def tbwriter(self):
    return self._tbwriter

  @property
  def exptdir(self):
    return self._exptdir

  @property
  def exptid(self):
    return self._exptid

  @staticmethod
  def newID():
    return str(uuid.uuid4())

  def shutdown(self):
    self._tbwriter.close()
    
