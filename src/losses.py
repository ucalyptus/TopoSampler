import torch
import config
import enum
import utils
import absl.logging
try:
  import ripsloss
except Exception as e:
  ripsloss = None
  absl.logging.warn("Rips Loss couldn't be imported."
                    "Running without topological loss function. %s" % e)

class GANLoss(enum.Enum):
  JSD = 1
  EMD = 2


conf = config.Config()

if globals().get("ripsloss"):
  loss_fn = ripsloss.TopoSigNoise(
      match_edges=conf.losses.topo.match_edges, sort_selected=True)
  dist_fn = ripsloss.TopoSigNoise.calcdistmat

_GAN_LOSS = {
    GANLoss.EMD: "wgan_fn",
    GANLoss.JSD: "jsd_fn"
}


def sigloss(scale):
  def sigloss_fn(output, x):
    if not torch.cuda.is_available():
      raise Exception("Rips Filteration uses Ripser++, " \
                      "which in turns needs a CUDA " \
                      "compatible device to operate.")
    dist_out = dist_fn(output.view(output.size(0), -1)) / scale
    if torch.cuda.is_available():
      x = x.cuda()
    dist_x = dist_fn(x.view(output.size(0), -1))
    if x.ndim == 4:
      _, c, h, w = x.shape
      norm = (2**2 * c * h * w) ** 0.5
      dist_x = dist_x / float(norm)
    else:
      dist_x = dist_x / (dist_x.max() + 1e-8)
    loss = loss_fn(dist_out, dist_x)
    loss = loss / x.shape[0]
    return loss
  return sigloss_fn


def genloss(loss_type):
  bce_criterion = torch.nn.functional.binary_cross_entropy

  def wgan_fn(fake):
    return -torch.mean(fake)

  def jsd_fn(fake):
    labels = torch.ones(fake.size(0), 1)
    if torch.cuda.is_available():
      labels = labels.cuda()
    return bce_criterion(fake, labels)
  return locals()[_GAN_LOSS[loss_type]]


def discloss(loss_type, disc, grad_pen_fn=None, pen_weight=10., noisy_labels=False):
  bce_criterion = torch.nn.functional.binary_cross_entropy
  def jsd_fn(fake, real):
    fake = disc(fake)
    real = disc(real)
    real_labels = torch.ones(real.size(0), 1)
    fake_labels = torch.ones(fake.size(0), 1)
    if noisy_labels:
      real_labels = real_labels * torch.distributions.uniform.Uniform(0.9, 1).sample()
      fake_labels = fake_labels * torch.distributions.uniform.Uniform(0, 0.1).sample()
    else:
      fake_labels = torch.zeros_like(fake_labels)
    if torch.cuda.is_available():
      real_labels = real_labels.cuda()
      fake_labels = fake_labels.cuda()
    fake_loss = bce_criterion(fake, fake_labels)
    real_loss = bce_criterion(real, real_labels)
    return fake_loss + real_loss, None

  def wgan_fn(fake, real):
    grad_pen = pen_weight * grad_pen_fn(real, fake)
    real = disc(real)
    fake = disc(fake)
    return -torch.mean(real) + torch.mean(fake) + grad_pen, grad_pen

  return locals()[_GAN_LOSS[loss_type]]
