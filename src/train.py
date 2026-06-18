import torch
import torchvision
import pathlib
import losses
import config
import utils


class Trainer:
  def __init__(self, G, D, nl=None):
    self.conf = config.Config()
    self.gen = G
    self.disc = D
    self.nl = nl
    self.utils = utils.TrainUtils(
        self.conf.train.exptid, self.conf.train.exptroot,
        store_latest=bool(self.conf.train.store_latest))
    self.tb = self.utils.tbwriter
    pathlib.Path("anim").mkdir(exist_ok=True)
    self.bs = self.conf.train.batch
    self._tepochs = self.conf.train.epochs
    lips_type = utils.LConstraint(self.conf.train.lips_type)
    loss_type = losses.GANLoss(self.conf.train.gan_loss)
    self._gen_loss_fn = losses.genloss(loss_type)
    self._disc_loss_fn = losses.discloss(
        loss_type,
        self.disc,
        utils.lipschitz_constraint(self.disc, lips_type),
        self.conf.train.grad_pen_weight or 0,
        bool(self.conf.train.noisy_labels))

    self._topo_loss_fn = lambda *args: (torch.zeros(1)
                                        .float().cuda()
                                        .requires_grad_(True))

    self.gen_opt = torch.optim.Adam(
        self.gen.parameters(), self.conf.train.gen_lr)
    self.disc_opt = torch.optim.Adam(
        self.disc.parameters(), self.conf.train.disc_lr)
    
    # Define one more tensors which are to be kept track of
    # any tensor defined here should be only updated only by
    # updating the Tensor.data property. It shouldn't be reassigned
    # Defining a property and using that would be better

    self._cepoch = torch.tensor(0)

    tobecheckpointed = dict(
      gen=self.gen,
      disc=self.disc,
      current_epoch=self._cepoch
    )
    if self.conf.train.rips_loss and self.conf.train.use_nl:
      assert isinstance(self.nl, torch.nn.Module) and hasattr(self.nl, "scale")
      self._topo_loss_fn = losses.sigloss(self.nl.scale)
      self.topo_opt = torch.optim.Adam(
          self.nl.parameters(), self.conf.train.topo_lr)
      tobecheckpointed['nl'] = self.nl
    # Initiate Checkpoints
    self.utils.initcheckpoint(**tobecheckpointed)

    self.reload = self.utils.loadlastcheckpoint
  @property
  def epoch(self):
    return int(self._cepoch.data)

  @epoch.setter
  def epoch(self, value):
    self._cepoch.data = torch.tensor(value)

  def noise(self):
    outdim = self.conf.models.noise_layer.dims.outdim
    indim = self.conf.models.noise_layer.dims.zdim
    if not isinstance(self.nl, torch.nn.Module):
      rand = torch.randn(self.bs, outdim).cuda()
    else:
      rand = self.nl(torch.randn(self.bs, indim).cuda())
    return rand

  def gentrain_step(self, real):
    self.gen.zero_grad()
    if hasattr(self.nl, "zero_grad"):
      self.nl.zero_grad()
    real_size = real.shape[1:]
    noise = self.noise()
    fake = self.gen(noise)
    fake_score = self.disc(fake)
    gen_loss = self._gen_loss_fn(fake_score)
    topo_loss = self._topo_loss_fn(noise, real)
    fake_images = fake[:min(self.bs, 25)]
    fake_images = fake_images.view([-1] + list(real_size))
    if fake_images[0].ndim == 2:
      fake_images = fake_images.unsqueeze(1)
    grid = torchvision.utils.make_grid(
            fake_images,
            normalize=True,
            value_range=(-1, 1),
            nrow=int(min(self.bs, 25)**0.5))
    self.tb.add_image("%s/gen_out" % self.utils.exptid, grid, self.utils.peek)
    self.tb.add_scalar("%s/gen_loss" % self.utils.exptid,
                       gen_loss, self.utils.peek)
    if self.conf.train.rips_loss and self.nl is not None:
      self.tb.add_scalar("%s/topo_loss" % self.utils.exptid,
                         self.conf.train.topo_weight * topo_loss,
                         self.utils.peek)
      self.tb.add_scalar("%s/scale" % self.utils.exptid, self.nl.scale, self.utils.peek)
    total_loss = (gen_loss + self.conf.train.topo_weight * topo_loss)
    total_loss.backward()
    self.gen_opt.step()
    torchvision.utils.save_image(grid, "anim/anim-%08d.jpg" % self.utils.peek)
    if hasattr(self, "topo_opt"):
      self.topo_opt.step()
    return total_loss.data.item()

  def disctrain_step(self, real):
    self.disc.zero_grad()
    noise = self.noise().detach()
    fake = self.gen(noise).detach()
    disc_loss, pen_weight = self._disc_loss_fn(fake, real)
    self.tb.add_scalar("%s/disc_loss" % self.utils.exptid,
                       disc_loss, self.utils.peek)
    if pen_weight is not None:
      self.tb.add_scalar("%s/disc_pen" % self.utils.exptid,
                         pen_weight, self.utils.peek)
    total_loss = disc_loss + (pen_weight if pen_weight else 0)
    total_loss.backward()
    self.disc_opt.step()
    return total_loss.data.item()
