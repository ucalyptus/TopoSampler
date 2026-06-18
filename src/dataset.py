import torch
import torchvision
import config
conf = config.Config()

def get_dataset():
  return _DATASETS[conf.dataset.name]()


def load_mnist():
  transform = torchvision.transforms.Compose([
      torchvision.transforms.ToTensor(),
      torchvision.transforms.Normalize((0.5, ), (0.5, ))
  ])
  train_mnist = torchvision.datasets.mnist.MNIST(
      conf.dataset[conf.dataset.name].path,
      transform=transform,
      download=True)
  test_mnist = torchvision.datasets.mnist.MNIST(
      conf.dataset[conf.dataset.name].path,
      train=False,
      transform=transform,
      download=True)
  train_loader = torch.utils.data.DataLoader(
      train_mnist,
      conf.train.batch,
      shuffle=True)
  test_loader = torch.utils.data.DataLoader(
      test_mnist,
      conf.train.batch,
      shuffle=True)
  return train_loader, test_loader

_DATASETS = {
    "mnist": load_mnist,
    "spheres": lambda: (_ for _ in ()).throw(NotImplementedError("spheres dataset not implemented")),
}

