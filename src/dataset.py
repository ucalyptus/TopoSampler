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
  setattr(train_loader, "length", len(train_mnist))
  test_loader = torch.utils.data.DataLoader(
      test_mnist,
      conf.train.batch,
      shuffle=True)
  setattr(test_loader, "length", len(test_mnist))
  return train_loader, test_loader

_DATASETS = {
    "mnist": load_mnist,
    "spheres": None,
}

