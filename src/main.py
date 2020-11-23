import argparse
import config
import pathlib
import os
import tqdm
import math
import importlib
import torch

def build_parser():
  parser = argparse.ArgumentParser()
  parser.add_argument("-c", "--config", nargs="+",
                      required=True, help="config files")
  parser.add_argument("-i", dest="train.exptid", type=str, help="Set Experiment ID to use")
  parser.add_argument("-r", dest="train.resume", default=False,
                      action="store_true", help="Resume from last checkpoint")
  parser.add_argument("-v", dest="verbosity", default=0,
                      action="count", help="Increase Verbosity")
  parser.add_argument("-l", dest="train.store_latest", default=False, action="store_true", help="Store only the last checkpoint")
  return parser


def main(argv):
  global conf
  traindata, testdata = dataset.get_dataset()
  num_batches = math.ceil(traindata.length / conf.train.batch)
  gen, disc, nl = models.load_model(conf.train.model, conf.train.use_nl)
  trainer = train.Trainer(gen.cuda(), disc.cuda(),
                          nl.cuda() if nl else None)
  verb_level = min(conf.verbosity, len(trainer.utils.verb_levels) - 1)
  trainer.utils.log_verbosity(
    trainer.utils.verb_levels[verb_level]
  )

  # Logging Config and Architecture
  trainer.utils.info("Expt ID: %s" % trainer.utils.exptid)
  trainer.utils.info("Using Configuration: \n%s" % conf.train)
  trainer.utils.info("Generator: %s" % gen)
  trainer.utils.info("Discriminator: %s" % disc)
  if nl is not None:
    trainer.utils.info("Noise Layer: %s" % nl)

  if conf.train.resume:
    trainer.reload()
  epochbar = tqdm.tqdm(total=conf.train.epochs - trainer.epoch + 1)
  while conf.train.epochs >= trainer.epoch:
    batchbar = tqdm.tqdm(traindata, total=num_batches, leave=None)
    batchlossgen = []
    batchlossdisc = []
    for (x, _) in batchbar:
      genloss = trainer.gentrain_step(x.cuda())
      batchlossgen.append(genloss)
      discloss = trainer.disctrain_step(x.cuda())
      batchlossdisc.append(discloss)
      batchbar.set_description("Gen: %f Disc: %f" % (genloss, discloss))
      trainer.utils.step()
    epochbar.update(1)
    batchbar.close()
    trainer.epoch = trainer.epoch + 1
    meangenloss = float(sum(batchlossgen)) / len(batchlossgen)
    meandiscloss = float(sum(batchlossdisc)) / len(batchlossdisc)
    epochbar.set_description("(Mean) Gen: %f Disc: %f" %
                             (meangenloss,
                              meandiscloss))
    trainer.utils.savecheckpoint()


if __name__ == "__main__":
  parser = build_parser()
  argv, _ = parser.parse_known_args()
  conf = config.Config(argv)
  globals().update({"models": importlib.import_module("models")})
  globals().update({"train": importlib.import_module("train")})
  globals().update({"dataset": importlib.import_module("dataset")})
  main(argv)
