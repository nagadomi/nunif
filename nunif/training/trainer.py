import argparse
import inspect
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from multiprocessing import cpu_count
from os import path

import torch
import torch.optim as optim
import torch.optim.swa_utils as swa_utils
from torch.optim.lr_scheduler import ChainedScheduler, ConstantLR, CosineAnnealingWarmRestarts, MultiStepLR, StepLR

from ..device import create_device
from ..initializer import gc_collect, set_seed
from ..models import create_model, load_model, save_model
from ..optim import Lion
from .cosine_wd import (
    CosineAnnealingWarmRestartsWithFixedWeightDecay,
    CosineAnnealingWarmRestartsWithScheduledWeightDecay,
)
from .weight_decay_config import configure_adamw, configure_muon, configure_optim_groups

try:
    import schedulefree
except ModuleNotFoundError:
    schedulefree = None


class Trainer(ABC):
    def __init__(self, args):
        self.args = args
        self.initialized = False
        self.runtime_id = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M%S")

    def initialize(self):
        if self.initialized:
            return
        self.initialized = True
        self.device = create_device(self.args.gpu)
        os.makedirs(self.args.model_dir, exist_ok=True)
        set_seed(self.args.seed)

        self.model = self.create_model()
        self.setup_model()
        if self.args.checkpoint_file is not None:
            self.load_initial_parameters(self.args.checkpoint_file)

        self.adjust_num_samples()
        self.train_loader = self.create_dataloader(type="train")
        self.eval_loader = self.create_dataloader(type="eval")
        self.best_model_filename = self.create_best_model_filename()
        self.epoch = 1
        self.start_epoch = 1
        self.best_loss = 1000000000
        self.optimizers = self.create_optimizers()
        self.schedulers = self.create_schedulers(self.optimizers)
        self.grad_scalers = self.create_grad_scalers()
        if self.args.resume:
            self.resume()
        self.env = self.create_env()
        self.env.trainer = self

        if self.amp_is_enabled():
            self.env.enable_amp()
        self.env.set_amp_dtype(self.get_amp_dtype())
        self.log_fp = open(path.join(self.args.model_dir, f"loss_{self.runtime_id}.csv"), mode="w")

        if self.args.ema_model:
            self.ema_model = swa_utils.AveragedModel(
                self.model, multi_avg_fn=swa_utils.get_ema_multi_avg_fn(self.args.ema_decay)
            )

        self.setup()

    def shutdown(self):
        if self.train_loader is not None:
            del self.train_loader
            self.train_loader = None

        if self.eval_loader is not None:
            del self.eval_loader
            self.eval_loader = None

        if self.log_fp is not None:
            self.log_fp.close()
            self.log_fp = None

    def setup(self):
        pass

    def setup_model(self):
        pass

    def adjust_num_samples(self) -> None:
        num_samples = getattr(self.args, "num_samples", None)
        if not isinstance(num_samples, int) or num_samples <= 0:
            return
        unit = self.args.batch_size * self.args.backward_step
        if unit <= 0 or num_samples % unit == 0:
            return
        new_num_samples = ((num_samples + unit - 1) // unit) * unit
        print(
            f"num_samples: {num_samples} -> {new_num_samples} "
            f"(batch_size={self.args.batch_size}, backward_step={self.args.backward_step})"
        )
        self.args.num_samples = new_num_samples

    def amp_is_enabled(self):
        return not (self.args.disable_amp or self.device.type in {"cpu", "mps"})

    def get_amp_dtype(self) -> torch.dtype:
        return torch.bfloat16 if (self.args.amp_float == "bfloat16" or self.args.gpu[0] < 0) else torch.float16

    def grad_scaler_is_enabled(self) -> bool:
        return self.amp_is_enabled() and self.get_amp_dtype() == torch.float16

    def resume(self):
        latest_checkpoint_filename = self.create_checkpoint_filename()
        _, meta = load_model(latest_checkpoint_filename, model=self.model)
        if not self.args.reset_state:
            if not isinstance(meta["optimizer_state_dict"], (list, tuple)):
                self.optimizers[0].load_state_dict(meta["optimizer_state_dict"])
            else:
                for i, optimizer_state_dict in enumerate(meta["optimizer_state_dict"]):
                    self.optimizers[i].load_state_dict(optimizer_state_dict)
            if not isinstance(meta["scheduler_state_dict"], (list, tuple)):
                self.schedulers[0].load_state_dict(meta["scheduler_state_dict"])
            else:
                for i, scheduler_state_dict in enumerate(meta["scheduler_state_dict"]):
                    self.schedulers[i].load_state_dict(scheduler_state_dict)
            if not isinstance(meta["grad_scaler_state_dict"], (list, tuple)):
                self.grad_scalers[0].load_state_dict(meta["grad_scaler_state_dict"])
            else:
                for i, grad_scaler_state_dict in enumerate(meta["grad_scaler_state_dict"]):
                    self.grad_scalers[i].load_state_dict(grad_scaler_state_dict)
            self.start_epoch = meta["last_epoch"] + 1
            self.best_loss = meta["best_loss"]
        print(f"* load checkpoint from {latest_checkpoint_filename}")
        return meta

    def load_initial_parameters(self, checkpoint_filename):
        _, meta = load_model(checkpoint_filename, model=self.model)
        return meta

    @staticmethod
    def _lr_format(schedulers):
        lrs = []
        for scheduler in schedulers:
            lrs.append("[" + ", ".join([format(lr, ".3g") for lr in scheduler.get_last_lr()]) + "]")
        return "[" + ", ".join(lrs) + "]"

    def fit(self):
        self.initialize()
        try:
            for self.epoch in range(self.start_epoch, self.args.max_epoch + 1):
                print("-" * 64)
                print(f" epoch: {self.epoch}, lr: {self._lr_format(self.schedulers)}")
                print("--\n train")
                for optimizer in self.optimizers:
                    if hasattr(optimizer, "train") and callable(optimizer.train):
                        optimizer.train()
                train_loss = self.env.train(
                    loader=self.train_loader,
                    optimizers=self.optimizers,
                    schedulers=self.schedulers,
                    grad_scalers=self.grad_scalers,
                    backward_step=self.args.backward_step,
                )
                gc_collect()
                for optimizer in self.optimizers:
                    if hasattr(optimizer, "eval") and callable(optimizer.eval):
                        optimizer.eval()
                if not self.args.skip_eval:
                    if self.epoch % self.args.eval_step == 0 or self.epoch == self.args.max_epoch:
                        print("--\n eval")
                        loss = self.env.eval(self.eval_loader)
                        if loss is None:
                            self.save_best_model()
                        elif loss < self.best_loss:
                            print("* best model updated")
                            self.best_loss = loss
                            self.save_best_model()
                    else:
                        self.env.eval_begin()
                else:
                    self.env.eval_begin()
                    self.save_best_model()
                self.save_checkpoint()
                if self.args.save_epoch:
                    self.save_epoch_model()
                try:
                    self.write_log(self.epoch, train_loss, loss)
                except:  # noqa
                    pass
                gc_collect()
        finally:
            self.shutdown()

    def create_model(self):
        if not hasattr(self.args, "arch"):
            raise NotImplementedError("--arch option is not implemented. Add --arch option or override create_model()")
        return create_model(self.args.arch, device_ids=self.args.gpu)

    def create_optimizers(self):
        return [self.create_optimizer(self.model)]

    def create_optimizer(self, model, optimizer_type=None, lr=None, weight_decay=None, adam_beta1=None):
        optimizer_type = optimizer_type or self.args.optimizer
        lr = lr if lr is not None else self.args.learning_rate
        weight_decay = weight_decay if weight_decay is not None else self.args.weight_decay
        adam_beta1 = adam_beta1 if adam_beta1 is not None else self.args.adam_beta1
        num_samples = self.args.num_samples if hasattr(self.args, "num_samples") else 0

        if optimizer_type == "adam":
            return optim.Adam(model.parameters(), lr=lr, betas=(adam_beta1, 0.999))
        elif optimizer_type in {"adamw", "adamw_fused"}:
            return configure_adamw(
                model,
                lr=lr,
                weight_decay=weight_decay,
                betas=(adam_beta1, 0.999),
                fused=True if optimizer_type == "adamw_fused" else None,
            )
        elif optimizer_type in {"muon", "muon_fused"}:
            return configure_muon(
                model,
                lr=lr,
                weight_decay=weight_decay,
                momentum=getattr(self.args, "muon_momentum", 0.95),
                adjust_lr_fn=getattr(self.args, "muon_adjust_lr_fn", "match_rms_adamw"),
                betas=(adam_beta1, 0.999),
                fused=True if optimizer_type == "muon_fused" else None,
            )
        elif optimizer_type == "sgd":
            return optim.SGD(model.parameters(), lr=lr, momentum=self.args.momentum, weight_decay=weight_decay)
        elif optimizer_type == "sgd_schedulefree":
            assert schedulefree is not None
            return schedulefree.SGDScheduleFree(
                model.parameters(),
                lr=lr,
                momentum=self.args.momentum,
                weight_decay=weight_decay,
                warmup_steps=self.args.warmup_epoch * num_samples // (self.args.batch_size * self.args.backward_step),
            )
        elif optimizer_type == "adamw_schedulefree":
            assert schedulefree is not None
            sig = inspect.signature(schedulefree.AdamWScheduleFree)
            kwargs = dict()
            if "inner_momentum" in sig.parameters:
                kwargs.update(dict(inner_momentum=0.9))
            optim_groups = configure_optim_groups(model, weight_decay=weight_decay)
            optimizer = schedulefree.AdamWScheduleFree(
                optim_groups,
                lr=lr,
                betas=(adam_beta1, 0.999),
                weight_decay=0.0,
                warmup_steps=self.args.warmup_epoch * num_samples // (self.args.batch_size * self.args.backward_step),
                **kwargs,
            )
            return optimizer
        elif optimizer_type == "radam_schedulefree":
            assert schedulefree is not None
            return schedulefree.RAdamScheduleFree(model.parameters(), lr=lr, betas=(adam_beta1, 0.999))
        elif optimizer_type == "lion":
            return Lion(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise NotImplementedError(f"optimizer = {optimizer_type}")

    def create_schedulers(self, optimizers):
        if self.args.optimizer in {"sgd_schedulefree", "adamw_schedulefree", "radam_schedulefree"}:
            return []
        else:
            return [self.create_scheduler(optimizer) for optimizer in optimizers]

    def create_scheduler(self, optimizer):
        # TODO: support more schedulers if needed
        if self.args.scheduler == "step":
            if len(self.args.learning_rate_decay_step) == 1:
                scheduler = StepLR(
                    optimizer, step_size=self.args.learning_rate_decay_step[0], gamma=self.args.learning_rate_decay
                )
            else:
                scheduler = MultiStepLR(
                    optimizer, milestones=self.args.learning_rate_decay_step, gamma=self.args.learning_rate_decay
                )
        elif self.args.scheduler in {"cosine", "cosine_wd", "cosine_fixed_wd"}:
            step = self.args.learning_rate_cycles
            if not hasattr(self.args, "original_max_epoch"):
                self.args.original_max_epoch = self.args.max_epoch
            t_0 = self.args.original_max_epoch // step
            old_max_epoch = self.args.original_max_epoch
            # Adjust epoch to keep the final epoch to the minimum LR
            self.args.max_epoch = self.args.original_max_epoch - ((self.args.original_max_epoch % step) + 1)
            print(f"scheduler=cosine: max_epoch: {old_max_epoch} -> {self.args.max_epoch}")
            eta_min = self.args.learning_rate_cosine_min
            if self.args.scheduler == "cosine":
                scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=t_0, eta_min=eta_min)
            elif self.args.scheduler == "cosine_wd":
                scheduler = CosineAnnealingWarmRestartsWithScheduledWeightDecay(
                    optimizer,
                    T_0=t_0,
                    eta_min=eta_min,
                    weight_decay_min=self.args.weight_decay,
                    weight_decay_max=self.args.weight_decay_end,
                )
            elif self.args.scheduler == "cosine_fixed_wd":
                scheduler = CosineAnnealingWarmRestartsWithFixedWeightDecay(optimizer, T_0=t_0, eta_min=eta_min)
        if self.args.warmup_epoch > 0:
            # TODO: `total_iters=self.args.warmup_epoch` does not work correctly,
            # ConstantLR works fine, but does not work correctly when used with ChainedScheduler.
            warmup_scheduler = ConstantLR(
                optimizer,
                factor=self.args.warmup_learning_rate / self.args.learning_rate,
                total_iters=self.args.warmup_epoch,
            )
            scheduler = ChainedScheduler([warmup_scheduler, scheduler])

        return scheduler

    def create_grad_scalers(self):
        return [self.create_grad_scaler()]

    def create_grad_scaler(self):
        if hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler(self.device.type, enabled=self.grad_scaler_is_enabled())
        else:
            return torch.cuda.amp.GradScaler(enabled=self.grad_scaler_is_enabled())

    def create_best_model_filename(self):
        return path.join(self.args.model_dir, f"{self.model.name}.pth")

    def create_checkpoint_filename(self):
        return path.join(self.args.model_dir, f"{self.model.name}.checkpoint.pth")

    def save_checkpoint(self, **kwargs):
        optimizer_state_dict = [optimizer.state_dict() for optimizer in self.optimizers]
        scheduler_state_dict = [scheduler.state_dict() for scheduler in self.schedulers]
        grad_scaler_state_dict = [grad_scaler.state_dict() for grad_scaler in self.grad_scalers]
        model = self.ema_model.module if self.args.ema_model else self.model
        save_model(
            model,
            self.create_checkpoint_filename(),
            train_kwargs=self.args,
            optimizer_state_dict=optimizer_state_dict,
            scheduler_state_dict=scheduler_state_dict,
            grad_scaler_state_dict=grad_scaler_state_dict,
            best_loss=self.best_loss,
            last_epoch=self.epoch,
            **kwargs,
        )

    def save_epoch_model(self):
        backup_model_dir, backup_disable_backup = self.args.model_dir, self.args.disable_backup
        self.args.model_dir = path.join(self.args.model_dir, "epoch", str(self.epoch))
        self.args.disable_backup = True
        self.best_model_filename = self.create_best_model_filename()

        os.makedirs(self.args.model_dir, exist_ok=True)
        self.save_best_model()

        self.args.model_dir, self.args.disable_backup = backup_model_dir, backup_disable_backup
        self.best_model_filename = self.create_best_model_filename()

    def save_best_model(self):
        model = self.ema_model.module if self.args.ema_model else self.model
        save_model(model, self.best_model_filename)
        if not self.args.disable_backup:
            # backup file per runtime
            backup_file = f"{path.splitext(self.best_model_filename)[0]}.{self.runtime_id}.pth.bk"
            save_model(model, backup_file)

    def write_log(self, epoch, train_loss, eval_loss):
        def to_float(loss):
            if loss is None:
                return 0
            elif isinstance(loss, (list, tuple)):
                return sum([to_float(v) for v in loss]) / (len(loss) + 1e-6)
            elif torch.is_tensor(loss):
                return loss.detach().float().mean().item()
            else:
                try:
                    return float(loss)
                except ValueError:
                    return 0

        train_loss = to_float(train_loss)
        eval_loss = to_float(eval_loss)
        self.log_fp.write(f"{epoch},{train_loss},{eval_loss}\n")
        self.log_fp.flush()

    @abstractmethod
    def create_dataloader(self, type):
        assert type in {"train", "eval"}

    @abstractmethod
    def create_env(self):
        pass


def create_trainer_default_parser():
    parser = argparse.ArgumentParser(add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    num_workers = min(cpu_count() - 2, 8)
    if not num_workers > 0:
        num_workers = cpu_count()

    parser.add_argument(
        "--data-dir",
        "-i",
        type=str,
        required=True,
        help="input training data directory that created by `create_training_data` command",
    )
    parser.add_argument("--model-dir", type=str, required=True, help="output directory for trained model/checkpoint")
    parser.add_argument("--batch-size", type=int, default=64, help="minibatch size")
    parser.add_argument("--backward-step", type=int, default=1, help="number of times to accumulate gradient")
    parser.add_argument("--eval-step", type=int, default=1, help="eval interval")

    parser.add_argument(
        "--optimizer",
        type=str,
        choices=[
            "adam",
            "adamw",
            "adamw_fused",
            "muon",
            "muon_fused",
            "sgd",
            "lion",
            "sgd_schedulefree",
            "adamw_schedulefree",
            "radam_schedulefree",
        ],
        default="adam",
        help="optimizer",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="weight decay coefficient for adamw, muon, sgd"
    )
    parser.add_argument(
        "--weight-decay-end", type=float, default=0.05, help="max weight decay coefficient for cosine_wd"
    )
    parser.add_argument("--adam-beta1", type=float, default=0.9, help="beta1 hyperparameter for adam/adamw")
    parser.add_argument("--momentum", type=float, default=0.9, help="momentum for sgd")
    parser.add_argument("--muon-momentum", type=float, default=0.95, help="momentum for muon")
    parser.add_argument(
        "--muon-adjust-lr-fn",
        type=str,
        choices=["match_rms_adamw", "original", "spectral_unclamped"],
        default="match_rms_adamw",
        help="adjust_lr_fn for muon",
    )
    parser.add_argument(
        "--num-workers", type=int, default=num_workers, help="number of worker processes for data loader"
    )
    parser.add_argument(
        "--prefetch-factor", type=int, default=4, help="number of batches loaded in advance by each worker"
    )
    parser.add_argument("--max-epoch", type=int, default=200, help="max epoch")
    parser.add_argument("--gpu", type=int, nargs="+", default=[0], help="device ids; if -1 is specified, use CPU")
    parser.add_argument("--learning-rate", type=float, default=0.00025, help="learning rate")
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["step", "cosine", "cosine_wd", "cosine_fixed_wd"],
        default="step",
        help="learning rate scheduler",
    )
    parser.add_argument("--learning-rate-decay", type=float, default=0.995, help="learning rate decay for StepLR")
    parser.add_argument(
        "--learning-rate-decay-step",
        type=int,
        nargs="+",
        default=[1],
        help="learning rate decay step for StepLR/MultiStepLR",
    )
    parser.add_argument(
        "--learning-rate-cycles",
        type=int,
        default=5,
        help="number of learning rate cycles for CosineAnnealingWarmRestarts",
    )
    parser.add_argument(
        "--learning-rate-cosine-min", type=float, default=1e-6, help="Minimum learning rate for --schedule cosine"
    )
    parser.add_argument("--warmup-epoch", type=int, default=0, help="warmup epochs with --warmup-learning-rate")
    parser.add_argument("--warmup-learning-rate", type=float, default=1e-6, help="learning rate for warmup")
    parser.add_argument("--disable-amp", action="store_true", help="disable AMP for some special reason")
    parser.add_argument(
        "--amp-float", type=str, default="fp16", choices=["bfloat16", "fp16"], help="dtype for autocast. bfloat16/fp16"
    )
    parser.add_argument("--resume", action="store_true", help="resume training from the latest checkpoint file")
    parser.add_argument(
        "--reset-state", action="store_true", help="do not load best_score, optimizer and scheduler state when --resume"
    )
    parser.add_argument(
        "--seed", type=int, default=71, help="random seed. if -1 is specified, a random number seed is used"
    )
    parser.add_argument(
        "--checkpoint-file",
        type=str,
        help="checkpoint file for initializing model parameters. ignored when --resume is specified",
    )
    parser.add_argument(
        "--disable-backup", action="store_true", help="disable backup of the best model file for every runtime"
    )
    parser.add_argument("--save-epoch", action="store_true", help="save the model file at each epoch")
    parser.add_argument(
        "--ignore-nan",
        action="store_true",
        help="do not raise NaN exception unless NaN occurs more than 100 times in one epoch",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Skip eval")
    parser.add_argument("--ema-model", action="store_true", help="Use AveragedModel and save EMA model checkpoint")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="decay parameter for EMA model")
    parser.add_argument("--ema-step", type=int, default=1, help="Update interval for EMA model")
    parser.add_argument("--clip-grad-norm", type=float, default=-1, help="clip grad norm")

    return parser
