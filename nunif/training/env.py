import sys
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from tqdm import tqdm

from ..device import autocast
from ..logger import logger
from ..models.utils import get_model_device
from ..modules.channel_weighted_loss import LuminanceWeightedLoss
from ..modules.clamp_loss import ClampLoss
from ..modules.psnr import LuminancePSNRPerImage, PSNRPerImage
from .confusion_matrix import SoftmaxConfusionMatrix


class BaseEnv(ABC):
    def __init__(self):
        self.amp = False
        self.amp_dtype = torch.bfloat16
        self.trainer = None
        self.backward_divisor = 1

    def enable_amp(self):
        self.amp = True

    def set_amp_dtype(self, dtype):
        self.amp_dtype = dtype

    def autocast(self, device=None):
        device = device or getattr(self, "device", None)
        assert device is not None

        return autocast(device, dtype=self.amp_dtype, enabled=self.amp)

    @abstractmethod
    def train_begin(self):
        pass

    @abstractmethod
    def train_step(self, data):
        pass

    def train_loss_hook(self, data, loss):
        pass

    def backward(self, loss, grad_scaler):
        losses = loss if isinstance(loss, (list, tuple)) else [loss]
        if isinstance(grad_scaler, (list, tuple)):
            if len(grad_scaler) == 1:
                grad_scaler = grad_scaler[0]
            else:
                raise NotImplementedError("More than one grad_scaler found. You need to implement `backward`.")

        for loss in losses:
            if self.backward_divisor > 1:
                loss = loss / self.backward_divisor
            if self.amp and grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
            else:
                loss.backward()

    def optimizer_step(self, optimizer, grad_scaler):
        optimizers = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
        if isinstance(grad_scaler, (list, tuple)):
            if len(grad_scaler) == 1:
                grad_scaler = grad_scaler[0]
            else:
                raise NotImplementedError("More than one grad_scaler found. You need to implement `optimizer_step`.")

        if self.amp and grad_scaler.is_enabled():
            for optimizer in optimizers:
                if self.trainer.args.clip_grad_norm > 0:
                    grad_scaler.unscale_(optimizer)
                    for group in optimizer.param_groups:
                        torch.nn.utils.clip_grad_norm_(
                            group["params"], max_norm=self.trainer.args.clip_grad_norm, error_if_nonfinite=False
                        )
                grad_scaler.step(optimizer)
                optimizer.zero_grad()
            grad_scaler.update()
        else:
            for optimizer in optimizers:
                if self.trainer.args.clip_grad_norm > 0:
                    for group in optimizer.param_groups:
                        torch.nn.utils.clip_grad_norm_(
                            group["params"], max_norm=self.trainer.args.clip_grad_norm, error_if_nonfinite=False
                        )
                optimizer.step()
                optimizer.zero_grad()

    def train_backward_step(self, loss, optimizers, grad_scalers, update):
        if isinstance(grad_scalers, (list, tuple)):
            if len(grad_scalers) == 1:
                grad_scaler = grad_scalers[0]
            else:
                raise NotImplementedError(
                    "More than one grad_scaler found. You need to implement `train_backward_step`."
                )
        else:
            grad_scaler = grad_scalers
        self.backward(loss, grad_scaler)
        if update:
            self.optimizer_step(optimizers, grad_scaler)

    def calculate_adaptive_weight(
        self, base_loss, second_loss, param, grad_scaler, min=1e-6, max=1.0, mode="norm", adaptive_weight=1.0
    ):
        base_loss = grad_scaler.scale(base_loss)
        second_loss = grad_scaler.scale(second_loss * adaptive_weight)
        # ref. taming transformers
        base_grad = torch.autograd.grad(base_loss, param, retain_graph=True)[0]
        second_grad = torch.autograd.grad(second_loss, param, retain_graph=True)[0]

        assert base_grad is not None and second_grad is not None
        inv_scale = 1.0 / grad_scaler.get_scale()
        base_grad = base_grad * inv_scale
        second_grad = second_grad * inv_scale
        if mode == "norm":
            base_grad_strength = torch.norm(base_grad, p=2)
            second_grad_strength = torch.norm(second_grad, p=2)
            second_grad_strength = second_grad_strength / adaptive_weight
        elif mode == "max":
            base_grad_strength = torch.max(torch.abs(base_grad))
            second_grad_strength = torch.max(torch.abs(second_grad))
            second_grad_strength = second_grad_strength / adaptive_weight
        else:
            raise NotImplementedError()
        # TODO: Remove item() when testing is possible.
        grad_ratio = torch.clamp(base_grad_strength / second_grad_strength, min, max)
        valid = torch.isfinite(base_grad_strength) & torch.isfinite(second_grad_strength)
        grad_ratio = torch.where(valid, grad_ratio, float("nan")).item()
        if False:
            print(
                "base",
                base_grad_strength.item(),
                "second",
                second_grad_strength.item(),
                "weight",
                (base_grad_strength / second_grad_strength).item(),
                "inv_scale",
                inv_scale,
            )
        return grad_ratio

    @abstractmethod
    def train_end(self):
        pass

    @abstractmethod
    def eval_begin(self):
        pass

    @abstractmethod
    def eval_step(self, data):
        pass

    @abstractmethod
    def eval_end(self):
        loss = 0
        return loss

    def to_device(self, input, device=None):
        device = torch.device(device or getattr(self, "device"))
        non_blocking = device.type in {"cuda", "xpu"}
        if torch.is_tensor(input):
            return input.to(device, non_blocking=non_blocking)
        if isinstance(input, (tuple, list)):
            new_list = [self.to_device(elm, device) for elm in input]
            return tuple(new_list) if isinstance(input, tuple) else new_list
        # unknown type
        return input

    @staticmethod
    def to_scalar(tensor_or_scalar):
        if torch.is_tensor(tensor_or_scalar):
            return tensor_or_scalar.item()
        return tensor_or_scalar

    def get_eval_model(self):
        return self.trainer.ema_model if self.trainer.args.ema_model else self.model

    @staticmethod
    def check_nan(loss):
        losses = loss if isinstance(loss, (list, tuple)) else [loss]
        return any(torch.is_tensor(loss) and torch.isnan(loss).any() for loss in losses)

    def train(self, loader, optimizers, schedulers, grad_scalers, backward_step=1):
        assert backward_step > 0

        nan_count = 0
        self.train_begin()
        for optimizer in optimizers:
            optimizer.zero_grad()
        t = 1
        ema_t = 1
        self.backward_divisor = backward_step
        try:
            for data in tqdm(loader, ncols=80):
                loss = self.train_step(data)
                self.train_loss_hook(data, loss)
                if self.check_nan(loss):
                    if not self.trainer.args.ignore_nan:
                        raise FloatingPointError("loss is NaN")
                    else:
                        logger.warn("loss is NaN")
                        nan_count += 1
                        if nan_count > 100:
                            raise FloatingPointError("loss is NaN over 100 times")
                self.train_backward_step(loss, optimizers, grad_scalers, update=t % backward_step == 0)
                if self.trainer.args.ema_model:
                    if t % backward_step == 0:
                        ema_t += 1
                        if ema_t % self.trainer.args.ema_step == 0:
                            self.trainer.ema_model.update_parameters(self.model)
                t += 1
        finally:
            self.backward_divisor = 1
        for scheduler in schedulers:
            scheduler.step()

        # TODO: swa_utils.update_bn

        return self.train_end()

    def eval(self, loader):
        self.eval_begin()
        if loader is not None:
            for data in tqdm(loader, ncols=80):
                with torch.inference_mode():
                    self.eval_step(data)
        return self.eval_end()


class SoftmaxEnv(BaseEnv):
    def __init__(self, model, criterion=None, eval_tta=False, max_print_class=16):
        super().__init__()
        self.eval_tta = eval_tta
        self.model = model
        self.device = get_model_device(self.model)
        self.criterion = criterion
        if self.criterion is None:
            self.criterion = nn.NLLLoss().to(self.device)
        self.class_names = model.softmax_class_names
        self.confusion_matrix = SoftmaxConfusionMatrix(self.class_names, max_print_class=max_print_class)

    def train_begin(self):
        self.model.train()
        self.criterion.train()
        self.confusion_matrix.clear()

    def train_step(self, data):
        x, y, *_ = data
        x, y = self.to_device(x), self.to_device(y)
        with self.autocast():
            z = self.model(x)
            loss = self.criterion(z, y)
        self.confusion_matrix.update(torch.argmax(z, dim=1).cpu(), y.cpu())
        return loss

    def train_end(self):
        self.confusion_matrix.print()
        return 1 - self.confusion_matrix.average_row_correct()

    def eval_begin(self):
        model = self.get_eval_model()
        model.eval()
        self.criterion.eval()
        self.confusion_matrix.clear()

    def eval_step(self, data):
        x, y, *_ = data
        model = self.get_eval_model()
        if self.eval_tta:
            (
                B,
                TTA,
            ) = x.shape[:2]
            x = self.to_device(x)
            x = x.reshape(B * TTA, *x.shape[2:])
            with self.autocast():
                z = model(x)
            z = z.reshape(B, TTA, *z.shape[1:]).mean(dim=1)
            self.confusion_matrix.update(torch.argmax(z, dim=1).cpu(), y)
        else:
            x = self.to_device(x)
            with self.autocast():
                z = model(x)
            self.confusion_matrix.update(torch.argmax(z, dim=1).cpu(), y)

    def eval_end(self):
        self.confusion_matrix.print()
        return 1 - self.confusion_matrix.average_row_correct()


class I2IEnv(BaseEnv):
    def __init__(self, model, criterion=None, eval_criterion=None):
        super().__init__()
        self.model = model
        self.device = get_model_device(self.model)
        self.criterion = criterion
        self.eval_criterion = eval_criterion
        if self.criterion is None:
            self.criterion = ClampLoss(nn.HuberLoss()).to(self.device)
        else:
            self.criterion = self.criterion.to(self.device)
        if self.eval_criterion is None:
            self.eval_criterion = ClampLoss(nn.HuberLoss()).to(self.device)
        else:
            self.eval_criterion = self.eval_criterion.to(self.device)

    def clear_loss(self):
        self.sum_loss = 0
        self.sum_step = 0

    def train_begin(self):
        self.model.train()
        self.criterion.train()
        self.clear_loss()

    def train_step(self, data):
        x, y, *_ = data
        x, y = self.to_device(x), self.to_device(y)
        with self.autocast():
            z = self.model(x)
            loss = self.criterion(z, y)
        if not torch.isnan(loss):
            self.sum_loss += loss.detach()
            self.sum_step += 1
        return loss

    def train_end(self):
        mean_loss = self.to_scalar(self.sum_loss / self.sum_step)
        print(f"loss: {mean_loss}")
        return mean_loss

    def eval_begin(self):
        model = self.get_eval_model()
        model.eval()
        self.criterion.eval()
        self.clear_loss()

    def eval_step(self, data):
        x, y, *_ = data
        x, y = self.to_device(x), self.to_device(y)
        model = self.get_eval_model()
        with self.autocast():
            z = model(x)
            loss = self.eval_criterion(z, y)
        self.sum_loss += loss.detach()
        self.sum_step += 1

    def print_eval_result(self, loss, file=sys.stdout):
        loss = self.to_scalar(loss)
        print(f"loss: {loss}", file=file)

    def eval_end(self, file=sys.stdout):
        mean_loss = self.sum_loss / self.sum_step
        self.print_eval_result(mean_loss, file=file)
        return mean_loss


class RGBPSNREnv(I2IEnv):
    def __init__(self, model, criterion=None, eval_criterion=None):
        if criterion is None:
            criterion = ClampLoss(nn.HuberLoss(0.3))
        if eval_criterion is None:
            eval_criterion = PSNRPerImage()
        super().__init__(model, criterion=criterion, eval_criterion=eval_criterion)

    def print_eval_result(self, psnr_loss, file=sys.stdout):
        psnr = -psnr_loss
        print(f"RGB-PSNR: {psnr}", file=file)


class LuminancePSNREnv(I2IEnv):
    def __init__(self, model, criterion=None, eval_criterion=None):
        if criterion is None:
            criterion = ClampLoss(LuminanceWeightedLoss(nn.HuberLoss(0.3)))
        if eval_criterion is None:
            eval_criterion = LuminancePSNRPerImage()
        super().__init__(model, criterion=criterion, eval_criterion=eval_criterion)

    def print_eval_result(self, psnr_loss, file=sys.stdout):
        psnr = -psnr_loss
        print(f"Y-PSNR: {psnr}", file=file)


class UnsupervisedEnv(BaseEnv):
    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.device = get_model_device(self.model)
        self.criterion = criterion
        self.t = 0

    def clear_loss(self):
        self.sum_loss = 0
        self.sum_step = 0

    def train_begin(self):
        self.model.train()
        self.criterion.train()
        self.clear_loss()

    def train_step(self, data):
        if isinstance(data, (tuple, list)):
            x, *_ = data
        else:
            x = data
        x = self.to_device(x)
        with self.autocast():
            z = self.model(x)
            loss = self.criterion(z)
        self.sum_loss += loss.detach()
        self.sum_step += 1
        return loss

    def train_end(self):
        mean_loss = self.sum_loss / self.sum_step
        print(f"loss: {mean_loss}")
        return mean_loss

    def eval_begin(self):
        self.model.eval()
        self.criterion.eval()

    def eval_step(self, data):
        pass

    def eval_end(self):
        return None


class RegressionEnv(BaseEnv):
    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.device = get_model_device(self.model)

    def clear_loss(self):
        self.sum_loss = 0
        self.sum_step = 0

    def train_begin(self):
        self.model.train()
        self.criterion.train()
        self.clear_loss()

    def train_step(self, data):
        x, y, *_ = data
        x, y = self.to_device(x), self.to_device(y)
        with self.autocast():
            z = self.model(x)
            loss = self.criterion(z, y)
        self.sum_loss += loss.detach()
        self.sum_step += 1

        return loss

    def train_end(self):
        loss = self.to_scalar(self.sum_loss / self.sum_step)
        print(f"loss: {loss}")
        return loss

    def eval_begin(self):
        model = self.get_eval_model()
        model.eval()
        self.criterion.eval()
        self.clear_loss()

    def eval_step(self, data):
        # same as train_step but duplicated for when train_step is specialized
        x, y, *_ = data
        x, y = self.to_device(x), self.to_device(y)
        model = self.get_eval_model()
        with self.autocast():
            z = model(x)
            loss = self.criterion(z, y)
        self.sum_loss += loss.detach()
        self.sum_step += 1

        return loss

    def eval_end(self):
        loss = self.to_scalar(self.sum_loss / self.sum_step)
        print(f"loss: {loss}")
        return loss
