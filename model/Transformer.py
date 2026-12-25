import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import logging
logger = logging.getLogger('PepGo')

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import lightning.pytorch as pl
from .utils import UTILS
from pprint import pprint

from .deepEcho import PrecursorEncoder, SpectrumEncoder, PeakDecoder, PeptideDecoder, PeptideTokenizer, FocalLoss

import numbers
def get_positive_int(configs, key, default=None):
    raw = configs.get(key)
    if raw is None:
        if default is None:
            raise KeyError(f"missing required config: {key}")
        return default
    if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
        raise TypeError(f"{key} must be a positive int, got {type(raw).__name__}: {raw!r}")
    if raw <= 0:
        raise ValueError(f"{key} must be positive, got {raw}")
    return int(raw)

class Transformer(pl.LightningModule):
    def __init__(self, configs=None, meta=None, mode=None):
        super().__init__()
        self.save_hyperparameters()

        self._configs = configs
        self._meta = meta
        self._proton = self._meta.proton
        self._mass_dict = self._meta.mass_dict
        self.residues = self._meta.tokens
        self._mode = mode
        self._utils = UTILS()
        print(f'Model mode is: {self._mode}')

        self.pretrain_learning_rate = self._configs.Model.Pretrain.get('pretrain_learning_rate')
        self.train_learning_rate = self._configs.Model.Train.get('train_learning_rate')
        self.finetune_learning_rate = self._configs.Model.Finetune.get('finetune_learning_rate')
        self.finetune_encoder_learning_rate = self._configs.Model.Finetune.get('finetune_encoder_learning_rate')
        self.finetune_shared_bottom_learning_rate = self._configs.Model.Finetune.get('finetune_shared_bottom_learning_rate')

        if self._mode == 'pretrain':
            self.check_lr('pretrain_learning_rate', self.pretrain_learning_rate)
        elif self._mode == 'finetune':
            self.check_lr('finetune_learning_rate', self.finetune_learning_rate)
            self.check_lr('finetune_encoder_learning_rate', self.finetune_encoder_learning_rate)
            self.check_lr('finetune_shared_bottom_learning_rate', self.finetune_shared_bottom_learning_rate)
        elif self._mode == 'train':
            self.check_lr('train_learning_rate', self.train_learning_rate)
        elif self._mode == 'predict':
            pass
        else:
            raise ValueError(f"Unknown mode: {self._mode!r}")

        self.weight_decay = self._configs.Model.Basic.get('weight_decay')
        self.warmup_ratio = self._configs.Model.Basic.get('warmup_ratio')
        self.warmup_iters = self._configs.Model.Basic.get('warmup_iters')
        self.cosine_schedule_period_iters = self._configs.Model.Basic.get('cosine_schedule_period_iters')

        self.max_peptide_len = self._configs.Model.Peptide.get('max_peptide_len')
        self.max_mz = self._configs.Model.Peak.get('max_mz')

        self.mask_ratio = self._configs.Model.Architecture.get('mask_ratio', 0.3)

        self.focal_loss_gamma = self._configs.Model.Architecture.get('focal_loss_gamma')

        self.replace_isoleucine_and_leucine_with_X = self._configs.Model.Peptide.get('replace_isoleucine_and_leucine_with_X', False)
        self.isotope_error_range = tuple(self._configs.MCTTS.Tree.get('isotope_error_range', (0, 1)))

        self.train_label_smoothing = self._configs.Model.Train.get('train_label_smoothing')

        # Build the model.
        self.tokenizer = PeptideTokenizer(
            residues=self._meta.tokens,
            replace_isoleucine_and_leucine_with_X=self.replace_isoleucine_and_leucine_with_X,
            start_token=None,
            stop_token="$"
        )
        self.vocab_size = len(self.tokenizer) + 1

        self.precursor_encoder = PrecursorEncoder(configs=self._configs)
        self.spectrum_encoder = SpectrumEncoder(configs=self._configs)
        self.peak_decoder = PeakDecoder(configs=self._configs) if(self._mode=='pretrain') else None
        self.peptide_decoder = (
            PeptideDecoder(
                configs=self._configs,
                n_tokens=len(self.tokenizer),
                padding_int=self.tokenizer.padding_int,
            ) if self._mode != 'pretrain' else None
        )

        # 损失函数
        ignore_index = 0
        self.celoss = torch.nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=self.train_label_smoothing
        )
        self.val_celoss = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)

        self.mz_masking_loss = FocalLoss(
            gamma=self.focal_loss_gamma,
            return_softmax_out=False,
        )

        self.stop_token = self.tokenizer.stop_int

        # Logging.
        self.n_log = self._configs.Model.Basic.get('n_log')
        self._history = []

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def check_lr(lr_name: str, lr: float):
        assert lr is not None and lr >= 0, f"{lr_name} must be >= 0, got {lr}"

    def setup(self, stage: str = None):
        """
        Lightning 的 setup 方法，在训练开始前自动调用。

        stage 取值：'fit' / 'validate' / 'test' / 'predict' / None
        冻结逻辑只在 stage='fit'（或 None）时执行——
        独立验证/测试不做反向传播，requires_grad 设置无意义。
        """
        if stage != 'fit' and stage is not None:
            return
        self.num_gpus = self.trainer.num_devices

        # ===== 1. Pretrain：冻结 peptide_decoder + peptide_head（技术性冻结） =====
        # pretrain 走 forward_spectrum 路径，不调用 forward_peptide；
        # peptide_head 不在计算图 → 必须显式冻结，否则 DDP 报错。
        if self._mode == 'pretrain':
            # 如果 peptide_decoder 存在则冻结（pretrain 下通常为 None）
            if self.peptide_decoder is not None:
                for param in self.peptide_decoder.parameters():
                    param.requires_grad = False
            # precursor_encoder.peptide_head 需要显式冻结（它不在计算图里）
            for param in self.precursor_encoder.peptide_head.parameters():
                param.requires_grad = False
            logger.info("Pretrain mode: Encoder trainable (masked autoencoding)")

        # ===== 2. Finetune：lr=0 即完全冻结（统一的 lr 语义） =====
        elif self._mode == 'finetune':
            # 2.1 SpectrumEncoder + spectrum_head —— lr=0 时冻结
            if self.finetune_encoder_learning_rate == 0:
                for p in self.spectrum_encoder.parameters():
                    p.requires_grad = False
                for p in self.precursor_encoder.spectrum_head.parameters():
                    p.requires_grad = False
                logger.info("Finetune: SpectrumEncoder + spectrum_head frozen (lr=0)")

            # 2.2 shared bottom —— lr=0 时冻结
            if self.finetune_shared_bottom_learning_rate == 0:
                shared_bottom_modules = [
                    self.precursor_encoder.mass_proj,
                    self.precursor_encoder.mass_norm,
                    self.precursor_encoder.charge_encoder,
                    self.precursor_encoder.charge_norm,
                ]
                for m in shared_bottom_modules:
                    for p in m.parameters():
                        p.requires_grad = False
                logger.info("Finetune: shared bottom frozen (lr=0)")

            # 2.3 一致性检查：encoder 冻结但 shared bottom LLRD → spectrum_cond 漂移
            if (self.finetune_encoder_learning_rate == 0
                    and self.finetune_shared_bottom_learning_rate > 0):
                logger.warning(
                    "Finetune: SpectrumEncoder frozen (lr=0) but shared bottom LLRD (>0) — "
                    "spectrum_cond will drift while AdaLN modulation is fixed. "
                    "Consider setting shared_bottom lr=0 as well."
                )

        # ===== 3. Train（从头训练）：全量训练 =====
        else:
            logger.info("Train mode: Full training")

    def configure_optimizers(self):
        if self._mode == 'pretrain':
            optimizer = torch.optim.Adam(
                list(self.spectrum_encoder.parameters())
                + [p for p in self.precursor_encoder.parameters() if p.requires_grad]
                + list(self.peak_decoder.parameters()),
                lr=self.pretrain_learning_rate,
                weight_decay=self.weight_decay,
            )

        elif self._mode == 'finetune':
            # 组 A：decoder + peptide_head —— 始终全速
            decoder_params = (
                    list(self.peptide_decoder.parameters())
                    + list(self.precursor_encoder.peptide_head.parameters())
            )
            param_groups = [{'params': decoder_params, 'lr': self.finetune_learning_rate}]

            # 组 B：SpectrumEncoder + spectrum_head —— lr>0 才进 optimizer
            if self.finetune_encoder_learning_rate > 0:
                encoder_params = (
                        list(self.spectrum_encoder.parameters())
                        + list(self.precursor_encoder.spectrum_head.parameters())
                )
                param_groups.append({
                    'params': encoder_params,
                    'lr': self.finetune_encoder_learning_rate,
                })

            # 组 C：shared bottom —— lr>0 才进 optimizer
            if self.finetune_shared_bottom_learning_rate > 0:
                shared_bottom_params = (
                        list(self.precursor_encoder.mass_proj.parameters())
                        + list(self.precursor_encoder.mass_norm.parameters())
                        + list(self.precursor_encoder.charge_encoder.parameters())
                        + list(self.precursor_encoder.charge_norm.parameters())
                )
                param_groups.append({
                    'params': shared_bottom_params,
                    'lr': self.finetune_shared_bottom_learning_rate,
                })

            optimizer = torch.optim.Adam(param_groups, weight_decay=self.weight_decay)

            # 日志：确认分组
            for i, g in enumerate(optimizer.param_groups):
                n = sum(p.numel() for p in g['params'])
                logger.info(f"Finetune param_group {i}: lr={g['lr']}, n_params={n}")

        else:  # train
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.train_learning_rate,
                weight_decay=self.weight_decay,
            )

        # ===== 由 total_steps + warmup_ratio 推导 =====
        total_steps = int(self.trainer.estimated_stepping_batches)
        if total_steps <= 0:
            total_steps = 1
        #self._utils.parse_var(total_steps, 'B')

        # warmup：显式配置优先，否则用 ratio 推导
        if self.warmup_iters is None:
            if not (0.0 <= self.warmup_ratio < 1.0):
                raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio!r}")
            warmup_iters = max(1, int(round(total_steps * self.warmup_ratio)))
            self.warmup_iters = int(warmup_iters)

        # cosine_schedule_period_iters 周期：显式配置优先，否则 = total_steps
        if self.cosine_schedule_period_iters is None:
            self.cosine_schedule_period_iters = int(total_steps)

        logger.info(
            "LR schedule: total_steps=%d, warmup_iters=%d (ratio=%.4f), cosine_schedule_period_iters=%d",
            total_steps, self.warmup_iters, self.warmup_iters / max(total_steps, 1), self.cosine_schedule_period_iters,
        )

        # ===== 调度器 =====
        lr_scheduler = CosineWarmupScheduler(
            optimizer,
            warmup_iters=self.warmup_iters,
            cosine_schedule_period_iters=self.cosine_schedule_period_iters,
        )

        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    # ==================== 数据处理方法 ====================
    def _process_batch(self, batch, datatype='labeled'):
        spectra, precursors, peptides, charges, precursors_mass, precursors_charge, precursors_mz = batch
        device = next(self.parameters()).device
        spectra = spectra.to(device)
        charges = charges.to(device)
        precursors_mass = precursors_mass.to(device)
        precursors_charge = precursors_charge.to(device)
        precursors_mz = precursors_mz.to(device)

        '''
        print(charges == precursors_charge)
        self._utils.parse_var(charges)
        self._utils.parse_var(precursors_charge)
        sys.exit()
        '''

        if(datatype=='labeled'):
            precursors = precursors.to(device)
            tokens = self.tokenizer.tokenize(peptides, add_stop=True)
            tokens = tokens.to(device)
            return(spectra, precursors, tokens, charges, precursors_mass, precursors_charge, precursors_mz)
        elif(datatype=='unlabeled'):
            return(spectra, precursors_mass, precursors_charge, precursors_mz)
        else:
            raise ValueError('The datatype must be labeled or unlabeled')

    # ==================== 前向传播 ====================
    def forward(self, batch):
        #print(self.__class__.__name__+ ' ' + sys._getframe().f_code.co_name + ' started '+ '+'*100)
        #print(self.__class__.__name__+ ' ' + sys._getframe().f_code.co_name + ' ended '+ '+'*100)

        def supervised_forward():
            """监督学习前向传播"""
            _, _, peptides, _, _, _, _ = batch
            spectra, precursors, tokens, charges, precursors_mass, precursors_charge, precursors_mz = self._process_batch(batch, datatype='labeled')
            spectrum_cond = self.precursor_encoder.forward_spectrum(precursors_mass, precursors_charge)
            memories, mem_masks, _ = self.spectrum_encoder(spectra, spectrum_cond)
            return memories, mem_masks, precursors, peptides

        def pretrain_forward():
            """预训练前向传播"""
            spectra, precursors_mass, precursors_charge, precursors_mz = self._process_batch(batch, datatype='unlabeled')
            spectrum_cond = self.precursor_encoder.forward_spectrum(precursors_mass, precursors_charge)
            memories, mem_masks, _ = self.spectrum_encoder(spectra, spectrum_cond)
            return memories, mem_masks

        """根据模式选择前向传播"""
        if self._mode=='pretrain':
            return pretrain_forward()
        else:
            return supervised_forward()

    # ==================== 预训练步骤 ====================
    def generate_mask(self, spectra, mask_ratio=0.3, min_n_masks=2, mode='random', deterministic_seed=None):
        """
        生成掩码（与 DreaMS 官方保持一致）

        Parameters
        ----------
        spectra : torch.Tensor
            谱图张量 (batch, n_peaks, 2)，最后一维为 [m/z, intensity]
        mask_ratio : float
            掩码比例，默认 0.3（与论文一致）
        min_n_masks : int
            最小掩码数量，默认 2
        mode : str
            'random': 按强度概率采样（训练）
            'fixed':  掩码强度最高的峰（验证用）
            'uniform': 均匀随机采样（不按强度）
        deterministic_seed : float, optional
            若提供，则用该值作为随机种子（例如使用 precursor m/z），实现确定性掩码

        Returns
        -------
        spectra_masked : torch.Tensor
            掩码后的谱图 (batch, n_peaks, 2)，仅 m/z 列被掩码，intensity 不变
        mask : torch.Tensor
            布尔掩码 (batch, n_peaks)，True 表示被掩码的位置
        """
        batch_size, n_peaks, _ = spectra.shape
        device = spectra.device

        mzs = spectra[..., 0]
        intensities = spectra[..., 1]

        # 有效峰：非填充（intensity > 0）且非 precursor（intensity < 1.0，因为 precursor 强度为 1.1）
        valid_mask = (intensities > 0) & (intensities <= 1.0)  # DreaMS 中 precursor 强度为 1.1 不参与掩码

        mask = torch.zeros_like(mzs, dtype=torch.bool)

        for b in range(batch_size):
            valid_idx = valid_mask[b].nonzero(as_tuple=True)[0]
            if len(valid_idx) == 0:
                continue

            n_peaks_valid = len(valid_idx)
            n_masks = max(min_n_masks, round(n_peaks_valid * mask_ratio))
            n_masks = min(n_masks, n_peaks_valid)

            # 确定性种子（可选）
            if deterministic_seed is not None:
                seed = int(deterministic_seed[b] if isinstance(deterministic_seed,
                                                               (list, torch.Tensor)) else deterministic_seed)
                torch.manual_seed(seed)

            if mode == 'random':
                # 按强度加权采样
                probs = intensities[b][valid_idx]
                probs = probs / (probs.sum() + 1e-8)
                if n_masks == n_peaks_valid:
                    masked_idx = torch.randperm(n_peaks_valid, device=device)
                else:
                    masked_idx = torch.multinomial(probs, n_masks, replacement=False)
            elif mode == 'fixed':
                # 掩码强度最高的峰
                valid_intensities = intensities[b][valid_idx]
                _, masked_idx = torch.topk(valid_intensities, n_masks)
            elif mode == 'uniform':
                shuffled_idx = torch.randperm(len(valid_idx), device=device)
                masked_idx = shuffled_idx[:n_masks]
            else:
                raise ValueError(f"Unknown mask mode: {mode}")

            mask[b, valid_idx[masked_idx]] = True

        # 仅将 m/z 设为 -1.0，intensity 保持不变
        spectra_masked = spectra.clone()
        spectra_masked[..., 0] = torch.where(mask, torch.tensor(-1.0, device=device), spectra_masked[..., 0])
        # intensity 不变（不修改）

        return spectra_masked, mask

    def _pretraining_step(self, batch, mode: str = "pretrain") -> torch.Tensor:
        spectra, precursors_mass, precursors_charge, precursors_mz = self._process_batch(batch, datatype='unlabeled')
        current_batch_size = spectra.shape[0]
        mask_mode = 'random' if mode == 'pretrain' else 'fixed'

        masked_spectra, mask = self.generate_mask(spectra, mask_ratio=self.mask_ratio, mode=mask_mode)

        spectrum_cond = self.precursor_encoder.forward_spectrum(precursors_mass, precursors_charge)
        memories, mem_masks, _ = self.spectrum_encoder(masked_spectra, spectrum_cond)

        masked_embs = memories[mask]
        real = spectra[mask]

        pred_mz = self.peak_decoder(masked_embs)
        real_mz = self.peak_decoder.to_classes(real[..., [0]]).squeeze(-1)
        mz_loss = self.mz_masking_loss(pred_mz, real_mz)

        n_mask = mask.sum()
        if n_mask.item() == 0:
            logger.warning(f"⚠️ {mode}: mask.sum() == 0, skip this batch")
            return None
        loss = mz_loss.sum() / n_mask.clamp(min=1)

        self.log(
        f"{mode}_mz_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=current_batch_size,
            prog_bar=True
        )
        return loss

    def _supervised_step(self, batch, mode: str = "train") -> torch.Tensor:
        """
        监督学习步骤

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Labeled batch
        mode : str
            'train' or 'valid'

        Returns
        -------
        torch.Tensor
            Loss value
        """
        assert self.peptide_decoder is not None, "_supervised_step called in pretrain mode"

        spectra, precursors, tokens, charges, precursors_mass, precursors_charge, precursors_mz = self._process_batch(batch, datatype='labeled')
        current_batch_size = spectra.shape[0]

        spectrum_cond = self.precursor_encoder.forward_spectrum(precursors_mass, precursors_charge)
        memories, mem_masks, _ = self.spectrum_encoder(spectra, spectrum_cond)

        global_token = self.precursor_encoder.forward_peptide(precursors_mass, precursors_charge)
        scores = self.peptide_decoder(
            tokens=tokens,
            memory=memories,
            memory_key_padding_mask=mem_masks,
            global_token=global_token
        )

        pred = scores
        truth = tokens

        pred = pred[:, :-1, :].reshape(-1, self.vocab_size)

        if mode == "train":
            loss = self.celoss(pred, truth.flatten())
        else:
            loss = self.val_celoss(pred, truth.flatten())

        # 计算准确率
        pred_tokens = pred.argmax(dim=-1)
        acc = (pred_tokens == truth.flatten()).float().mean()

        self.log(
            f"{mode}_CELoss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=current_batch_size,
            prog_bar=True
        )
        self.log(
            f"{mode}_accuracy",
            acc.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=current_batch_size,
            prog_bar=True
        )
        return loss

    # ==================== Lightning 训练步骤 ====================
    def training_step(self, batch, *args) -> torch.Tensor:
        """
        统一的训练步骤，根据模式自动选择
        """
        if self._mode=='pretrain':
            return self._pretraining_step(batch, mode="pretrain")
        else:
            return self._supervised_step(batch, mode="train")

    def validation_step(self, batch, *args) -> torch.Tensor:
        """
        统一的验证步骤
        """
        if self._mode=='pretrain':
            return self._pretraining_step(batch, mode="pretrain_val")
        else:
            return self._supervised_step(batch, mode="valid")

    def on_after_backward(self):
        """
        Lightning 钩子：loss.backward() 之后、optimizer.step() 之前调用。

        测量 gradient interference 的**代理指标**（shared bottom 是被拉扯的对象，
        但它收到的梯度是两条路径的和，无法直接分离）：

        - grad_norm_shared_bottom: 共享底层的梯度范数
          → 若异常小（相对两个 head 的 norm），可能是两条路径抵消的迹象
        - grad_norm_peptide_head / grad_norm_spectrum_head: 两条路径的梯度强度
        - grad_norm_ratio_peptide_to_spectrum: 两者之比，判断谁主导
        """
        if self._mode == 'pretrain':
            return  # pretrain 只有 spectrum_head 路径，无干扰可测

        # ---- 1. shared bottom 的梯度范数（被拉扯对象）----
        shared_bottom_params = (
                list(self.precursor_encoder.mass_proj.parameters())
                + list(self.precursor_encoder.mass_norm.parameters())
                + list(self.precursor_encoder.charge_encoder.parameters())
                + list(self.precursor_encoder.charge_norm.parameters())
        )
        g_shared = [p.grad.flatten() for p in shared_bottom_params if p.grad is not None]
        if not g_shared:
            return
        g_shared = torch.cat(g_shared)

        # ---- 2. peptide_head 的梯度范数（路径 B）----
        g_peptide = [p.grad.flatten()
                     for p in self.precursor_encoder.peptide_head.parameters()
                     if p.grad is not None]

        # ---- 3. spectrum_head 的梯度范数（路径 A）----
        g_spectrum = [p.grad.flatten()
                      for p in self.precursor_encoder.spectrum_head.parameters()
                      if p.grad is not None]

        norm_shared = g_shared.norm()
        norm_peptide = torch.cat(g_peptide).norm() if g_peptide else torch.tensor(0.0, device=g_shared.device)
        norm_spectrum = torch.cat(g_spectrum).norm() if g_spectrum else torch.tensor(0.0, device=g_shared.device)

        self.log("hp/grad_norm_shared_bottom", norm_shared,
                 on_step=True, on_epoch=True)
        self.log("hp/grad_norm_peptide_head", norm_peptide,
                 on_step=True, on_epoch=True)
        self.log("hp/grad_norm_spectrum_head", norm_spectrum,
                 on_step=True, on_epoch=True)

        # 比例：peptide 路径 / spectrum 路径 —— 判断谁主导
        if norm_spectrum > 1e-8:
            self.log("hp/grad_norm_ratio_peptide_to_spectrum",
                     norm_peptide / norm_spectrum,
                     on_step=True, on_epoch=True)

    # ==================== 回调方法 ====================
    def on_validation_epoch_end(self) -> None:
        """记录验证指标"""
        callback_metrics = self.trainer.callback_metrics

        if self._mode=='pretrain':
            if "pretrain_val_mz_loss" in callback_metrics:
                metrics = {
                    "step": self.trainer.global_step,
                    "valid_pretrain": callback_metrics["pretrain_val_mz_loss"].detach().item(),
                }
                self._history.append(metrics)
                self._log_history()
        else:
            if "valid_CELoss" in callback_metrics:
                metrics = {
                    "step": self.trainer.global_step,
                    "valid": callback_metrics["valid_CELoss"].detach().item(),
                }
                self._history.append(metrics)
                self._log_history()

    def on_train_start(self):
        """记录优化器设置 + finetune 参数快照（用于漂移检测）"""
        # ===== 现有功能：记录 LR schedule 常量 =====
        self.log(
            "hp/optimizer_warmup_iters",
            self.warmup_iters,
            on_epoch=True,
            sync_dist=True,
            reduce_fx="mean"
        )

        self.log(
            "hp/optimizer_cosine_schedule_period_iters",
            self.cosine_schedule_period_iters,
            on_epoch=True,
            sync_dist=True,
            reduce_fx="mean"
        )

        # ===== 新增：finetune 参数快照（用于 catastrophic forgetting 检测）=====
        # 目的：记录 encoder / spectrum_head / shared_bottom 在 finetune 开始时的
        # 参数值（= pretrain 加载的初始值）——后续每 epoch 对比，计算参数漂移量。
        # 快照存 CPU 以节省 GPU 显存（~100 MB for 25M params），epoch_end 时
        # 临时移到 GPU 比较。
        if self._mode == 'finetune':
            self._finetune_snapshots = {
                'encoder': {},       # spectrum_encoder 的可训练参数
                'spectrum_head': {}, # spectrum_head 的可训练参数
                'shared_bottom': {}, # shared_bottom 4 个模块的可训练参数
            }

            # --- spectrum_encoder ---
            for n, p in self.spectrum_encoder.named_parameters():
                if p.requires_grad:
                    self._finetune_snapshots['encoder'][n] = p.detach().cpu().clone()

            # --- spectrum_head ---
            for n, p in self.precursor_encoder.spectrum_head.named_parameters():
                if p.requires_grad:
                    self._finetune_snapshots['spectrum_head'][n] = p.detach().cpu().clone()

            # --- shared_bottom（4 个模块，用 mod_name.n 作为唯一 key）---
            shared_bottom_modules = [
                ('mass_proj', self.precursor_encoder.mass_proj),
                ('mass_norm', self.precursor_encoder.mass_norm),
                ('charge_encoder', self.precursor_encoder.charge_encoder),
                ('charge_norm', self.precursor_encoder.charge_norm),
            ]
            for mod_name, mod in shared_bottom_modules:
                for n, p in mod.named_parameters():
                    if p.requires_grad:
                        self._finetune_snapshots['shared_bottom'][f'{mod_name}.{n}'] = (
                            p.detach().cpu().clone()
                        )

            # 日志确认快照保存情况
            total_bytes = sum(
                s.numel() * s.element_size()
                for group in self._finetune_snapshots.values()
                for s in group.values()
            )
            logger.info(
                f"Finetune: saved param snapshots to CPU "
                f"(encoder={len(self._finetune_snapshots['encoder'])}, "
                f"spectrum_head={len(self._finetune_snapshots['spectrum_head'])}, "
                f"shared_bottom={len(self._finetune_snapshots['shared_bottom'])}, "
                f"total={total_bytes / 1024 / 1024:.1f} MB)"
            )

    def on_train_epoch_end(self) -> None:
        """记录训练损失 + finetune 参数漂移检测"""
        # ===== 记录训练损失 =====
        if self._mode=='pretrain':
            # 预训练模式的日志
            if "pretrain_mz_loss" in self.trainer.callback_metrics:
                pretrain_loss = self.trainer.callback_metrics["pretrain_mz_loss"].detach().item()
                metrics = {"step": self.trainer.global_step, "pretrain": pretrain_loss}
                self._history.append(metrics)
                self._log_history()
        else:
            if "train_CELoss" in self.trainer.callback_metrics:
                train_loss = self.trainer.callback_metrics["train_CELoss"].detach().item()
            else:
                train_loss = np.nan
            metrics = {"step": self.trainer.global_step, "train": train_loss}
            self._history.append(metrics)
            self._log_history()

        # ===== finetune 参数漂移检测 =====
        if self._mode == 'finetune' and hasattr(self, '_finetune_snapshots'):
            self._log_finetune_drift()

    def _log_finetune_drift(self):
        """计算并记录 finetune 阶段的参数漂移（相对 on_train_start 的快照）。

        漂移定义：||θ_t - θ_0||_F / ||θ_0||_F（Frobenius 相对漂移）

        解读：
          - < 0.05     → 预训练表示几乎没动（保护成功）
          - 0.05–0.15  → 轻微微调（正常范围）
          - 0.15–0.30  → 中等漂移（接近表示被改变的边界）
          - > 0.30     → 大幅漂移（catastrophic forgetting 风险）

        只在 finetune 模式下调用——由 on_train_epoch_end 触发。
        """
        def _compute_drift(current_params, snapshot_dict):
            """通用：计算一组参数相对快照的 Frobenius 相对漂移。"""
            num_sq = 0.0
            den_sq = 0.0
            for n, p in current_params:
                if n not in snapshot_dict or not p.requires_grad:
                    continue
                # snapshot 在 CPU 上——临时移到 GPU，转 fp32 计算避免 fp16 精度问题
                p0 = snapshot_dict[n].to(p.device).float()
                p_t = p.detach().float()
                diff = p_t - p0
                num_sq += diff.pow(2).sum().item()
                den_sq += p0.pow(2).sum().item()
            return (num_sq ** 0.5) / max(den_sq ** 0.5, 1e-8)

        # --- encoder 漂移（spectrum_encoder 可训练参数）---
        if self._finetune_snapshots['encoder']:
            drift = _compute_drift(
                self.spectrum_encoder.named_parameters(),
                self._finetune_snapshots['encoder'],
            )
            self.log("hp/finetune_encoder_param_drift", drift,
                     on_epoch=True, sync_dist=True)

        # --- spectrum_head 漂移 ---
        if self._finetune_snapshots['spectrum_head']:
            drift = _compute_drift(
                self.precursor_encoder.spectrum_head.named_parameters(),
                self._finetune_snapshots['spectrum_head'],
            )
            self.log("hp/finetune_spectrum_head_param_drift", drift,
                     on_epoch=True, sync_dist=True)

        # --- shared_bottom 漂移 ---
        if self._finetune_snapshots['shared_bottom']:
            shared_bottom_modules = [
                ('mass_proj', self.precursor_encoder.mass_proj),
                ('mass_norm', self.precursor_encoder.mass_norm),
                ('charge_encoder', self.precursor_encoder.charge_encoder),
                ('charge_norm', self.precursor_encoder.charge_norm),
            ]
            current = []
            for mod_name, mod in shared_bottom_modules:
                for n, p in mod.named_parameters():
                    current.append((f'{mod_name}.{n}', p))
            drift = _compute_drift(current, self._finetune_snapshots['shared_bottom'])
            self.log("hp/finetune_shared_bottom_param_drift", drift,
                     on_epoch=True, sync_dist=True)

    def _log_history(self) -> None:
        """输出日志"""
        if len(self._history) == 0:
            return
        if len(self._history) == 1:
            if self._mode=='pretrain':
                header = "Step\tPretrain loss\t"
            else:
                header = "Step\tTrain loss\tValid loss\t"
            logger.info(header)

        metrics = self._history[-1]
        if metrics["step"] % self.n_log == 0:
            if self._mode=='pretrain':
                msg = "%i\t%.6f"
                vals = [
                    metrics["step"],
                    metrics.get("pretrain", np.nan),
                ]
            else:
                msg = "%i\t%.6f\t%.6f"
                vals = [
                    metrics["step"],
                    metrics.get("train", np.nan),
                    metrics.get("valid", np.nan),
                ]

            logger.info(msg, *vals)

class CosineWarmupScheduler_old(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by cosine
    shaped decay.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning
        rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the
        learning rate.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_iters: int, cosine_schedule_period_iters: int):
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        if self.cosine_schedule_period_iters <= 0:
            return 1.0

        progress = min(epoch, self.cosine_schedule_period_iters) / self.cosine_schedule_period_iters
        lr_factor = 0.5 * (1 + np.cos(np.pi * progress))

        if epoch <= self.warmup_iters:
            lr_factor *= epoch / max(self.warmup_iters, 1)

        return lr_factor

class CosineWarmupScheduler(torch.optim.lr_scheduler.LRScheduler):
    """
    Linear warm-up followed by cosine-shaped (half period) decay.

    lr(t) = base_lr * warmup(t) * cosine(t)
      warmup(t) = (t + 1) / warmup_iters    for t < warmup_iters, else 1
      cosine(t) = 0.5 * (1 + cos(pi * min(t, period) / period))
    """
    def __init__(self, optimizer, warmup_iters: int, cosine_schedule_period_iters: int):
        if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, numbers.Integral) or warmup_iters < 0:
            raise TypeError(f"warmup_iters must be a non-negative int, got {warmup_iters!r}")
        if isinstance(cosine_schedule_period_iters, bool) or not isinstance(cosine_schedule_period_iters,
                                                                            numbers.Integral) or cosine_schedule_period_iters <= 0:
            raise TypeError(
                f"cosine_schedule_period_iters must be a positive int, "
                f"got {cosine_schedule_period_iters!r}"
            )
        self.warmup_iters = int(warmup_iters)
        self.cosine_schedule_period_iters = int(cosine_schedule_period_iters)
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        progress = min(epoch, self.cosine_schedule_period_iters) / self.cosine_schedule_period_iters
        lr_factor = 0.5 * (1.0 + np.cos(np.pi * progress))

        if self.warmup_iters > 0 and epoch < self.warmup_iters:
            lr_factor *= (epoch + 1) / self.warmup_iters  # +1：避免第 0 步 lr=0 空转

        return lr_factor