import sys
import numpy as np
import math
from math import ceil
import einops
import torch
from torch import nn
from typing import Sequence, List, Union, Iterable
import pprint as pprint
from deepdiff import DeepDiff

from sortedcontainers import SortedDict, SortedSet
import torch.nn.functional as F

from .ModelMixin import ModelMixin
from .utils import UTILS

import logging
logger = logging.getLogger("PepGo")


#-------------------------Classes for sharing-------------------------

#-------------------------Classes for Spectra-------------------------
class FourierFeatures(torch.nn.Module):
    def __init__(self, strategy, x_min, x_max, trainable=False, funcs='both', sigma=10, num_freqs=256, fourier_power=1.0):
        assert strategy in {'random', 'voronov_et_al', 'lin_float_int', 'voronov_power'}
        assert funcs in {'both', 'sin', 'cos'}
        assert x_min < 1
        assert num_freqs >= 3

        super().__init__()
        self.funcs = funcs
        self.strategy = strategy
        self.trainable = trainable
        self._utils = UTILS()

        if self.strategy == 'random':
            b = torch.randn(num_freqs, dtype=torch.float64) * sigma
        elif self.strategy == 'voronov_et_al':
            b = torch.tensor(
                [1 / (x_min * (x_max / x_min) ** (2 * i / (num_freqs - 2))) for i in range(1, num_freqs)],
                dtype=torch.float64,
            )
        elif self.strategy == 'lin_float_int':
            b = torch.tensor(
                [1 / (x_min * i) for i in range(2, ceil(1 / x_min), 2)] +
                [1 / (1 * i) for i in range(2, ceil(x_max), 1)],
                dtype=torch.float64,
            )
        elif self.strategy == 'voronov_power':
            # ============================================================================
            # voronov_power strategy
            # Reference: Voronov et al., "Multi-scale Sinusoidal Embeddings Enable Learning on
            # High Resolution Mass Spectrometry Data", arXiv 2022.
            # DOI: https://doi.org/10.48550/arXiv.2207.02980
            # This is a modified version of the multi-scale sinusoidal embedding, with an
            # additional `power` parameter to control frequency distribution:
            #   t = (i / (N-1)) ** power
            #   freq = (1/x_min) * (x_max/x_min)^(-t)
            # where N = num_freqs, i = 0..N-1.
            #
            # - power = 1.0: uniform distribution on log scale (standard multi-scale).
            # - power > 1.0: more frequencies assigned to the high-frequency end
            #   (sensitive to small mass differences, e.g., < 1 Da).
            # - power < 1.0: more frequencies assigned to the low-frequency end
            #   (sensitive to large mass differences).
            #
            # For peptide sequencing, power > 1 is recommended to focus on fine mass
            # differences (e.g., K vs Q, 0.036 Da).
            # ============================================================================
            # 生成 0 到 N-1 的索引
            indices = torch.arange(num_freqs, dtype=torch.float64)

            # 归一化到 [0, 1]，并施加 power 次方
            t = (indices / (num_freqs - 1)) ** fourier_power

            # 计算频率：从低到高，但偏向高频
            # 注意：这里 1/x_min 是最大频率，1/x_max 是最小频率
            b = (1 / x_min) * ((x_max / x_min) ** (-t))
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        b = b.unsqueeze(0)
        if self.trainable:
            # 频率矩阵在 fp64 下计算以保证精度，但作为可训练参数以 fp32 存储：
            # 优化器状态（m/v）随之是 fp32，省显存/提速；
            # forward 中会 .double() 扩回 fp64 参与计算，精度不受影响。
            b = b.to(torch.float32)
            self.b = torch.nn.Parameter(b, requires_grad=True)
        else:
            self.register_buffer('b', b)

    def forward(self, x):
        # fp64 算相位，避免 fp32 下大数累加误差
        #self._utils.parse_var(x,'a')
        phase = 2.0 * torch.pi * (x.double() @ self.b.double())  # fp64
        # 归约到 [0, 2π)
        #self._utils.parse_var(phase,'b')
        phase = torch.remainder(phase, 2.0 * torch.pi)  # fp64, ∈ [0, 2π)
        # 此时数值小，cast fp32 安全（误差 ~1e-7）
        x = phase.float()
        #self._utils.parse_var(phase,'c')
        #self._utils.parse_var(x,'d')

        if self.funcs == 'both':
            x = torch.cat((torch.cos(x), torch.sin(x)), dim=-1)
        elif self.funcs == 'cos':
            x = torch.cos(x)
        elif self.funcs == 'sin':
            x = torch.sin(x)

        #self._utils.parse_var(x, 'e')
        return x

    def num_features(self):
        return self.b.shape[1] if self.funcs != 'both' else 2 * self.b.shape[1]

class FeedForward(nn.Module):
    def __init__(
            self,
            in_dim,
            out_dim,
            hidden_dim,
            depth=None,
            act_last=True,
            act=nn.ReLU,
            bias=True,
            dropout=0
        ):
        super().__init__()
        self.out_dim = out_dim
        if isinstance(hidden_dim, int):
            assert depth is not None
            hidden_dim = [hidden_dim] * depth
        elif hidden_dim == 'interpolated':
            assert depth is not None
            hidden_dim = self.interpolate_interval(a=in_dim, b=out_dim, n=depth - 1, only_inter=True, rounded=True)
        elif isinstance(hidden_dim, Sequence):  # e.g. is List or Tuple
            depth = len(hidden_dim)
        else:
            raise ValueError

        self.ff = nn.ModuleList([])
        for l in range(depth):
            d1 = hidden_dim[l - 1] if l != 0 else in_dim
            d2 = hidden_dim[l] if l != depth - 1 else out_dim
            self.ff.append(nn.Linear(d1, d2, bias=bias))
            if l != depth - 1:
                self.ff.append(nn.Dropout(p=dropout))
            if l != depth - 1 or act_last:
                self.ff.append(act())
        self.ff = nn.Sequential(*self.ff)

    @staticmethod
    def interpolate_interval(a, b, n, only_inter=False, rounded=False):
        """
        :param a: Start point.
        :param b: End point.
        :param n: Num. of steps.
        :param only_inter: Does not return interval ends a and b.
        :param rounded:
        """
        x_min, x_max = min(a, b), max(a, b)
        res = [x_min + i * (x_max - x_min) / (n + 1) for i in
               range(1 if only_inter else 0, n + 1 if only_inter else n + 2)]
        if x_max == a:
            res.reverse()
        if rounded:
            res = [round(x) for x in res]
        return res

    def forward(self, x):
        return self.ff(x)

class PrecursorEncoder(nn.Module):
    """
    唯一的 precursor 编码入口
    Shared conditioning encoder（shared bottom + task-specific heads）

    架构：
        precursor (mass, charge)
              │
              ▼
        ┌─────────────────────────────────────────┐
        │  shared bottom（两个下游任务共享参数）    │
        │  mass_proj → mass_norm                  │
        │  charge_encoder → charge_norm           │
        │  → h_base: (b, 2d)                      │
        └─────────────────────────────────────────┘
              │
       ┌──────┴──────┐
       ▼             ▼
  spectrum_head   peptide_head
  (AdaLN 调制)    (Decoder global token)

    ============================================================================
    设计依据与文献
    ============================================================================
    核心动机：precursor（mass, charge）是谱图峰与肽段序列的共同物理上游。
    若两个下游任务各自独立编码 precursor，等于让同一份物理信息在两个表示
    空间里被重新发现——信息上冗余，优化上可能得到彼此不一致的 precursor
    表示。Shared bottom 让 precursor 只被编码一次，两个下游从同一 `h_base`
    出发，再各自特化。

    1. Shared-Bottom / Hard Parameter Sharing 的原始出处
       - Rich Caruana, "Multitask Learning",
         Machine Learning, 28(1): 41-75, 1997.
         核心主张：多个任务并行学习并共享底层表示，一个任务学到的内容
         可以帮助其他任务学得更好。本文是"共享底层 + 任务特定头"结构的
         原始来源，也是本实现的直接依据。

    2. "Hard Parameter Sharing" 这一术语的系统归纳
       - Sebastian Ruder, "An Overview of Multi-Task Learning in Deep
         Neural Networks", arXiv:1706.05137, 2017.
         将"共享底层隐藏层 + 各任务独立输出头"归纳为 hard parameter
         sharing，并讨论了其过拟合风险低但易受任务冲突影响的两面性。

    3. Shared-Bottom 的已知缺陷：任务冲突 / 跷跷板现象
       - Jiaqi Ma et al., "Modeling Task Relationships in Multi-task
         Learning with Multi-gate Mixture-of-Experts",
         KDD 2018.
         指出单一 shared bottom 在任务相关性弱时会被强任务主导。
       - Hongyan Tang et al., "Progressive Layered Extraction (PLE):
         A Novel Multi-Task Learning (MTL) Model for Personalized
         Recommendations", RecSys 2020 (Best Long Paper).
         显式分离共享组件与任务特定组件以缓解跷跷板现象。
       对本实现的含义：mz 重建 loss（12000 类）与 peptide CE（~30 类）
       梯度尺度差异大，shared bottom 会被 mz loss 主导。实践上应在监督
       阶段冻结 shared bottom，只训练 peptide_head（见下方 forward_peptide
       的注释）。

    4. 生物信息学中的同构应用
       - "Multi-task bioassay pre-training for protein-ligand binding affinity prediction",
         Briefings in Bioinformatics, 2024.
         采用 shared-bottom（hard parameter sharing）：所有任务共享同一底层编码器，上层保留多个任务特定预测头。
         与本场景同构——共享的 precursor 底层 → AdaLN 调制 / global token 两个下游。
     ============================================================================
    """

    def __init__(self, configs=None):
        super().__init__()
        self._utils = UTILS()
        self._configs = configs

        self.max_charge = self._configs.Model.Precursor.get('max_charge')
        self.d_model = self._configs.Model.Architecture.get('d_model')
        self.fourier_strategy = self._configs.Model.Architecture.get('fourier_strategy')
        self.precursor_mass_fourier_num_freqs = self._configs.Model.Architecture.get('precursor_mass_fourier_num_freqs')
        self.precursor_mass_fourier_power = self._configs.Model.Architecture.get('precursor_mass_fourier_power')
        self.fourier_trainable = self._configs.Model.Architecture.get('fourier_trainable')
        self.funcs = self._configs.Model.Architecture.get('funcs')
        self.precursor_min_mass = self._configs.Model.Architecture.get('precursor_min_mass')
        self.precursor_max_mass = self._configs.Model.Architecture.get('precursor_max_mass')

        self.precursor_mass_fourier = FourierFeatures(
            strategy=self.fourier_strategy,
            x_min=self.precursor_min_mass,
            x_max=self.precursor_max_mass,
            num_freqs=self.precursor_mass_fourier_num_freqs,
            fourier_power=self.precursor_mass_fourier_power,
            trainable=self.fourier_trainable,
            funcs=self.funcs
        )

        # ==================== shared bottom ====================
        # 两个下游任务共享这部分参数：precursor 信息只在这里被编码一次。
        #
        # 这是 Caruana (1997) "Multitask Learning" 的 hard parameter sharing
        # 结构（术语见 Ruder 2017, arXiv:1706.05137）：多个任务共享底层隐藏
        # 层，上层各自特化。
        #
        # 注意：mz loss（12000 类）与 peptide loss（~30 类）梯度尺度差异大，
        # shared bottom 会被 mz loss 主导（MMoE, KDD 2018; PLE, RecSys 2020
        # 讨论的任务冲突/跷跷板现象）。监督阶段建议冻结此部分，只训
        # peptide_head，详见 forward_peptide 的注释。
        self.mass_proj = torch.nn.Linear(self.precursor_mass_fourier.num_features(), self.d_model)
        self.mass_norm = torch.nn.LayerNorm(self.d_model)
        self.charge_encoder = torch.nn.Embedding(self.max_charge + 1, self.d_model)
        self.charge_norm = torch.nn.LayerNorm(self.d_model)

        # ==================== task-specific heads ====================
        # spectrum_head：给 AdaLN 生成 (γ, β) 调制信号。
        #
        # 注意：这里不要零初始化最后一层！
        # ada_lns 的零初始化已经提供了恒等起点（DiT adaLN-Zero:
        # Peebles & Xie, "Scalable Diffusion Models with Transformers",
        # ICCV 2023, arXiv:2212.09748）；若这里再零初始化，则 cond_embed ≡ 0，
        #   ∂L/∂W_ada       = ∂L/∂γ · cond_embedᵀ = 0
        #   ∂L/∂cond_embed  = ∂L/∂γ · W_adaᵀ       = 0
        # 形成双向死锁，条件通路永远启动不了（本项目已踩过此坑）。
        self.spectrum_head = torch.nn.Sequential(
            torch.nn.Linear(2 * self.d_model, 2 * self.d_model),
            torch.nn.GELU(),
            torch.nn.Linear(2 * self.d_model, self.d_model),
        )

        # peptide_head：给 TransformerDecoder 生成 global token。
        #
        # 尾部必须 LayerNorm：
        #   - 与 token_encoder 输出、positional_encoder 输出同量级（std ≈ 1）
        #   - 避免 global token（位置 0）主导 decoder 的 self-attention
        #   - 单独一个 LN 让 peptide 端量级不受 spectrum 端训练动态影响
        #     （对应 Ruder 2017 中 hard sharing 下任务输出尺度需各自稳定的
        #      讨论；也对应 MMoE/PLE 把任务特定塔独立出来的动机）
        self.peptide_head = torch.nn.Sequential(
            torch.nn.Linear(2 * self.d_model, self.d_model),
            torch.nn.GELU(),
            torch.nn.Linear(self.d_model, self.d_model),
            torch.nn.LayerNorm(self.d_model),
        )

        #Debugging===========================================================================
        # 旧版 PeptideDecoder 里的 mass_encoder / charge_encoder 搬到这里
        self.charge_encoder_casanovo = torch.nn.Embedding(self.max_charge, self.d_model)
        self.mass_encoder_casanovo = FloatEncoder(self.d_model)
        #Debugging===========================================================================

    # ---------- 共享底层 ----------
    def encode_base(self, precursors_mass, precursors_charge):
        """
        两个下游任务共享的 precursor 表示（Caruana 1997 的 shared bottom）。

        :param precursors_mass:   (b,) 或 (b, 1)，前体质量
        :param precursors_charge: (b,) 或 (b, 1)，前体电荷（0 表示未知）
        :return: h_base (b, 2d)，mass 与 charge 的拼接表示
        """
        # 统一形状为 (b,)
        precursors_mass = precursors_mass.flatten()
        precursors_charge = precursors_charge.flatten()

        # ---- mass 编码 ----
        mass_clamped = precursors_mass.clamp(self.precursor_min_mass, self.precursor_max_mass)
        mass_fourier = self.precursor_mass_fourier(mass_clamped[..., None])   # (b, 1, F)
        masses = self.mass_norm(self.mass_proj(mass_fourier)).squeeze(1)      # (b, d)

        # ---- charge 编码 ----
        # charge=0 表示"未知电荷"，clamp 保证 embedding 索引合法 (0..max_charge)
        charge_idx = precursors_charge.int().clamp(min=0, max=self.max_charge)
        charges = self.charge_norm(self.charge_encoder(charge_idx))           # (b, d)

        # ---- 拼接 ----
        h_base = torch.cat([masses, charges], dim=-1)                         # (b, 2d)
        return h_base

    # ---------- 下游 head ----------
    def forward_spectrum(self, precursors_mass, precursors_charge):
        """
        spectrum 分支：生成 AdaLN 调制条件。

        对应 shared bottom 结构的第一个任务塔（Ruder 2017 的
        "task-specific tower"），输出 (b, 1, d) 供 TransformerEncoder
        的 AdaLN 使用。

        :return: cond_embed (b, 1, d)
        """
        h_base = self.encode_base(precursors_mass, precursors_charge)
        return self.spectrum_head(h_base).unsqueeze(1)   # (b, 1, d)

    def forward_peptide(self, precursors_mass, precursors_charge):
        """
        peptide 分支：生成 TransformerDecoder 的 global token。

        对应 shared bottom 结构的第二个任务塔，输出 (b, d)，与
        token_encoder 输出同量级。

        训练策略说明（对应 MMoE, KDD 2018 与 PLE, RecSys 2020 指出的
        任务冲突问题）：
        - 预训练阶段：仅 mz loss 驱动 shared bottom，peptide 分支不参与。
        - 监督阶段：可以冻结 shared bottom（对mass_proj / charge_encoder等使用requires_grad=False），
        只训练 peptide_head 与 decoder，避免 mz loss 的梯度主导 precursor 表示、损害其物理一致性。
        若确需联合训练，可对 peptide 分支梯度做缩放，或在 shared bottom
        之后引入门控（MMoE）以缓解 seesaw 现象。

        :return: global_token (b, 1, d)，已 unsqueeze 便于直接拼接到 token 序列前端
        """
        h_base = self.encode_base(precursors_mass, precursors_charge)
        return self.peptide_head(h_base).unsqueeze(1)   # (b, 1, d)

    def forward(self, precursors_mass, precursors_charge):
        raise NotImplementedError(
            "Use forward_spectrum() or forward_peptide() explicitly."
        )

class PeakEncoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self._utils = UTILS()
        self._configs = configs

        self.d_model = self._configs.Model.Architecture.get('d_model')

        self.fourier_strategy = self._configs.Model.Architecture.get('fourier_strategy')
        self.peak_min_mz = self._configs.Model.Architecture.get('peak_min_mz')
        self.peak_max_mz = self._configs.Model.Architecture.get('peak_max_mz')
        self.peak_mz_fourier_num_freqs = self._configs.Model.Architecture.get('peak_mz_fourier_num_freqs')
        self.peak_mz_fourier_power = self._configs.Model.Architecture.get('peak_mz_fourier_power')

        self.peak_min_intensity = self._configs.Model.Architecture.get('peak_min_intensity')
        self.peak_max_intensity = self._configs.Model.Architecture.get('peak_max_intensity')
        self.peak_intensity_fourier_num_freqs = self._configs.Model.Architecture.get('peak_intensity_fourier_num_freqs')
        self.peak_intensity_fourier_power = self._configs.Model.Architecture.get('peak_intensity_fourier_power')

        self.peak_feedforward_hidden_dim = self._configs.Model.Architecture.get('peak_feedforward_hidden_dim')
        self.peak_feedforward_depth = self._configs.Model.Architecture.get('peak_feedforward_depth')
        self.ff_bias = self._configs.Model.Architecture.get('ff_bias')

        self.echo_min_mz = self._configs.Model.Architecture.get('echo_min_mz', self.peak_min_mz)
        self.echo_max_mz = self._configs.Model.Architecture.get('echo_max_mz', self.peak_max_mz)
        self.echo_fourier_num_freqs = self._configs.Model.Architecture.get('echo_fourier_num_freqs')
        self.echo_fourier_power = self._configs.Model.Architecture.get('echo_fourier_power')

        self.fourier_trainable = self._configs.Model.Architecture.get('fourier_trainable')
        self.use_echo = self._configs.Model.Architecture.get('use_echo')
        self.dropout = self._configs.Model.Architecture.get('dropout')

        # ========== 傅里叶特征编码器 for mz ==========
        self.fourier_mz = FourierFeatures(
            strategy = self.fourier_strategy,
            num_freqs = self.peak_mz_fourier_num_freqs,
            fourier_power = self.peak_mz_fourier_power,
            x_min = self.peak_min_mz,
            x_max = self.peak_max_mz,
            trainable = self.fourier_trainable
        )

        # ========== 傅里叶特征编码器 for echo ==========
        self.fourier_echo = FourierFeatures(
            strategy = self.fourier_strategy,
            num_freqs = self.echo_fourier_num_freqs,
            fourier_power = self.echo_fourier_power,
            x_min = self.echo_min_mz,
            x_max = self.echo_max_mz,
            trainable = self.fourier_trainable
        )

        # ========== 傅里叶特征编码器 for intensity ==========
        self.fourier_intensity = FourierFeatures(
            strategy = self.fourier_strategy,
            num_freqs = self.peak_intensity_fourier_num_freqs,
            fourier_power = self.peak_intensity_fourier_power,
            x_min = self.peak_min_intensity,
            x_max = self.peak_max_intensity,
            trainable = self.fourier_trainable
        )

        # FFN 将傅里叶特征映射到 self.d_model
        self.ff_fourier_mz = FeedForward(
            in_dim = self.fourier_mz.num_features(),
            out_dim =self.d_model,
            hidden_dim = self.peak_feedforward_hidden_dim,
            depth = self.peak_feedforward_depth,
            dropout = self.dropout,
            bias = self.ff_bias
        )

        # FFN 将傅里叶特征映射到 self.d_model
        self.ff_fourier_intensity = FeedForward(
            in_dim = self.fourier_intensity.num_features(),
            out_dim = self.d_model,
            hidden_dim = self.peak_feedforward_hidden_dim,
            depth = self.peak_feedforward_depth,
            dropout = self.dropout,
            bias = self.ff_bias
        )

    def num_features(self):
        return self.ff_fourier_mz.out_dim, self.ff_fourier_intensity.out_dim

    def forward(self, X: torch.Tensor):
        mz = X[..., [0]]
        intensity = X[..., [1]]
        mz_fourier = self.fourier_mz(mz)
        echo_fourier = self.fourier_echo(mz) if self.use_echo else None
        intensity_fourier = self.fourier_intensity(intensity)

        mz_fourier_ff = self.ff_fourier_mz(mz_fourier)
        intensity_fourier_ff = self.ff_fourier_intensity(intensity_fourier)

        padding_mask = (mz == 0).squeeze(-1)

        return mz_fourier_ff, intensity_fourier_ff, padding_mask, echo_fourier

class PeakDecoder(torch.nn.Module):
    def __init__(self, configs=None):
        super().__init__()
        self._configs = configs

        self.peak_max_mz = self._configs.Model.Architecture.get('peak_max_mz')
        self.hot_mz_bin_size = self._configs.Model.Architecture.get('hot_mz_bin_size')
        self.num_classes = self.num_hot_classes(
            max_val=self.peak_max_mz,
            bin_size=self.hot_mz_bin_size
        )

        self.d_model = self._configs.Model.Architecture.get('d_model')
        self.dropout = self._configs.Model.Architecture.get('dropout')

        # ========== 预训练输出头 ==========
        # m/z 预测头（分类）
        self.ff_out = FeedForward(
            in_dim=self.d_model,
            hidden_dim=self.d_model,
            out_dim=self.num_classes,
            depth=1,
            act_last=False,
            dropout=self.dropout,
            bias=True
        )

        # 强度预测头（分类）
        self.ff_out_intens = FeedForward(
            in_dim=self.d_model,
            hidden_dim=self.d_model,
            out_dim=self.num_hot_classes(max_val=1.0, bin_size=0.05),  # 20 个强度 bin (0-1, 0.05步长)
            depth=1,
            act_last=False,
            dropout=self.dropout,
            bias=False
        )

    def num_hot_classes(self, max_val: float, bin_size: float) -> int:
        num_classes = max_val / bin_size
        assert num_classes == int(num_classes)
        return int(num_classes)

    def to_classes(self,
            vals: torch.Tensor,
            special_vals: List[float] = ()
    ) -> torch.Tensor:
        """ Assumes that last dimension of mzs is singleton. """
        special_masks = [vals == v for v in special_vals]
        classes = torch.round(vals / self.hot_mz_bin_size).long()
        classes = classes.clamp(max=self.num_classes - 1)  # clamp not to have a separate class for max_mz
        for i, m in enumerate(special_masks):
            classes[m] = self.num_classes + i
        return classes

    def to_hot(self, vals: torch.Tensor, dtype=torch.double):
        """ Assumes that last dimension of mzs is singleton. """
        classes = self.to_classes(vals)
        hots = F.one_hot(classes, num_classes=self.num_classes)
        return hots.squeeze(dim=-2).to(dtype)

    def forward(self, x):
        return self.ff_out(x)

class SpectrumEncoder(nn.Module):
    def __init__(self, configs = None):
        super().__init__()
        if configs is None:
            raise ValueError("configs must be provided")

        self._configs = configs
        self._utils = UTILS()

        self.dim_feedforward = self._configs.Model.Architecture.get('dim_feedforward')
        self.peak_encoder = PeakEncoder(configs)
        self.transformer_encoder = TransformerEncoder(configs)

    def forward(
            self,
            spectra: torch.Tensor,
            spectrum_cond,
            *args: torch.Tensor,
            mask: torch.Tensor | None = None,
            **kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Encode the peaks
        mz_encoded, intensity_encoded, padding_mask, echo_fourier = self.peak_encoder(spectra)

        out = self.transformer_encoder(
            spectrum_cond,
            mz_encoded,
            intensity_encoded,
            padding_mask,
            echo_fourier
        )

        return out, padding_mask, echo_fourier

class TransformerEncoder(nn.Module):
    """Self-attention Transformer Encoder"""
    def __init__(self, configs):
        super().__init__()
        self._utils = UTILS()
        self._configs = configs

        self.d_model = self._configs.Model.Architecture.get('d_model')
        self.n_heads = self._configs.Model.Architecture.get('n_heads')

        self.dim_feedforward = self._configs.Model.Architecture.get('dim_feedforward')
        self.n_layers = self._configs.Model.Architecture.get('n_layers')
        self.dropout = self._configs.Model.Architecture.get('dropout')

        self.pre_norm = self._configs.Model.Architecture.get('pre_norm')
        self.scnorm = self._configs.Model.Architecture.get('scnorm')
        self._gradient_checkpointing = False

        self.atts = torch.nn.ModuleList([MultiheadAttention(configs) for _ in range(self.n_layers)])
        self.ffs = torch.nn.ModuleList([tFeedForward(configs) for _ in range(self.n_layers)])

        num_scales = self.n_layers * 2 + 1 if self.pre_norm else self.n_layers * 2
        if self.scnorm:
            self.scales = torch.nn.ModuleList([ScaleNorm(self.d_model ** 0.5) for _ in range(num_scales)])
        else:
            self.scales = torch.nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(num_scales)])

        # ============================================================================
        # Per-layer AdaLN (Adaptive Layer Normalization with Zero-init)
        #
        # 每层独立的 Linear(d, 4d)，从全局条件 cond_embed 生成 γ₁,β₁,γ₂,β₂，
        # 在 LayerNorm 后、Attn / FFN 前做逐特征仿射调制：
        #     h = LN(x) * (1 + γ) + β
        #
        # 理论来源：
        #   [1] Peebles & Xie, "Scalable Diffusion Models with Transformers",
        #       ICCV 2023, arXiv:2212.09748.  (adaLN-Zero)
        #   [2] Perez et al., "FiLM: Visual Reasoning with a General Conditioning
        #       Layer", AAAI 2018, arXiv:1709.07871.  (Feature-wise Linear Modulation)
        #   [3] Karras et al., "A Style-Based Generator Architecture for Generative
        #       Adversarial Networks", CVPR 2019.  (AdaIN, 逐层注入全局条件)
        #
        # DiT 的 adaLN-Zero 用 2 层 MLP 从条件预测 (γ, β)，并零初始化最后一层，
        # 使训练初期每个 block 退化为恒等映射：
        #     W₂ = 0  →  γ = β = 0  →  h = LN(x) * 1 + 0 = LN(x)
        # 本实现沿用这一策略，但把 `γ` 写成 `1 + γ` 而非 `γ`，
        # 使零初始化时 `h = LN(x)` 保持不变，等价于 DiT 的恒等起点。
        #
        # 与 cross-attention 相比，AdaLN 的优势：
        #   - 输出空间是 d 维逐元素调制，而非 n_heads 维凸组合（2-token cross-attn 的瓶颈）
        #   - 计算更便宜：逐元素乘加 vs softmax + 加权
        #   - 语义更匹配：mass/charge 是全局标量条件，不是可变数量的上下文
        # ============================================================================

        # ---------- 每层 AdaLN：一次生成 γ1,β1,γ2,β2 ----------
        self.ada_lns = torch.nn.ModuleList([
            torch.nn.Linear(self.d_model, 4 * self.d_model) for _ in range(self.n_layers)
        ])
        for ada in self.ada_lns:
            torch.nn.init.zeros_(ada.weight)
            torch.nn.init.zeros_(ada.bias)

        self.peak_combiner = torch.nn.Linear(2 * self.d_model, self.d_model, bias=False)

    def gradient_checkpointing_enable(self):
        self._gradient_checkpointing = True

    def _layer_forward(self, i, x, src_mask, echo_fourier, spectrum_cond=None):
        pre_norm = self.pre_norm
        post_norm = not pre_norm
        att = self.atts[i]
        ff = self.ffs[i]
        att_scale = self.scales[2 * i]
        ff_scale = self.scales[2 * i + 1]

        # 本层的 γ/β
        if spectrum_cond is not None:
            # AdaLN: h = LN(x) * (1 + γ) + β
            # Refs: DiT (Peebles & Xie, ICCV 2023, arXiv:2212.09748);
            #       FiLM (Perez et al., AAAI 2018, arXiv:1709.07871);
            #       StyleGAN AdaIN (Karras et al., CVPR 2019)
            gamma1, beta1, gamma2, beta2 = self.ada_lns[i](spectrum_cond).chunk(4, dim=-1)
        else:
            gamma1 = beta1 = gamma2 = beta2 = None

        # ---- Self-Attention with AdaLN ----
        residual = x
        h = att_scale(x) if pre_norm else x
        if gamma1 is not None:
            h = h * (1 + gamma1) + beta1
        h, _ = att(q=h, k=h, v=h, mask=src_mask, echo_fourier=echo_fourier)
        x = residual + F.dropout(h, p=self.dropout, training=self.training)
        x = att_scale(x) if post_norm else x

        # ---- Feed-Forward with AdaLN ----
        residual = x
        h = ff_scale(x) if pre_norm else x
        if gamma2 is not None:
            h = h * (1 + gamma2) + beta2
        h = ff(h)
        x = residual + F.dropout(h, p=self.dropout, training=self.training)
        x = ff_scale(x) if post_norm else x
        return x

    def forward(self, spectrum_cond, mz_encoded, intensity_encoded, padding_mask, echo_fourier):
        peaks_encoded = torch.cat([mz_encoded, intensity_encoded], dim=-1)
        peaks = self.peak_combiner(peaks_encoded)
        src_mask = padding_mask

        x = F.dropout(peaks, p=self.dropout, training=self.training)
        for i in range(self.n_layers):
            if self._gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    self._layer_forward, i, x, src_mask, echo_fourier, spectrum_cond,
                    use_reentrant=False,
                )
            else:
                x = self._layer_forward(i, x, src_mask, echo_fourier, spectrum_cond)

        x = self.scales[-1](x) if self.pre_norm else x
        return x

class FocalLoss(nn.Module):
    def __init__(self, gamma, alpha=None, binary=False, return_softmax_out=False):
        """
        Focal Loss for binary and multiclass classification.

        Reference: Lin et al., "Focal Loss for Dense Object Detection",
                   ICCV 2017. https://arxiv.org/pdf/1708.02002v2.pdf

        :param gamma: Focusing parameter >= 0. gamma=0 recovers plain (weighted) CE.
        :param alpha: Class balancing weight. Default None (no reweighting).
                      - binary=True:  a scalar in (0, 1), applied to the positive class;
                                      the negative class is weighted by (1 - alpha).
                      - binary=False: must be None — alpha is not implemented for
                                      multiclass (raises NotImplementedError otherwise).
        :param binary: If True, use binary focal loss on logits of shape (...).
                       If False, use multiclass focal loss on logits (..., C) with
                       one-hot targets (..., C).
        :param return_softmax_out: If True, forward() returns `(loss, probs)` where
                                   `probs = softmax(logits)` (multiclass) or
                                   `probs = sigmoid(logits)` (binary), matching the
                                   input logits shape. Default False.

        Notes
        -----
        - `forward()` returns an **unreduced** loss (same shape as the targets
          after argmax for multiclass, or as `targets` for binary). The caller is
          responsible for normalization, e.g.
              `(loss * mask).sum() / mask.sum().clamp(min=1)`
          Do **not** use `.mean()` on the return value unless the mask is all-ones;
          otherwise padding positions would leak into the denominator.
        - The focal term `(1 - p_t)**gamma` is **detached** from the gradient graph
          (both branches), following the original Lin et al. implementation where
          focal loss acts as a pure reweighting on top of the cross-entropy gradient.
        """
        super().__init__()
        self._utils = UTILS()
        self.binary = binary
        self.gamma = float(gamma)
        assert self.gamma >= 0
        # Store alpha as a Python float to avoid ambiguous tensor-bool asserts and
        # to keep later `targets * self.alpha` operations dtype-agnostic.
        if alpha is not None:
            if not self.binary:
                raise NotImplementedError('Alpha weighting is currently implemented only for binary classification.')
            if isinstance(alpha, torch.Tensor):
                assert alpha.numel() == 1, f'alpha must be scalar, got shape {alpha.shape}'
                alpha = alpha.item()
            assert 0 < alpha < 1, f'alpha must be in (0,1), got {alpha}'
        self.alpha = alpha
        self.return_softmax_out = return_softmax_out

    def forward(self, inputs, targets, mask=None):
        """
        :param inputs: logits, shape (..., num_classes) for multiclass,
                       or shape (...) for binary (logits, NOT probabilities).
        :param targets: one-hot (multiclass) or binary probabilities ∈ [0,1] (binary).
        :param mask: optional, broadcastable with the **unreduced loss** shape
                     (i.e. `targets.argmax(-1).shape` for multiclass,
                     `targets.shape` for binary). If given, loss is
                     multiplied by mask (0 / 1 or 0 / weights).
        :return: Unreduced focal loss of shape (...).
        """
        # ---------- Multiclass ----------
        if not self.binary:
            # log_softmax 数值稳定：内部减 max，不产生 -inf
            log_p = F.log_softmax(inputs, dim=-1)               # (..., C)
            target_idx = torch.argmax(targets, dim=-1)          # (...)
            # gather 一次拿到 target 类的 log 概率（在 log 域稳定），
            # 直接取负号即为 cross-entropy；比 `nll_loss(transpose(...))`
            # 对任意维度输入都更鲁棒，且下面 focal term 复用同一 `log_p_t`
            # 避免了两次 gather。
            log_p_t = log_p.gather(-1, target_idx.unsqueeze(-1)).squeeze(-1)  # (...)
            loss = -log_p_t                                                  # (...)

            if self.gamma > 0:
                p_t = log_p_t.exp()
                #self._utils.parse_var(p_t)
                # clamp 防御 p_t 因浮点误差微 > 1
                fl_term = (1.0 - p_t).clamp(min=0.0) ** self.gamma

                # 沿用原 Lin et al. 的 "reweighting" 语义：focal 权重不参与梯度，
                # 只放大难样本的 CE 梯度（与 binary 分支的 `fl_term.detach()` 一致）。
                loss = fl_term.detach() * loss

            if mask is not None:
                loss = loss * mask

            if self.return_softmax_out:
                return loss, log_p.exp()
            return loss

        # ---------- Binary ----------
        else:
            # 用 logits 版本，内部 sigmoid + log 稳定
            bce = F.binary_cross_entropy_with_logits(
                inputs, targets, reduction='none'
            )                                                   # (...)

            # 正确类的概率 p_t = p·y + (1-p)·(1-y)
            p = torch.sigmoid(inputs)
            p_t = p * targets + (1.0 - p) * (1.0 - targets)     # (...) ∈ [0, 1]

            fl_term = (1.0 - p_t).clamp(min=0.0) ** self.gamma  # (...)

            if self.alpha is not None:
                alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
                fl_term = alpha_t * fl_term

            # 沿用原 Lin et al. 的 "reweighting" 语义：focal 权重不参与梯度，
            # 只放大难样本的 BCE 梯度（与 multiclass 分支的 `fl_term.detach()` 一致）。
            loss = fl_term.detach() * bce

            if mask is not None:
                loss = loss * mask

            if self.return_softmax_out:
                return loss, p                                  # 与 multiclass 接口对齐
            return loss                                         # 与 multiclass 接口对齐：unreduced，由调用方归一化

class MultiheadAttention(nn.Module):
    """
    MultiheadAttention module
    Learned a lot from https://github.com/pytorch/fairseq/blob/master/fairseq/modules/multihead_attention.py
    """
    def __init__(self, configs, mhatype='regular'):
        super().__init__()
        self._utils = UTILS()
        self._configs = configs
        self.d_model = self._configs.Model.Architecture.get('d_model')
        self.n_heads = self._configs.Model.Architecture.get('n_heads')
        self.dropout = self._configs.Model.Architecture.get('dropout')

        self.use_transformer_bias = self._configs.Model.Architecture.get('use_transformer_bias')
        self.attn_mech = self._configs.Model.Architecture.get('attn_mech')
        self.d_echo_params = self._configs.Model.Architecture.get('d_echo_params')
        self.echo_fourier_num_freqs = self._configs.Model.Architecture.get('echo_fourier_num_freqs')

        self.mhatype = mhatype
        assert self.mhatype in {'regular', 'ref'}, \
            f"mhatype must be 'regular' or 'ref', got '{self.mhatype}'"

        if self.d_model % self.n_heads != 0:
            raise ValueError('Required: d_model % n_heads == 0.')

        self.head_dim = self.d_model // self.n_heads
        self.scale = self.head_dim ** -0.5

        # Parameters for linear projections of queries, keys, values and output
        self.weights = torch.nn.Parameter(torch.Tensor(4 * self.d_model, self.d_model))
        if self.use_transformer_bias:
            self.biases = torch.nn.Parameter(torch.Tensor(4 * self.d_model))

        if(self.d_echo_params and self.mhatype=='regular'):
            expected = 2 * self.echo_fourier_num_freqs  # funcs='both' 时为 2×
            assert self.d_echo_params == expected, f"d_echo_params ({self.d_echo_params}) must equal echo_fourier feature dim ({expected})"
            self.lin_echo = nn.Linear(self.d_echo_params, self.n_heads, bias=False)

        # initializing
        # If we do Xavier normal initialization, std = sqrt(2/(2D))
        # but it's too big and causes unstability in PostNorm
        # so we use the smaller std of feedforward module, i.e. sqrt(2/(5D))
        mean = 0
        std = (2 / (5 * self.d_model)) ** 0.5
        nn.init.normal_(self.weights, mean=mean, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.biases, 0.)

        if self.attn_mech == 'additive_v':
            self.additive_v = torch.nn.Parameter(torch.Tensor(self.n_heads, self.head_dim))
            nn.init.normal_(self.additive_v, mean=mean, std=std)

    def forward(self, q, k, v, mask, echo_fourier=None, do_proj_qkv=True):
        """
        TODO: document shapes.

        :param q:
        :param k:
        :param v:
        :param mask:
        :param do_proj_qkv:
        :return:
        """
        bs, n, d = q.size()
        _, n_k, _ = k.size()

        def _split_heads(tensor):
            bsz, length, d_model = tensor.size()
            return tensor.reshape(bsz, length, self.n_heads, self.head_dim).transpose(1, 2)

        if do_proj_qkv:
            q, k, v = self.proj_qkv(q, k, v)

        q = _split_heads(q)
        k = _split_heads(k)
        v = _split_heads(v)

        if self.attn_mech == 'dot-product':
            att_weights = torch.einsum('bhnd,bhdm->bhnm', q, k.transpose(-2, -1))
        elif self.attn_mech == 'additive_v' or self.attn_mech == 'additive_fixed':
            att_weights = (q.unsqueeze(-2) - k.unsqueeze(-3))
            if self.attn_mech == 'additive_v':
                att_weights = (att_weights * self.additive_v.unsqueeze(0).unsqueeze(2).unsqueeze(3))
            att_weights = att_weights.sum(dim=-1)
        else:
            raise NotImplementedError(f'"{self.attn_mech}" attention mechanism is not implemented.')
        att_weights = att_weights * self.scale

        if echo_fourier is not None:
            if self.mhatype == 'ref':
                raise ValueError("ref attention should not receive echoes")
            if self.d_echo_params:
                p = self.lin_echo(echo_fourier).permute(0, 2, 1)  # (b, n_heads, n)
                att_bias = p.unsqueeze(-1) - p.unsqueeze(-2)  # (b, n_heads, n, n) 广播
            else:
                s = echo_fourier.sum(-1) / (echo_fourier.shape[-1] ** 0.5)  # (b, n)
                att_bias = s.unsqueeze(1).unsqueeze(-1) - s.unsqueeze(1).unsqueeze(-2)

            att_weights = att_weights + att_bias

        if mask is not None:
            att_weights.masked_fill_(mask.unsqueeze(1).unsqueeze(2), -1e9)

        att_weights = F.softmax(att_weights, dim=-1)
        att_weights = F.dropout(att_weights, p=self.dropout, training=self.training)
        _att_weights = att_weights.reshape(-1, n, n_k)

        output = torch.bmm(_att_weights, v.reshape(bs * self.n_heads, -1, self.head_dim))
        output = output.reshape(bs, self.n_heads, n, self.head_dim).transpose(1, 2).reshape(bs, n, -1)
        output = self.proj_o(output)

        return output, att_weights

    def proj_qkv(self, q, k, v):
        qkv_same = q.data_ptr() == k.data_ptr() == v.data_ptr()
        kv_same = k.data_ptr() == v.data_ptr()

        if qkv_same:
            q, k, v = self._proj(q, end=3 * self.d_model).chunk(3, dim=-1)
        elif kv_same:
            q = self._proj(q, end=self.d_model)
            k, v = self._proj(k, start=self.d_model, end=3 * self.d_model).chunk(2, dim=-1)
        else:
            q = self.proj_q(q)
            k = self.proj_k(k)
            v = self.proj_v(v)

        return q, k, v

    def _proj(self, x, start=0, end=None):
        weight = self.weights[start:end, :]
        bias = self.biases[start:end] if self.use_transformer_bias else None
        return F.linear(x, weight=weight, bias=bias)

    def proj_q(self, q):
        return self._proj(q, end=self.d_model)

    def proj_k(self, k):
        return self._proj(k, start=self.d_model, end=2 * self.d_model)

    def proj_v(self, v):
        return self._proj(v, start=2 * self.d_model, end=3 * self.d_model)

    def proj_o(self, x):
        return self._proj(x, start=3 * self.d_model)

class tFeedForward(nn.Module):
    """FeedForward"""
    def __init__(self, configs):
        super().__init__()
        self._utils = UTILS()
        self._configs = configs

        self.dropout = self._configs.Model.Architecture.get('dropout')
        self.d_model = self._configs.Model.Architecture.get('d_model')
        self.dim_feedforward = self._configs.Model.Architecture.get('dim_feedforward')
        self.use_transformer_bias = self._configs.Model.Architecture.get('use_transformer_bias')
        self.in_proj = nn.Linear(self.d_model, self.dim_feedforward, bias=self.use_transformer_bias)
        self.out_proj = nn.Linear(self.dim_feedforward, self.d_model, bias=self.use_transformer_bias)

        # initializing
        mean = 0
        std = (2 / (self.dim_feedforward + self.d_model)) ** 0.5
        nn.init.normal_(self.in_proj.weight, mean=mean, std=std)
        nn.init.normal_(self.out_proj.weight, mean=mean, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.in_proj.bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)

    def forward(self, x):
        # my preliminary experiments show all RELU-variants
        # work the same and slower, RELU FTW!!!
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)

class ScaleNorm(nn.Module):
    """ScaleNorm"""
    def __init__(self, scale, eps=1e-5):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale))
        self.eps = eps

    def forward(self, x):
        norm = self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x * norm

#-------------------------Classes for Peptides-------------------------
class FloatEncoder(torch.nn.Module):
    def __init__(
            self,
            d_model: int,
            min_wavelength: float = 0.001,
            max_wavelength: float = 10000,
            learnable_wavelengths: bool = False,
    ) -> None:
        """Initialize the MassEncoder."""
        super().__init__()

        # Error checking:
        if min_wavelength <= 0:
            raise ValueError("'min_wavelength' must be greater than 0.")

        if max_wavelength <= 0:
            raise ValueError("'max_wavelength' must be greater than 0.")

        self.learnable_wavelengths = learnable_wavelengths

        # Get dimensions for equations:
        d_sin = math.ceil(d_model / 2)
        d_cos = d_model - d_sin

        base = min_wavelength / (2 * np.pi)
        scale = max_wavelength / min_wavelength
        sin_exp = torch.arange(0, d_sin).float() / (d_sin - 1)
        cos_exp = (torch.arange(d_sin, d_model).float() - d_sin) / (d_cos - 1)
        sin_term = base * (scale ** sin_exp)
        cos_term = base * (scale ** cos_exp)

        if not self.learnable_wavelengths:
            self.register_buffer("sin_term", sin_term)
            self.register_buffer("cos_term", cos_term)
        else:
            self.sin_term = torch.nn.Parameter(sin_term)
            self.cos_term = torch.nn.Parameter(cos_term)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        sin_mz = torch.sin(X[:, :, None] / self.sin_term)
        cos_mz = torch.cos(X[:, :, None] / self.cos_term)
        return torch.cat([sin_mz, cos_mz], axis=-1)

class PositionalEncoder(FloatEncoder):
    def __init__(
            self,
            d_model: int,
            min_wavelength: float = 1.0,
            max_wavelength: float = 1e5,
    ) -> None:
        """Initialize the MzEncoder."""
        super().__init__(
            d_model=d_model,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(X.shape[1]).type_as(self.sin_term)
        pos = einops.repeat(pos, "n -> b n", b=X.shape[0])
        sin_in = einops.repeat(pos, "b n -> b n f", f=len(self.sin_term))
        cos_in = einops.repeat(pos, "b n -> b n f", f=len(self.cos_term))

        sin_pos = torch.sin(sin_in / self.sin_term)
        cos_pos = torch.cos(cos_in / self.cos_term)
        encoded = torch.cat([sin_pos, cos_pos], axis=2)
        return encoded + X

class PeptideDecoder(ModelMixin):
    def __init__(
            self,
            configs=None,
            n_tokens: int = None,
            padding_int: int  = None,
            positional_encoder: PositionalEncoder | bool = True
    ) -> None:
        """Initialize a PeptideDecoder."""
        super().__init__()
        self._utils = UTILS()
        self._configs = configs
        self.d_model = self._configs.Model.Architecture.get('d_model')
        self.n_heads = self._configs.Model.Architecture.get('n_heads')
        self.dim_feedforward = self._configs.Model.Architecture.get('dim_feedforward')
        self.n_layers = self._configs.Model.Architecture.get('n_layers')
        self.dropout = self._configs.Model.Architecture.get('dropout')

        if (isinstance(n_tokens, int) and isinstance(padding_int, int)):
            self.n_tokens = n_tokens
            self.padding_int = padding_int
        else:
            raise ValueError("n_tokens and padding_int must be specified as an int")

        if callable(positional_encoder):
            self.positional_encoder = positional_encoder
        elif positional_encoder:
            self.positional_encoder = PositionalEncoder(self.d_model)
        else:
            self.positional_encoder = torch.nn.Identity()

        self.token_encoder = torch.nn.Embedding(
            self.n_tokens + 1,
            self.d_model,
            padding_idx=self.padding_int,
        )

        # Additional model components
        layer = torch.nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.dim_feedforward,
            batch_first=True,
            dropout=self.dropout,
        )

        self.transformer_decoder = torch.nn.TransformerDecoder(
            layer,
            num_layers=self.n_layers,
        )

        self.final = torch.nn.Linear(
            self.d_model, self.token_encoder.num_embeddings
        )

    def embed(
            self,
            tokens: torch.Tensor | None = None,
            memory: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None,
            memory_mask: torch.Tensor | None = None,
            tgt_mask: torch.Tensor | None = None,
            global_token: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed a collection of sequences.

        Parameters
        ----------
        tokens : list of str, torch.Tensor, or None
            The partial molecular sequences for which to predict the next
            token. Optionally, these may be the token indices instead
            of a string.
        *args : torch.Tensor, optional
            Additional data. These may be used by overwriting the
            `global_token_hook()` method in a subclass.
        memory : torch.Tensor of shape (batch_size, len_seq, d_model)
            The representations from a ``TransformerEncoder``, such as a
            ``SpectrumTransformerEncoder``.
        memory_key_padding_mask : torch.Tensor of shape (batch_size, len_seq)
            Passed to `torch.nn.TransformerEncoder.forward()`. The mask that
            indicates which elements of ``memory`` are padding.
        memory_mask : torch.Tensor
            Passed to `torch.nn.TransformerEncoder.forward()`. The mask
            for the memory sequence.
        tgt_mask : torch.Tensor or None
            Passed to `torch.nn.TransformerEncoder.forward()`. The default
            is a mask that is suitable for predicting the next element in
            the sequence.
        **kwargs : dict
            Additional data fields. These may be used by overwriting
            the `global_token_hook()` method in a subclass.

        Returns
        -------
        embeddings : torch.Tensor of size (batch_size, len_sequence, d_model)
            The output of the Transformer layer containing the embeddings
            of the tokens in the sequence. These may be tranformed to yield
            scores for token predictions using the `.score_embeddings()`
            method.

        """

        # Prepare sequences
        if tokens is None:
            tokens = torch.tensor([[]]).to(self.device)

        #self._utils.parse_var(tokens)

        # Encode everything:
        encoded = self.token_encoder(tokens)

        #self._utils.parse_var(encoded)
        #self._utils.parse_var(global_token)
        encoded = torch.cat([global_token, encoded], dim=1)
        #self._utils.parse_var(encoded)
        #sys.exit()

        # Create the padding mask:
        tgt_key_padding_mask = encoded.sum(axis=2) == 0
        tgt_key_padding_mask[:, 0] = False

        # Feed through model:
        encoded = self.positional_encoder(encoded)

        if tgt_mask is None:
            sz = encoded.shape[1]
            tgt_mask = torch.triu(torch.ones(sz, sz, dtype=torch.bool), diagonal=1)
            tgt_mask = tgt_mask.to(self.device)

        return self.transformer_decoder(
            tgt=encoded,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            memory_mask=memory_mask,
        )

    def forward(
            self,
            tokens: torch.Tensor | None = None,
            memory: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None,
            memory_mask: torch.Tensor | None = None,
            tgt_mask: torch.Tensor | None = None,
            global_token: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode a collection of sequences.

        Parameters
        ----------
        tokens : list of str, torch.Tensor, or None
            The partial molecular sequences for which to predict the next
            token. Optionally, these may be the token indices instead
            of a string.
        *args : torch.Tensor, optional
            Additional data. These may be used by overwriting the
            `global_token_hook()` method in a subclass.
        memory : torch.Tensor of shape (batch_size, len_seq, d_model)
            The representations from a ``TransformerEncoder``, such as a
            ``SpectrumTransformerEncoder``.
        memory_key_padding_mask : torch.Tensor of shape (batch_size, len_seq)
            Passed to `torch.nn.TransformerEncoder.forward()`. The mask that
            indicates which elements of ``memory`` are padding.
        memory_mask : torch.Tensor
            Passed to `torch.nn.TransformerEncoder.forward()`. The mask
            for the memory sequence.
        tgt_mask : torch.Tensor or None
            Passed to `torch.nn.TransformerEncoder.forward()`. The default
            is a mask that is suitable for predicting the next element in
            the sequence.
        **kwargs : dict
            Additional data fields. These may be used by overwriting
            the `global_token_hook()` method in a subclass.

        Returns
        -------
        scores : torch.Tensor of size (batch_size, len_sequence, n_tokens)
            The raw output for the final linear layer. These can be Softmax
            transformed to yield the probability of each token for the
            prediction.

        """

        emb = self.embed(
            tokens=tokens,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
            memory_mask=memory_mask,
            tgt_mask=tgt_mask,
            global_token=global_token,
        )
        return self.final(emb)

class PeptideTokenizer():
    def __init__(self, residues=None, replace_isoleucine_and_leucine_with_X=False, start_token=None, stop_token="$"):
        self.residues = residues.copy()
        self.start_token = start_token
        self.stop_token = stop_token
        self.replace_isoleucine_and_leucine_with_X = replace_isoleucine_and_leucine_with_X
        self._utils = UTILS()

        if self.replace_isoleucine_and_leucine_with_X:
            self.residues["X"] = self.residues["I"] if ("I" in self.residues) else self.residues["L"]
            if "I" in self.residues:
                del self.residues["I"]
            if "L" in self.residues:
                del self.residues["L"]

        tokens = SortedSet(self.residues)
        if self.stop_token in tokens:
            raise ValueError(
                f"Stop token {stop_token} already exists in tokens.",
            )

        if start_token is not None:
            tokens.add(self.start_token)
        if stop_token is not None:
            tokens.add(self.stop_token)

        self.index = SortedDict({k: i + 1 for i, k in enumerate(tokens)})
        self.reverse_index = [None] + list(tokens)  # 0 is padding.
        self.start_int = self.index.get(self.start_token, None)
        self.stop_int = self.index.get(self.stop_token, None)
        self.padding_int = 0

        self.extended_index = self.index.copy()
        self.extended_index[''] = 0

    def __len__(self) -> int:
        """The number of tokens."""
        return len(self.index)

    def split(self, sequence: str) -> list[str]:
        return (sequence.split(','))

    def tokenize(
            self,
            sequences: list,
            add_start: bool = False,
            add_stop: bool = False,
            to_strings: bool = False,
    ) -> torch.Tensor | list[list[str]]:

        add_start = add_start and self.start_token is not None
        add_stop = add_stop and self.stop_token is not None
        try:
            out = []
            for seq in sequences:
                tokens = list(seq)

                if add_start and tokens[0] != self.start_token:
                    tokens.insert(0, self.start_token)

                if add_stop and tokens[-1] != self.stop_token:
                    tokens.append(self.stop_token)

                if to_strings:
                    out.append(tokens)
                    continue

                out.append(torch.tensor([self.extended_index[t] for t in tokens]))

            if to_strings:
                return out

            return nn.utils.rnn.pad_sequence(out, batch_first=True)
        except KeyError as err:
            raise ValueError("Unrecognized token") from err

    def detokenize(
            self,
            tokens: torch.Tensor,
            join: bool = True,
            trim_start_token: bool = True,
            trim_stop_token: bool = True,
    ) -> list[str] | list[list[str]]:
        decoded = []
        for row in tokens:
            seq = []
            for idx in row:
                if self.reverse_index[idx] is None:
                    continue

                if trim_stop_token and idx == self.stop_int:
                    break

                seq.append(self.reverse_index[idx])

            if trim_start_token and seq[0] == self.start_token:
                seq.pop(0)

            if join:
                seq = ",".join(seq)

            decoded.append(seq)

        return decoded

    def detokenize_residue(self, idx):
        residue = self.reverse_index[idx]
        return (residue)