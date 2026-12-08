#The development began around 2019-02-21
import os
import sys
import glob
import warnings

import time
from datetime import datetime

import numpy as np
from ase.io.espresso_namelist import keys

np.set_printoptions(suppress=True)

from typing import Union
import torch
import torch.multiprocessing as mp

import lightning
import lightning.pytorch as pl
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

from .Transformer import Transformer
from .MCTTS import Monte_Carlo_Double_Root_Tree
from .utils import UTILS
from .HDF import HDF
from pprint import pprint

from pathlib import Path
import logging
logger = logging.getLogger("PepGo")

import warnings
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy

torch.multiprocessing.set_sharing_strategy('file_system')

from .utils import UTILS

class GPUWorker:
    def __init__(self, meta, configs, gpu_idx, model_N, model_C, inner_max_workers=None, mode=0, delta=-1, monitor=None):
        #self.monte = monte
        self.gpu_idx = gpu_idx
        self.device = torch.device(f'cuda:{gpu_idx}')
        self.mode = mode
        self.delta = delta
        self._utils = UTILS()
        self.monitor = monitor

        # 初始化统计信息
        self.stats = {
            'total_batches': 0,
            'total_samples': 0,
            'failed_samples': 0,
            'start_time': time.time(),
            'batch_times': [],
            'processing_times': []
        }
        print(f'初始化设备: {self.device}')

        # 模型副本
        with torch.cuda.device(self.device):
            self.model_N = copy.deepcopy(model_N).to(self.device)
            self.model_C = copy.deepcopy(model_C).to(self.device)
            self.model_N.eval()
            self.model_C.eval()

        self.monte = Monte_Carlo_Double_Root_Tree(meta=meta, configs=configs)

    def inference(self, batch_data):
        """
        推理函数 - 正确处理并行
        """
        if self.monitor:
            self.monitor.track_gpu_activity(self.gpu_idx, True)

        batch_start = time.time()
        try:
            # 1. 批量推理
            with torch.no_grad(), torch.cuda.device(self.device):
                N_memories, N_mem_masks, precursors, peptides = self.model_N(batch_data)
                C_memories, C_mem_masks, _, _ = self.model_C(batch_data)

            batch_size = N_memories.shape[0]
            self.stats['total_batches'] += 1
            self.stats['total_samples'] += batch_size

            samples = [
                N_memories.detach(),
                N_mem_masks.detach(),
                C_memories.detach(),
                C_mem_masks.detach(),
                precursors.detach(),
                peptides,
                self.mode,
                self.delta
            ]
            results = self.monte.UCTSEARCH_final(samples, self.model_N, self.model_C)

            # 记录处理时间
            batch_time = time.time() - batch_start
            self.stats['batch_times'].append(batch_time)
            return results

        except Exception as e:
            print(f"GPU{self.gpu_idx} 推理错误: {e}")
            raise

        finally:
            # 通知监控器结束
            if self.monitor:
                self.monitor.track_gpu_activity(self.gpu_idx, False)

    def get_stats(self):
        """
        获取统计信息
        """
        total_samples = self.stats['total_samples']
        failed_samples = self.stats['failed_samples']

        # 计算成功率
        if total_samples > 0:
            success_rate = (total_samples - failed_samples) / total_samples * 100
        else:
            success_rate = 0

        # 计算平均时间
        if len(self.stats['batch_times']) > 0:
            avg_batch_time = sum(self.stats['batch_times']) / len(self.stats['batch_times'])
        else:
            avg_batch_time = 0

        if total_samples > 0:
            avg_time_per_sample = sum(self.stats['processing_times']) / total_samples
        else:
            avg_time_per_sample = 0

        # 计算总运行时间
        total_runtime = time.time() - self.stats['start_time']

        return {
            'total_samples': total_samples,
            'failed_samples': failed_samples,
            'success_rate': success_rate,
            'avg_batch_time': avg_batch_time,
            'avg_time_per_sample': avg_time_per_sample,
            'total_batches': self.stats['total_batches'],
            'total_runtime': total_runtime,
            'samples_per_second': total_samples / max(0.001, total_runtime)
        }

    def print_detailed_stats(self):
        """打印详细统计信息"""
        stats = self.get_stats()

        print(f"\n{'=' * 60}")
        print(f"GPU{self.gpu_idx} 详细统计")
        print(f"{'=' * 60}")
        print(f"总批次处理: {stats['total_batches']}")
        print(f"总样本处理: {stats['total_samples']}")
        print(f"失败样本数: {stats['failed_samples']}")
        print(f"成功率: {stats['success_rate']:.2f}%")
        print(f"平均批次时间: {stats['avg_batch_time']:.3f}秒")
        print(f"平均样本时间: {stats['avg_time_per_sample']:.3f}秒")
        print(f"总运行时间: {stats['total_runtime']:.2f}秒")
        print(f"处理速度: {stats['samples_per_second']:.2f} 样本/秒")

        # 显示处理时间分布
        if self.stats['batch_times']:
            print(f"\n批次时间分布:")
            print(f"  最短: {min(self.stats['batch_times']):.3f}秒")
            print(f"  最长: {max(self.stats['batch_times']):.3f}秒")
            print(f"  中位数: {sorted(self.stats['batch_times'])[len(self.stats['batch_times']) // 2]:.3f}秒")

        if self.stats['processing_times']:
            print(f"\n样本处理时间分布:")
            print(f"  最短: {min(self.stats['processing_times']):.3f}秒")
            print(f"  最长: {max(self.stats['processing_times']):.3f}秒")

    def cleanup(self):
        # 清理GPU内存
        del self.model_N, self.model_C, self.monte
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

        # 打印最终统计
        self.print_detailed_stats()

        print(f"GPU{self.gpu_idx} 资源已清理")

class MODEL:
    def __init__(self, meta, configs):
        super().__init__()
        self._meta = meta
        self._proton = self._meta.proton
        self._configs = configs
        self._utils = UTILS()

        self.max_peaks = self._configs.Model.Peak.get('max_peak')
        self.num_workers = self._configs.Model.Basic.get('num_workers')
        self.predict_num_workers = self._configs.Model.Predict.get('num_workers')

        self.train_every_n_epochs = self._configs.Model.Train.get('every_n_epochs')
        self.pretrain_every_n_epochs = self._configs.Model.Pretrain.get('every_n_epochs')
        self.devices = self._configs.Model.Basic.get('devices')
        self.accelerator = self._configs.Model.Basic.get('accelerator')
        self.log_metrics = self._configs.Model.Basic.get('log_metrics')
        self.tb_summarywriter = self._configs.Model.Basic.get('tb_summarywriter')
        self.precision = self._configs.Model.Basic.get('precision')
        self.enable_progress_bar = self._configs.Model.Basic.get('enable_progress_bar')
        self.num_sanity_val_steps = self._configs.Model.Basic.get('num_sanity_val_steps')
        self.accumulate_grad_batches = self._configs.Model.Basic.get('accumulate_grad_batches')
        self.gradient_clip_val = self._configs.Model.Basic.get('gradient_clip_val')
        self.gradient_clip_algorithm = self._configs.Model.Basic.get('gradient_clip_algorithm')
        self.check_val_every_n_epoch = self._configs.Model.Basic.get('check_val_every_n_epoch')
        self.warmup_ratio = self._configs.Model.Basic.get('warmup_ratio')
        self.warmup_iters = self._configs.Model.Basic.get('warmup_iters')
        self.cosine_schedule_period_iters = self._configs.Model.Basic.get('cosine_schedule_period_iters')

        self.every_n_epochs = self._configs.Model.Basic.get('every_n_epochs')

        self.train_batch_size = self._configs.Model.Train.get('train_batch_size')
        self.valid_batch_size = self._configs.Model.Train.get('valid_batch_size')
        self.test_batch_size = self._configs.Model.Train.get('test_batch_size')
        self.train_max_epochs = self._configs.Model.Train.get('max_epochs')

        self.pretrain_batch_size = self._configs.Model.Pretrain.get('pretrain_batch_size')
        self.prevalid_batch_size = self._configs.Model.Pretrain.get('prevalid_batch_size')
        self.pretrain_max_epochs = self._configs.Model.Pretrain.get('max_epochs')

        # Initialized later:
        self.tmp_dir = None
        self.trainer_N = None
        self.trainer_C = None
        self.Transformer_N = None
        self.Transformer_C = None

        self.loaders = None
        self.writer = None

        self.current_datetime = datetime.now().strftime('%Y%m%d_%H%M%S')

        self.num_GPUs = torch.cuda.device_count()
        self.num_CPUs = os.cpu_count()

        self.isotope_error_range = tuple(self._configs.MCTTS.Tree.get('isotope_error_range', (0, 1)))

    def spec_collate(self, item):
        #print(self.__class__.__name__+ ' ' + sys._getframe().f_code.co_name + ' started '+ '+'*100)
        spectra = []
        peptides = []
        total_mass = []
        charges = []
        precursors = []
        precursors_mass = []
        precursors_charge = []
        precursors_mz = []

        for i in item:
            s=torch.tensor(i[0])
            if(self.max_peaks>0):
                # 按强度降序排序
                intensity = s[:, 1]
                sort_idx = torch.argsort(intensity, descending=True)
                s_sorted = s[sort_idx]
                # 截断
                s_truncated = s_sorted[:self.max_peaks]
                # 重新按 m/z 升序排序
                mz_order = torch.argsort(s_truncated[:, 0])
                s = s_truncated[mz_order]

            '''
            self.normalize_intensity=True
            if(self.normalize_intensity):
                intensity = s[:, 1]
                max_intensity = intensity.max()
                if max_intensity > 0:
                    s[:, 1] = intensity / max_intensity
                else:
                    raise ValueError('max_intensity must be >0')
            '''
            intensity = torch.sqrt(s[:,1])
            s[:,1] = intensity / torch.linalg.norm(intensity)

            prec_mass = i[2][0]
            prec_charge = i[3][0]
            prec_mz = (prec_mass / prec_charge) + self._proton

            spectra.append(s)
            peptides.append(i[1])
            total_mass.append(i[2])
            charges.append(i[3])

            precursors.append([prec_mass, prec_charge, prec_mz])

            precursors_mass.append([prec_mass])
            precursors_mz.append([prec_mz])
            precursors_charge.append([prec_charge])

        spectra = torch.nn.utils.rnn.pad_sequence(spectra, batch_first=True)
        precursors = torch.tensor(precursors)
        charges = torch.tensor(charges)
        precursors_mass = torch.tensor(precursors_mass)
        precursors_charge = torch.tensor(precursors_charge)
        precursors_mz = torch.tensor(precursors_mz)


        #batch = [spectra, precursors, peptides]
        batch = [spectra, precursors, peptides, charges, precursors_mass, precursors_charge, precursors_mz]

        #print(self.__class__.__name__+ ' ' + sys._getframe().f_code.co_name + ' ended '+ '+'*100)
        return(batch)

    def _create_best_symlink(self, trainer, link_name="best.ckpt"):
        """在 trainer 的 checkpoint 目录下创建指向 best 模型的符号链接。"""
        if not trainer.is_global_zero:
            return

        # 从当前 trainer 的回调中筛选出 best_cb（有 monitor 的那个）
        best_cb = next(
            (cb for cb in trainer.callbacks
             if isinstance(cb, ModelCheckpoint) and cb.monitor is not None),
            None,
        )
        if best_cb is None:
            print(f"[warn] 未找到 best ModelCheckpoint，跳过 {link_name} 创建")
            return

        best_src = best_cb.best_model_path
        if not best_src:
            print(f"[warn] best_model_path 为空（可能未触发保存），跳过 {link_name}")
            return

        best_link = os.path.join(os.path.dirname(best_src), link_name)
        if os.path.lexists(best_link):
            os.remove(best_link)
        os.symlink(os.path.basename(best_src), best_link)

    def pretrain(self, pretrain_spec=None, prevalid_spec=None, resume_from=None):
        #Training self.Transformer_N
        print('pretrain_spec',end=':')
        print(pretrain_spec)
        print('prevalid_spec',end=':')
        print(prevalid_spec)

        #resume_from = self.resolve_checkpoint_path(resume_from, name="resume_from", allow_none=True)

        if resume_from is None:
            print("Pretraining started from scratch.")
        else:
            print(f"Resuming pretraining from {resume_from}.")

        pretrain_spec_set = HDF(pretrain_spec)
        train_spec_set_loader = torch.utils.data.DataLoader(
            pretrain_spec_set,
            batch_size=self.pretrain_batch_size,
            num_workers=self.num_workers,
            collate_fn=self.spec_collate,
            shuffle=True,
        )

        valid_spec_set_loader = None
        if(prevalid_spec is not None):
            prevalid_spec_set = HDF(prevalid_spec)
            valid_spec_set_loader = torch.utils.data.DataLoader(
                prevalid_spec_set,
                batch_size=self.prevalid_batch_size,
                num_workers=self.num_workers,
                collate_fn=self.spec_collate
            )

        self.pretrainer.fit(
            self.Transformer_encoder,
            train_dataloaders=train_spec_set_loader,
            val_dataloaders=valid_spec_set_loader,
            ckpt_path=resume_from,
        )
        self._create_best_symlink(self.pretrainer)

    def train(self, train_spec=None, valid_spec=None, resume_from_N=None, resume_from_C=None):
        #resume_from_N = self.resolve_checkpoint_path(resume_from_N, name="resume_from_N", allow_none=True)
        #resume_from_C = self.resolve_checkpoint_path(resume_from_C, name="resume_from_C", allow_none=True)

        #Training self.Transformer_N
        if resume_from_N is None:
            print("Training N started from scratch.")
        else:
            print(f"Resuming training N from {resume_from_N}.")

        train_spec_set = HDF(train_spec)
        train_spec_set_loader = torch.utils.data.DataLoader(
            train_spec_set,
            batch_size=self.train_batch_size,
            num_workers=self.num_workers,
            collate_fn=self.spec_collate,
            shuffle=True,
        )
        valid_spec_set_loader = None
        if(valid_spec is not None):
            valid_spec_set = HDF(valid_spec)
            valid_spec_set_loader = torch.utils.data.DataLoader(
                valid_spec_set,
                batch_size=self.valid_batch_size,
                num_workers=self.num_workers,
                collate_fn=self.spec_collate
            )
        self.trainer_N.fit(
            self.Transformer_N,
            train_dataloaders=train_spec_set_loader,
            val_dataloaders=valid_spec_set_loader,
            ckpt_path=resume_from_N,
        )
        self._create_best_symlink(self.trainer_N)

        #Training self.Transformer_C
        if resume_from_C is None:
            print("Training C started from scratch.")
        else:
            print(f"Resuming training C from {resume_from_C}.")

        train_spec_set = HDF(train_spec, reverse = True)
        train_spec_set_loader = torch.utils.data.DataLoader(
            train_spec_set,
            batch_size=self.train_batch_size,
            num_workers=self.num_workers,
            collate_fn=self.spec_collate,
            shuffle=True,
        )
        valid_spec_set_loader = None
        if(valid_spec is not None):
            valid_spec_set = HDF(valid_spec, reverse=True)
            valid_spec_set_loader = torch.utils.data.DataLoader(
                valid_spec_set,
                batch_size=self.valid_batch_size,
                num_workers=self.num_workers,
                collate_fn=self.spec_collate
            )
        self.trainer_C.fit(
            self.Transformer_C,
            train_dataloaders=train_spec_set_loader,
            val_dataloaders=valid_spec_set_loader,
            ckpt_path=resume_from_C,
        )
        self._create_best_symlink(self.trainer_C)


    def predict(self, spec_file, output_spec_file=None):
        mp.set_start_method('fork', force=True)

        if(output_spec_file is None):
            output_spec_file = os.path.basename(spec_file)

        out_file = output_spec_file \
                +'.depth'+str(self._configs.MCTTS.Tree.get('depth')) \
                +'.probe_layers'+str(self._configs.MCTTS.Tree.get('probe_layers')) \
                +'.depth_Transformer'+str(self._configs.MCTTS.Tree.get('depth_Transformer')) \
                +'.depth_Transformer_beam'+str(self._configs.MCTTS.Tree.get('depth_Transformer_beam')) \
                +'.ceiling'+str(self._configs.MCTTS.Delta.get('ceiling')) \
                +'.budget'+str(self._configs.MCTTS.Tree.get('budget')) \
                +'.isotope_error_range'+'-'.join([str(i) for i in self.isotope_error_range]) \
                +'.T_beam_search'+str(int(self._configs.MCTTS.Delta.mode.get('transformer_beam_search'))) \
                +'.gap_mass.result.txt'
        f_out = open(out_file,'w')
        f_out.write('#true_peptide\tpred_peptide\tmatched\ttrue_mass\tpred_mass\tmass_error\n')
        #f_out.write('#true_peptide\tpred_peptide\tmatched\ttrue_mass\tpred_mass\tmass_error\t')
        #f_out.write('probe\tT_bisect\tT_beam\n')

        start_time = time.time()

        #num_workers = 4
        spec_set = HDF(spec_file)
        spec_set_loader = torch.utils.data.DataLoader(
            spec_set,
            batch_size=self.test_batch_size,
            num_workers=self.predict_num_workers,
            collate_fn=self.spec_collate,
            shuffle=False,
            persistent_workers=False
        )

        #print(f"CPU核心数: {os.cpu_count()}")
        #print(f"使用 {self.num_GPUs} 个GPU进行推理")
        print(f"DataLoader共有 {len(spec_set_loader)} 个批次")

        # 创建GPU workers
        worker = GPUWorker(self._meta, self._configs, 0, self.Transformer_N, self.Transformer_C, mode=0, delta=-2)
        for batch_idx, batch_data in enumerate(spec_set_loader):
            batch_results = worker.inference(batch_data)
            for result in batch_results:
                if (result is not None):
                    line = '\t'.join([str(i) for i in result])
                else:
                    line = str(result)
                f_out.write(line + '\n')
        f_out.close()

        try:
            worker.cleanup()
        except Exception as e:
            print(f"清理GPU{worker.gpu_idx}时出错: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("推理完成！")

    def configure_callbacks(self, mode:str =None, model_dir:str =None):
        checkpoints_dir = os.path.join(model_dir, 'checkpoints')
        best_cb = None
        last_cb = None

        if(mode=='pretrain'):
            # 回调1：专职保存“最佳”模型
            best_cb = ModelCheckpoint(
                dirpath=checkpoints_dir,
                filename=self.current_datetime + '-pretrained-encoder-best-{epoch:02d}-{pretrain_val_mz_loss:.4f}',  # 加 'best-' 前缀区分
                every_n_epochs=self.every_n_epochs,
                monitor="pretrain_val_mz_loss",
                mode="min",
                save_top_k=1,
                save_last=False,  # 最佳模型回调不管理 last.ckpt
                enable_version_counter=False,
            )
            # 回调2：专职保存“最新”状态 (last.ckpt)
            last_cb = ModelCheckpoint(
                dirpath=checkpoints_dir,
                filename=self.current_datetime + '-pretrained-encoder-last-{epoch:02d}-{pretrain_val_mz_loss:.4f}',  # 加 'last-' 前缀区分
                every_n_epochs=self.pretrain_every_n_epochs,
                save_top_k=1,  # 关键：设为1，保存每个epoch的最新状态
                monitor=None,  # monitor=None 时，save_top_k=1 的行为是保存最后一个epoch
                save_last='link',  # 创建 last.ckpt 符号链接指向刚刚保存的动态文件
                enable_version_counter=False,
            )
        elif(mode=='train' or mode=='finetune'):
            # 回调1：专职保存“最佳”模型（top-k）
            best_cb = ModelCheckpoint(
                dirpath=checkpoints_dir,
                filename=self.current_datetime + "-best-{epoch:02d}-{step}-{valid_CELoss:.4f}",  # 加 best- 前缀
                every_n_epochs=self.train_every_n_epochs,
                monitor="valid_CELoss",
                mode="min",
                save_top_k=1,
                save_last=False,  # 关键：不在此回调中管理 last
                enable_version_counter=False,
            )
            # 回调2：专职保存“最新”状态（last.ckpt）
            last_cb = ModelCheckpoint(
                dirpath=checkpoints_dir,
                filename=self.current_datetime + "-last-{epoch:02d}-{step}-{valid_CELoss:.4f}",  # 加 last- 前缀，与 best 区分
                save_top_k=1,  # 只保留最新的一个动态命名文件
                monitor=None,  # monitor=None 时，save_top_k=1 保存“最后一个 epoch”的状态
                save_last='link',  # 关键：创建 last.ckpt 符号链接指向该文件
                every_n_epochs=self.train_every_n_epochs,
                enable_version_counter=False,
            )
        elif (mode == 'predict'):
            pass
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        callbacks = [best_cb, last_cb]

        return(callbacks)

    def initialize_trainer(self, mode: str, model_dir: str):
        devices = self.devices

        # ===== 1. 先创建 loggers =====
        loggers = []

        if self.log_metrics:
            loggers.append(
                lightning.pytorch.loggers.CSVLogger(
                    save_dir=model_dir,
                    version=self.current_datetime,
                    name="csv_logs"
                )
            )

        if self.tb_summarywriter:
            loggers.append(
                lightning.pytorch.loggers.TensorBoardLogger(
                    save_dir=model_dir,
                    version=self.current_datetime,
                    name="tensorboard"
                )
            )

        # ===== 2. 创建 callbacks =====
        callbacks = self.configure_callbacks(mode=mode, model_dir=model_dir)

        # ===== 3. 如果有 logger，添加 LearningRateMonitor =====
        if len(loggers) > 0:
            callbacks.append(
                LearningRateMonitor(log_momentum=True, log_weight_decay=True)
            )

        # ===== 4. 基础配置 =====
        trainer_cfg = dict(
            accelerator=self.accelerator,
            devices=devices,
            enable_checkpointing=False,
            precision=self.precision,
            logger=False,  # 临时值，后面会被覆盖
            enable_progress_bar=self.enable_progress_bar,
        )
        additional_cfg = dict()

        # ===== 5. 模式特定配置 =====
        if mode == 'pretrain':
            additional_cfg = dict(
                max_epochs=self.pretrain_max_epochs,
                callbacks=callbacks,
                check_val_every_n_epoch=self.check_val_every_n_epoch,
                enable_checkpointing=True,
                strategy=self._get_strategy(),
                logger=loggers if loggers else False,
            )
        elif mode == 'finetune':
            additional_cfg = dict(
                max_epochs=self.train_max_epochs,
                num_sanity_val_steps=self.num_sanity_val_steps,
                accumulate_grad_batches=self.accumulate_grad_batches,
                gradient_clip_val=self.gradient_clip_val,
                gradient_clip_algorithm=self.gradient_clip_algorithm,
                callbacks=callbacks,
                check_val_every_n_epoch=self.check_val_every_n_epoch,
                enable_checkpointing=True,
                logger=loggers if loggers else False,  # 使用创建好的 loggers
                strategy=self._get_strategy(),
            )
        elif mode == 'train':
            additional_cfg = dict(
                max_epochs=self.train_max_epochs,
                num_sanity_val_steps=self.num_sanity_val_steps,
                accumulate_grad_batches=self.accumulate_grad_batches,
                gradient_clip_val=self.gradient_clip_val,
                gradient_clip_algorithm=self.gradient_clip_algorithm,
                callbacks=callbacks,
                check_val_every_n_epoch=self.check_val_every_n_epoch,
                enable_checkpointing=True,
                logger=loggers if loggers else False,  # 使用创建好的 loggers
                strategy=self._get_strategy(),
            )
        elif mode == 'predict':
            additional_cfg = dict(
                devices=devices,
                accelerator="auto",
                enable_progress_bar=self.enable_progress_bar,
                strategy="auto"
            )
        else:
            raise ValueError('The mode must be pretrain, finetune, train, or predict!')

        # ===== 6. 合并配置 =====
        trainer_cfg.update(additional_cfg)

        # ===== 7. 创建 trainer =====
        trainer = pl.Trainer(**trainer_cfg)
        return trainer

    def initialize_models(self, mode=None, models_dir=None, prescan_spec=None, pretrained_ckpt=None) -> None:

        def prescan(data_loader):
            if data_loader is None:
                logger.warning("data_loader is None, using default schedule values")
                return

            # 计算真实的总步数
            steps_per_epoch = len(data_loader)
            max_epochs = self.pretrain_max_epochs if(mode=='pretrain') else self.train_max_epochs
            total_steps = steps_per_epoch * max_epochs

            # 自动计算正确的参数
            correct_warmup_iters = int(total_steps * self.warmup_ratio)
            correct_cosine_period = total_steps

            if(self.warmup_iters is None):
                self._configs.Model.Basic.warmup_iters = correct_warmup_iters

            if(self.cosine_schedule_period_iters is None):
                self._configs.Model.Basic.cosine_schedule_period_iters = correct_cosine_period

        if(mode=='pretrain'):
            model_dir_encoder = os.path.join(models_dir, 'ckpt_pretrain')
            self._utils.make_dir(model_dir_encoder)
            self.pretrainer = self.initialize_trainer(mode=mode, model_dir=model_dir_encoder)
            self.Transformer_encoder = self.initialize_one_model(mode=mode, model_dir=model_dir_encoder)
            #self.train_batch_size, self.valid_batch_size, self.test_batch_size =self.Transformer_encoder.train_sizes
        elif(mode=='finetune'):
            model_dir_N = os.path.join(models_dir, 'ckpt_N')
            model_dir_C = os.path.join(models_dir, 'ckpt_C')
            self.trainer_N = self.initialize_trainer(mode=mode, model_dir=model_dir_N)
            self.trainer_C = self.initialize_trainer(mode=mode, model_dir=model_dir_C)

            self.Transformer_N = self.initialize_one_model(mode=mode, ckpt_path=pretrained_ckpt)
            self.Transformer_C = self.initialize_one_model(mode=mode, ckpt_path=pretrained_ckpt)

            #self.train_batch_size, self.valid_batch_size, self.test_batch_size = self.Transformer_N.train_sizes

        elif(mode=='train' or mode=='predict'):
            model_dir_N = os.path.join(models_dir, 'ckpt_N')
            model_dir_C = os.path.join(models_dir, 'ckpt_C')
            self._utils.make_dir(model_dir_N)
            self._utils.make_dir(model_dir_C)

            self.trainer_N = self.initialize_trainer(mode=mode, model_dir=model_dir_N)
            self.trainer_C = self.initialize_trainer(mode=mode, model_dir=model_dir_C)

            self.Transformer_N = self.initialize_one_model(mode=mode, model_dir=model_dir_N)
            self.Transformer_C = self.initialize_one_model(mode=mode, model_dir=model_dir_C)

            #self.train_batch_size, self.valid_batch_size, self.test_batch_size = self.Transformer_N.train_sizes
            #print(self.train_batch_size, self.valid_batch_size, self.test_batch_size)

        if prescan_spec is not None:
            prescan_batch_size=None
            prescan_num_workers=self.num_workers
            if mode=='pretrain':
                prescan_batch_size=self.pretrain_batch_size
            elif mode=='train' or mode=='finetune':
                prescan_batch_size=self.train_batch_size

            prescan_spec_set = HDF(prescan_spec)
            prescan_spec_set_loader = torch.utils.data.DataLoader(
                prescan_spec_set,
                batch_size=prescan_batch_size,
                num_workers=prescan_num_workers,
                collate_fn=self.spec_collate,
                shuffle=True,
            )

            prescan(prescan_spec_set_loader)
            del prescan_spec_set, prescan_spec_set_loader

    def _resolve_ckpt_path(self, mode, model_dir, ckpt_path, default_name):
        """显式 ckpt_path 优先，否则用 model_dir/checkpoints/{default_name}。"""
        if ckpt_path is None:
            if model_dir is None:
                raise ValueError(f"[{mode}] need ckpt_path or model_dir")
            ckpt_path = os.path.join(model_dir, 'checkpoints', default_name)

        ckpt_path = os.path.abspath(os.path.expanduser(str(ckpt_path)))
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"[{mode}] checkpoint not found: {ckpt_path}")
        print(f"[{mode}] loading checkpoint: {ckpt_path}")

        return ckpt_path

    def _load_ckpt(self, mode, ckpt_path):
        """读取 ckpt，做 configs 一致性 warn，返回 (ckpt_hparams, state_dict)。"""
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        ckpt_hparams = ckpt.get('hyper_parameters', {})
        state_dict = ckpt['state_dict']
        del ckpt

        ckpt_cfgs = ckpt_hparams.get('configs')
        if ckpt_cfgs is not None and ckpt_cfgs != self._configs:
            logger.warning(
                f"[{mode}] configs mismatch between checkpoint and current config; "
                f"rebuild with current configs, load weights from checkpoint."
            )
        return ckpt_hparams, state_dict

    def initialize_one_model(self, mode=None, model_dir=None, ckpt_path=None) -> None:
        hparams = dict(configs=self._configs, meta=self._meta)

        init_model = None
        if mode == 'pretrain':
            init_model = Transformer(mode=mode, **hparams)

        elif mode == 'train':
            init_model = Transformer(mode=mode, **hparams)

        elif mode == 'finetune':
            ckpt_path = self._resolve_ckpt_path(mode, model_dir, ckpt_path, 'last.ckpt')
            _, state_dict = self._load_ckpt(mode, ckpt_path)

            # 排除 pretrain 专用的 peak_decoder
            filtered = {
                k: v for k, v in state_dict.items()
                if not (k.startswith('peak_decoder.') or '.peak_decoder.' in k)
            }

            init_model = Transformer(
                mode=mode,
                configs=self._configs,
                meta=self._meta,
            )
            missing, unexpected = init_model.load_state_dict(filtered, strict=False)
            logger.info(
                f"[finetune] loaded {len(filtered)} tensors from {ckpt_path}; "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            )
            if unexpected:
                logger.warning(f"[finetune] unexpected: {unexpected[:5]}")
            encoder_missing = [
                k for k in missing
                if k.startswith(('spectrum_encoder.', 'precursor_encoder.'))
            ]
            if encoder_missing:
                logger.warning(f"[finetune] encoder keys missing: {encoder_missing[:5]}")

        elif mode == 'predict':
            ckpt_path = self._resolve_ckpt_path(mode, model_dir, ckpt_path, 'best.ckpt')
            ckpt_hparams, state_dict = self._load_ckpt(mode, ckpt_path)

            # predict 的 mode 由 ckpt 决定
            ckpt_mode = ckpt_hparams.get('mode', mode)

            init_model = Transformer(
                mode=ckpt_mode,
                configs=self._configs,
                meta=self._meta,
            )
            try:
                init_model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                raise RuntimeError(f"[predict] failed to load {ckpt_path}: {e}") from e

            logger.info(f"[predict] loaded checkpoint (ckpt_mode={ckpt_mode})")

        else:
            raise ValueError(f"The mode must be one of pretrain/train/finetune/predict, got {mode!r}")

        return init_model

    def _get_strategy(self) -> Union[str, DDPStrategy]:
        """Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can work
        for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
        due to Gloo.

        Returns
        -------
        Union[str, DDPStrategy]
            The strategy parameter for the Trainer.

        """
        if self.accelerator in ("cpu", "mps"):
            return "auto"
        elif self.devices == 1:
            return "auto"
        elif torch.cuda.device_count() > 1:
            return DDPStrategy(find_unused_parameters=False, static_graph=True)
        else:
            return "auto"
