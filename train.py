"""
Main Training Script
主训练脚本：整合所有模块，实现完整的跨域主动药物反应预测流程
"""

import os
import torch
import argparse
import distutils
import numpy as np
from datetime import datetime
from omegaconf import OmegaConf

from models.models import DR_crossatt_model
from models.simple_mlp import SimpleMLP
from utils import (
    get_logger, test, fit_youden_threshold, show_time, seed_torch,
    get_shared_base_ckpt_path, get_shared_al_source_ckpt_path, get_al_ckpt_dir,
)
from base_learner import BaselearnerTrainer
from domain_adaptation import DATrainer, MMETrainer, adapt_bn
from AL import ALTrainer
from data_loader import DataManager
from suad_nr import NRLoss, ScaleAdapter, DOMAIN_CONFIDENCE_PRIOR
import time
from typing import Optional

# CLI --method 名 -> AL_START（methods/*.yml 缺失时的回退）
METHOD_AL_START = {
    'random': 'uniform',
    'margin': 'margin',
    'kmeans': 'KMeans',
    'badge': 'BADGE',
    'coreset': 'Coreset',
    'alpha_mix': 'alpha_mix',
    'entropy': 'entropy',
    'typiclust': 'Typiclust',
    'ascent_hybrid': 'cluster_Knn_Margin',
    # suad_v1 / suad_nr* 均走 SUAD_1；NR/DA 差异由 methods/*.yml 控制
    'suad_v1': 'SUAD_1',
    'suad_nr': 'SUAD_1',
    'suad_nr_mmd': 'SUAD_1',
    'suad_nr_adabn': 'SUAD_1',
    'suad_nr_no_nrloss': 'SUAD_1',
    'suad_nr_no_scale': 'SUAD_1',
}


def _resolve_method_config_path(cfg_file: str, method: str) -> Optional[str]:
    """Locate config/methods/{method}.yml relative to cfg_file or project cwd."""
    candidates = [
        os.path.join(os.path.dirname(cfg_file), 'methods', f'{method}.yml'),
        os.path.join('config', 'methods', f'{method}.yml'),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def load_hierarchical_config(cfg_file: str, domain_pair: str = None,
                             method: str = None, base_learner_cfg: str = None):
    """Multi-file OmegaConf merge: base.yml <- domain_pairs/*.yml <- methods/*.yml <- base_learners/*.yml."""
    cfg_dir = os.path.dirname(os.path.abspath(cfg_file))
    base_path = os.path.join(cfg_dir, 'base.yml')
    cfgs = []
    if os.path.isfile(base_path):
        cfgs.append(OmegaConf.load(base_path))
    if os.path.isfile(cfg_file):
        cfgs.append(OmegaConf.load(cfg_file))
    if domain_pair:
        dp_path = os.path.join(cfg_dir, 'domain_pairs', f'{domain_pair}.yml')
        if os.path.isfile(dp_path):
            cfgs.append(OmegaConf.load(dp_path))
    if method:
        m_path = _resolve_method_config_path(cfg_file, method)
        if m_path:
            cfgs.append(OmegaConf.load(m_path))
        elif method in METHOD_AL_START:
            cfgs.append(OmegaConf.create({'AL_START': METHOD_AL_START[method]}))
        else:
            raise FileNotFoundError(
                f"未找到方法配置: config/methods/{method}.yml "
                f"(cfg_file={cfg_file})，且不在内置 METHOD_AL_START 映射中。"
            )
    if base_learner_cfg:
        bl_path = os.path.join(cfg_dir, 'base_learners', f'{base_learner_cfg}.yml')
        if os.path.isfile(bl_path):
            cfgs.append(OmegaConf.load(bl_path))
    return OmegaConf.merge(*cfgs) if cfgs else OmegaConf.create({})


def create_model(args, device):
    """创建模型 — 支持CrossATT和SimpleMLP"""
    drug_embed_sizes = {
        'MACCS': 167,
        'ECFP4': 2048,
        'unimol': 512,
        'KPGT': 2304,
        'Molformer': 768,
        'GCN': 290
    }
    
    drug_embed_size = drug_embed_sizes.get(args.DATA.drug_feature_method, 512)
    
    learner_type = getattr(args, 'base_learner', 'CrossATT')
    if learner_type == 'SimpleMLP':
        model = SimpleMLP(
            args,
            gene_embed_size=args.DATA.variances_dim,
            drug_embed_size=drug_embed_size,
            attention_dim_size=args.MODEL.attention_dim_size
        ).to(device)
    else:
        model = DR_crossatt_model(
            args,
            gene_embed_size=args.DATA.variances_dim,
            drug_embed_size=drug_embed_size,
            attention_dim_size=args.MODEL.attention_dim_size
        ).to(device)
    
    return model


def main():
    torch.cuda.empty_cache()
    
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_from_cfg', type=lambda x: bool(distutils.util.strtobool(x)), 
                       default=True, help="Load from config?")
    parser.add_argument('--cfg_file', type=str, help="Experiment configuration file",
                       default="config/config_PRISMcrossdomain.yml")
    parser.add_argument('--domain_pair', type=str, default=None,
                       help="Domain pair config name (without .yml)")
    parser.add_argument('--method', type=str, default=None,
                       help="Method config name (without .yml)")
    parser.add_argument('--base_learner_cfg', type=str, default=None,
                       help="Base learner config name (without .yml)")
    parser.add_argument('--al_runs', type=str, default="")
    parser.add_argument('--AL_START', type=str, default=None,
                       help="覆盖主动学习策略；未指定时使用 methods/*.yml 中的 AL_START")
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--run_times', type=str, default="0")
    
    args_cmd = parser.parse_args()
    
    # 加载配置 — 支持多层OmegaConf合并
    if args_cmd.load_from_cfg:
        args = load_hierarchical_config(
            args_cmd.cfg_file,
            domain_pair=args_cmd.domain_pair,
            method=args_cmd.method,
            base_learner_cfg=args_cmd.base_learner_cfg
        )
        cmd_overrides = {k: v for k, v in vars(args_cmd).items()
                        if v is not None and k not in ('load_from_cfg', 'cfg_file',
                                                        'domain_pair', 'method',
                                                        'base_learner_cfg')}
        args = OmegaConf.merge(args, OmegaConf.create(cmd_overrides))
        if args_cmd.method:
            args = OmegaConf.merge(args, OmegaConf.create({'_run_method': args_cmd.method}))
    else:
        args = OmegaConf.create(vars(args_cmd))
        if args_cmd.method:
            args._run_method = args_cmd.method

    # 确保 AL_START 存在（methods/*.yml 或内置映射）
    if args_cmd.AL_START:
        args.AL_START = args_cmd.AL_START
    elif 'AL_START' not in args or args.AL_START is None:
        run_method = getattr(args, '_run_method', None)
        if run_method and run_method in METHOD_AL_START:
            args.AL_START = METHOD_AL_START[run_method]
        else:
            raise ValueError(
                f"配置缺少 AL_START。请添加 config/methods/{run_method}.yml "
                f"或通过 --AL_START 指定策略名。"
            )
    
    # 设置日志
    model_task = '_regression' if args.predict_task == 'regression' else ''
    run_tag = getattr(args, '_run_method', None) or args.AL_START
    logger = get_logger(f'logs/{run_tag}_{args.AL_START}{args.al_runs}{model_task}.log')
    logger.info(f'配置: {args}')
    
    device = args.device
    
    # 创建模型
    model = create_model(args, device)
    logger.info(f'模型创建完成')
    
    # 初始化数据管理器
    data_manager = DataManager(args, logger)
    
    # 基学习器：同数据域+seed 下所有 AL 方法共用（与 uniform/SUAD_1 等无关）
    if args.AL.AL_TASK:
        model_save_path = get_shared_base_ckpt_path(args, model_task)
    else:
        model_save_path = os.path.join(
            'checkpoints', 'source',
            f'{args.DATA.source_data_name}_source{args.al_runs}{model_task}.pth'
        )
    
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # ==================== 基学习器训练 ====================
    if not os.path.exists(model_save_path):
        logger.info('='*80)
        logger.info('开始基学习器训练')
        logger.info('='*80)
        
        print(f"开始时间: {datetime.now()}")
        start_time = time.time()
        
        # 加载数据
        if args.s1s2t1_crossdomain:
            # 跨域：基学习器仅在源域 s1 上训练；AL 在目标域 t1（见下方主动学习阶段）
            s_train_idx, t_train_idx, T_train_loader, T_val_loader, T_test_loader, \
            S_train_loader, S_val_loader, S_test_loader, AL_dataset = \
                data_manager.load_cross_domain_data()
            train_loader, val_loader = S_train_loader, S_val_loader
            s1_train_n = len(S_train_loader.dataset)
            s1_val_n = len(S_val_loader.dataset)
            s1_test_n = len(S_test_loader.dataset)
            t1_pool_n = len(AL_dataset)
            t1_val_n = len(T_val_loader.dataset)
            t1_test_n = len(T_test_loader.dataset)
            logger.info(
                f'[数据划分] 数据集={args.DATA.source_data_name} | '
                f'源域 {args.DA.Source_domain_s1} 基学习器 train/val/test={s1_train_n}/{s1_val_n}/{s1_test_n} | '
                f'目标域 {args.DA.Target_doamin_t1} AL池(train)/val/test={t1_pool_n}/{t1_val_n}/{t1_test_n}'
            )
        else:
            # 单域场景
            if args.DATA.split_task == 'AL_cold_split_20_20_START':
                train_loader, val_loader, test_loader, train_idx, AL_dataset, \
                AL_start_loader, AL_start_dataset = data_manager.load_source_data(al_start_part=True)
            else:
                train_loader, val_loader, test_loader, train_idx, AL_dataset, _, _ = \
                    data_manager.load_source_data(al_start_part=False)
        
        end_time = time.time()
        show_time(start_time, end_time, task='加载数据')
        
        # 训练基学习器
        base_trainer = BaselearnerTrainer(args, model, device, logger)
        best_model, best_metric = base_trainer.train_source_model(
            train_loader, val_loader, model_save_path
        )
        
        logger.info(f'基学习器训练完成，最佳指标: {best_metric:.5f}')
    else:
        logger.info(f'加载已存在的模型: {model_save_path}')
        model.load_state_dict(torch.load(model_save_path, map_location=device), strict=True)

    # AL.retrain=True 时每轮从此 checkpoint 重置（与 AL 方法无关，与 base 同目录）
    if args.AL.AL_TASK:
        source_al_path = get_shared_al_source_ckpt_path(args, model_task)
        os.makedirs(os.path.dirname(source_al_path), exist_ok=True)
        if os.path.exists(model_save_path):
            torch.save(torch.load(model_save_path, map_location='cpu'), source_al_path)
            logger.info(f'已同步 AL 重训起点: {source_al_path} <- {model_save_path}')
    
    # ==================== 主动学习 ====================
    if args.AL.AL_TASK:
        logger.info('='*80)
        logger.info('开始主动学习')
        logger.info('='*80)
        
        print(f"开始时间: {datetime.now()}")
        start_time = time.time()
        
        # 加载目标域数据（AL 池 = t1 train；曲线评估用 t1 test）
        if args.s1s2t1_crossdomain:
            train_idx, train_loader, val_loader, test_loader, AL_dataset = \
                data_manager.load_target_domain_data()
            logger.info(
                f'[数据划分] 主动学习 目标域 {args.DA.Target_doamin_t1} | '
                f'候选池={len(AL_dataset)} (train.csv) | val={len(val_loader.dataset)} | '
                f'test={len(test_loader.dataset)} (AL_results.csv 用 test) | '
                f'冷启动={args.AL.AL_START_DATA} | 总预算={args.AL.total_budget}'
            )
        else:
            if args.DATA.split_task == 'AL_cold_split_20_20_START':
                train_loader, val_loader, test_loader, train_idx, AL_dataset, \
                AL_start_loader, AL_start_dataset = data_manager.load_source_data(al_start_part=True)
            else:
                train_loader, val_loader, test_loader, train_idx, AL_dataset, _, _ = \
                    data_manager.load_source_data(al_start_part=False)
        
        end_time = time.time()
        show_time(start_time, end_time, task='加载数据')
        
        # --- SUAD-NR assembly ---
        scale_adapter = None
        nr_loss = None
        suad_nr_cfg = getattr(args, 'SUAD_NR', None)
        if suad_nr_cfg and getattr(suad_nr_cfg, 'enabled', False):
            if getattr(suad_nr_cfg.get('scale_adapter', {}), 'enabled', False):
                n_target = len(train_idx)
                thresholds = OmegaConf.to_container(
                    suad_nr_cfg.scale_adapter.thresholds, resolve=True
                ) if 'thresholds' in suad_nr_cfg.scale_adapter else None
                scale_adapter = ScaleAdapter(
                    n_target=n_target,
                    total_cycles=args.AL.num_rounds,
                    thresholds=thresholds
                )
                logger.info(f'ScaleAdapter 启用: regime={scale_adapter.regime}, N_t={n_target}')

            if getattr(suad_nr_cfg.get('nr_loss', {}), 'enabled', False):
                nr_loss = NRLoss(
                    alpha=suad_nr_cfg.nr_loss.get('alpha', 0.1),
                    beta=suad_nr_cfg.nr_loss.get('beta', 1.0),
                )
                logger.info(f'NR-Loss 启用: alpha={nr_loss.alpha}, beta={nr_loss.beta}')
        
        # 执行主动学习
        al_save_dir = get_al_ckpt_dir(args, model_task)
        
        al_trainer = ALTrainer(args, model, device, logger,
                               scale_adapter=scale_adapter, nr_loss=nr_loss)
        idxs_lb, certainty_set = al_trainer.train_al(
            train_idx, AL_dataset, val_loader, test_loader, al_save_dir
        )
        
        logger.info('主动学习完成')
    
    # ==================== 域适应 (4选1: MMD / AdaBN / MME / MMD+AdaBN) ====================
    if args.DA.DA_TASK and not args.AL.AL_TASK:
        logger.info('='*80)
        logger.info(f'开始域适应 — DA_method={args.DA.DA_method}')
        logger.info('='*80)
        
        print(f"开始时间: {datetime.now()}")
        start_time = time.time()
        
        # 加载跨域数据
        s_train_idx, t_train_idx, T_train_loader, T_val_loader, T_test_loader, \
        S_train_loader, S_val_loader, S_test_loader, AL_dataset = \
            data_manager.load_cross_domain_data()
        
        end_time = time.time()
        show_time(start_time, end_time, task='加载数据')
        
        # 执行域适应
        da_save_path = os.path.join(
            'checkpoints', 'DA',
            f'DA_{args.DA.DA_method}_{args.al_runs}{model_task}.pth'
        )
        
        da_method = args.DA.DA_method
        if da_method in ('MMD', 'MMD+AdaBN'):
            da_trainer = DATrainer(args, model, device, logger)
            model = da_trainer.train_mmd(
                S_train_loader, T_train_loader, T_val_loader, T_test_loader, da_save_path
            )
        
        if da_method in ('AdaBN', 'MMD+AdaBN'):
            logger.info('执行AdaBN适配')
            model = adapt_bn(args, model, T_train_loader, device)
        
        if da_method == 'MME':
            mme_trainer = MMETrainer(
                args, model, device, logger,
                lambda_ent=getattr(args.DA, 'lambda_ent', 0.1)
            )
            model = mme_trainer.adapt(
                S_train_loader, T_train_loader, T_val_loader, T_test_loader, da_save_path
            )
        
        # 最终测试
        logger.info('='*80)
        logger.info('最终测试结果')
        logger.info('='*80)
        
        model.eval()
        if args.predict_task == 'Classification':
            val_threshold = fit_youden_threshold(args, model, device, T_val_loader)
            logger.info(f'验证集 Youden 阈值={val_threshold:.5f}，用于最终测试集阈值相关指标')
            _, _, _, test_Accuracy, test_Precision, test_Recall, test_AUC, test_PRC, \
            test_Sensitivity, test_Specificity, test_F1 = \
                test(
                    args, model, device, T_test_loader, split="test",
                    decision_threshold=val_threshold,
                )
            logger.info(f'Test AUC: {test_AUC:.5f}, Accuracy: {test_Accuracy:.5f}, F1: {test_F1:.5f}')
        else:
            _, _, _, test_mse, test_rmse, test_mae, test_r2, test_pearsonr_rho, \
            test_pearsonr_pval, test_spearmanr_rho, test_spearmanr_pval = \
                test(args, model, device, T_test_loader, split="test")
            logger.info(f'Test MSE: {test_mse:.5f}, RMSE: {test_rmse:.5f}, MAE: {test_mae:.5f}')
    
    logger.info('='*80)
    logger.info('训练完成')
    logger.info('='*80)


if __name__ == '__main__':
    main()
