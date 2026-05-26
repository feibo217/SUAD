"""
Utility functions for drug-cell line interaction prediction model.
"""

import csv
import os
import random
import logging
from typing import Tuple, List, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn import metrics
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from torch.utils.data.sampler import Sampler

from HSIC import HSIC_loss


def get_dataset_ckpt_root(args) -> str:
    """数据集级 checkpoint 根目录：checkpoints/{source_data_name}/"""
    return os.path.join('checkpoints', str(args.DATA.source_data_name))


def get_al_run_tag(args) -> str:
    """AL 结果目录名：优先用 CLI --method（如 suad_nr），避免 suad_v1/suad_nr 同为 SUAD_1 时互相覆盖。"""
    return str(getattr(args, '_run_method', None) or args.AL_START)


def get_al_ckpt_dir(args, model_task: str = '') -> str:
    """主动学习结果目录：checkpoints/{dataset}/AL/{run_tag}_{al_runs}_{run_times}/"""
    return os.path.join(
        get_dataset_ckpt_root(args), 'AL',
        f'{get_al_run_tag(args)}_{getattr(args, "al_runs", "")}_{args.run_times}{model_task}',
    )


def get_dataset_result_root(args) -> str:
    """数据集级实验结果根目录：result/{source_data_name}/"""
    return os.path.join('result', str(args.DATA.source_data_name))


def get_al_val_result_dir(args, model_task: str = '') -> str:
    """AL 每轮训练验证曲线：result/{dataset}/AL/{run_tag}_{al_runs}_{run_times}/"""
    return os.path.join(
        get_dataset_result_root(args), 'AL',
        f'{get_al_run_tag(args)}_{getattr(args, "al_runs", "")}_{args.run_times}{model_task}',
    )


def get_base_val_result_dir(args, model_task: str = '') -> str:
    """基学习器验证曲线（与 checkpoints/{dataset}/base/... 子目录对应）。"""
    rel = os.path.relpath(get_shared_base_ckpt_dir(args, model_task), get_dataset_ckpt_root(args))
    return os.path.join(get_dataset_result_root(args), rel)


def get_shared_base_ckpt_dir(args, model_task: str = '') -> str:
    """基学习器 checkpoint 目录（与 AL 方法无关，同数据域+seed 共用）。

    例: checkpoints/GDSC2_AUC_crossdomain/base/s1_to_t1_KPGT_Variance_CrossATT_CrossATT_42/
    """
    run_tag = f'{args.run_times}{getattr(args, "al_runs", "")}'
    if getattr(args, 's1s2t1_crossdomain', False):
        domain_tag = f'{args.DA.Source_domain_s1}_to_{args.DA.Target_doamin_t1}'
    else:
        domain_tag = str(args.DATA.split_task)
    method_tag = str(getattr(args, 'method', 'default')).replace('/', '_')
    learner_tag = str(getattr(args, 'base_learner', 'CrossATT'))
    return os.path.join(
        get_dataset_ckpt_root(args), 'base',
        f'{domain_tag}_{method_tag}_{learner_tag}_{run_tag}{model_task}',
    )


def get_shared_base_ckpt_path(args, model_task: str = '') -> str:
    """共享基学习器权重：checkpoints/base/.../base.pth"""
    return os.path.join(get_shared_base_ckpt_dir(args, model_task), 'base.pth')


def get_shared_al_source_ckpt_path(args, model_task: str = '') -> str:
    """AL.retrain 每轮重置用的起点（由共享 base 同步而来）。"""
    return os.path.join(get_shared_base_ckpt_dir(args, model_task), 'AL_source.pth')


def _compute_task_loss(args, predicted_interaction, label, device):
    """Compute task-specific loss (classification or regression)."""
    if args.predict_task == 'Classification':
        # Handle dimension and batch size edge cases
        if label.dim() == 0:
            label = label.unsqueeze(0)
        
        if len(label) == 1:
            criterion = nn.CrossEntropyLoss(reduction='sum')
        else:
            criterion = nn.CrossEntropyLoss()
        
        return criterion(predicted_interaction, label.to(device))
    else:
        # Regression loss computation
        predicted_values = predicted_interaction[:, 1].double()
        return nn.MSELoss()(predicted_values, label.to(device))


def _compute_pseudo_loss(teacher_logits, student_logits, lambda_pseudo):
    """Compute pseudo-labeling loss using KL divergence."""
    teacher_probs = F.softmax(teacher_logits, dim=1)
    student_probs = F.softmax(student_logits, dim=1)
    
    # Use more numerically stable computation
    pseudo_loss = -lambda_pseudo * torch.mean(
        torch.sum(teacher_probs * torch.log(student_probs + 1e-8), dim=1)
    )
    return pseudo_loss


def _train_supervised_batch(args, model, device, train_data, optimizer, scheduler=None):
    """Train on a single supervised batch."""
    label = train_data['label'].squeeze()
    
    # Get model predictions
    if args.MCAN.IFATT:
        _, predicted_interaction, crossatt_gene, crossatt_drug = model(args, train_data, device)
        # Compute HSIC loss for attention mechanism
        batch_HSIC_loss = HSIC_loss(
            crossatt_gene, crossatt_drug,
            s_x=args.MODEL.Kernel_bandwidth,
            s_y=args.MODEL.Kernel_bandwidth
        ) * args.MODEL.HSIC_loss_weight
    else:
        _, predicted_interaction, _, _ = model(args, train_data, device)
        batch_HSIC_loss = torch.tensor(0.0, device=device)
    
    # Compute task loss
    task_loss = _compute_task_loss(args, predicted_interaction, label, device)
    
    # Total loss
    if args.MCAN.IFATT:
        total_loss = task_loss + batch_HSIC_loss
    else:
        total_loss = task_loss
    
    # Backward pass
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    # Learning rate scheduling (only for non-AL tasks)
    if not args.AL.AL_TASK and scheduler is not None:
        scheduler.step()
    
    return total_loss.item(), batch_HSIC_loss.item()


def _train_pseudo_batch(args, model, device, pseudo_data, optimizer, pseudo_scheduler=None):
    """Train on a single pseudo-labeled batch."""
    # Get teacher and student predictions (IFATT doesn't affect pseudo loss computation)
    _, teacher_logits, student_logits, _, _ = model(args, pseudo_data, device, Pseudo_task=True)
    
    # Compute pseudo loss
    pseudo_loss = _compute_pseudo_loss(teacher_logits, student_logits, args.AL.Pseudo_lambda)
    
    # Backward pass
    optimizer.zero_grad()
    pseudo_loss.backward()
    optimizer.step()
    
    # Optional pseudo scheduler step
    if pseudo_scheduler is not None:
        pseudo_scheduler.step()
    
    return pseudo_loss.item()


def seed_torch(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_logger(filename: str, verbosity: int = 1, name: Optional[str] = None) -> logging.Logger:
    """Create and configure logger."""
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger
    
def _classification_loss(predicted_interaction, label, device,
                        nr_loss=None, domain_rho: float = None):
    """CE or NR-Loss (when enabled for SUAD-NR)."""
    label = label.to(device)
    if label.dim() == 0:
        label = label.unsqueeze(0)
    labels = label.long()
    if nr_loss is not None and domain_rho is not None:
        rho = torch.full(
            (labels.size(0),), float(domain_rho), device=device, dtype=torch.float32,
        )
        return nr_loss(predicted_interaction, labels, rho)
    if labels.size(0) == 1:
        return nn.CrossEntropyLoss(reduction='sum')(predicted_interaction, labels)
    return nn.CrossEntropyLoss()(predicted_interaction, labels)


def train(args, model, device, train_loader, val_loader, optimizer, epoch, logger, 
        scheduler=None, Pseudo_task: bool = False, Pseudo_loader=None, Pseudo_scheduler=None,
        nr_loss=None, domain_rho: float = None) -> Tuple[float, float]:
    """Train model for one epoch with optional pseudo-labeling."""
    train_losses_a_epoch = 0.0
    HSIC_loss_a_epoch = 0.0
    
    model.train()
    if Pseudo_task:
        logger.info('Updating self-training loss')
        for train_i, train_data in enumerate(tqdm(train_loader)):
            label = train_data['label'].squeeze()
            smiles = train_data['smiles']
            cell_line_id = train_data['cell_line_id']
            # With attention mechanism
            if args.MCAN.IFATT:
                _, predicted_interaction, crossatt_gene, crossatt_drug = model(args, train_data, device)
                batch_HSIC_loss = HSIC_loss(
                    crossatt_gene, crossatt_drug, 
                    s_x=args.MODEL.Kernel_bandwidth, 
                    s_y=args.MODEL.Kernel_bandwidth
                ) * args.MODEL.HSIC_loss_weight
                
                if args.predict_task == 'Classification':
                    CE_loss = _classification_loss(
                        predicted_interaction, label, device,
                        nr_loss=nr_loss, domain_rho=domain_rho,
                    )
                    train_loss = CE_loss + batch_HSIC_loss.to(device)
                else:
                    # Regression loss computation
                    predicted_values = predicted_interaction[:, 1].double()
                    MSE_loss = nn.MSELoss()(predicted_values, label.to(device))
                    train_loss = MSE_loss + batch_HSIC_loss.to(device)
                
                train_losses_a_epoch += train_loss.item()
                HSIC_loss_a_epoch += batch_HSIC_loss.item()
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()

            else:
                _, predicted_interaction, _, _ = model(args, train_data, device)
                if args.predict_task == 'Classification':
                    CE_loss = _classification_loss(
                        predicted_interaction, label, device,
                        nr_loss=nr_loss, domain_rho=domain_rho,
                    )
                    train_loss = CE_loss
                else:
                    # Regression loss computation
                    predicted_values = predicted_interaction[:, 1].double()
                    MSE_loss = nn.MSELoss()(predicted_values, label.to(device))
                    train_loss = MSE_loss

                train_losses_a_epoch += train_loss.item()
                HSIC_loss_a_epoch += 0
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()  
        logger.info('Updating pseudo-label loss')

        for _, Pseudo_data in enumerate(tqdm(Pseudo_loader)):
            if args.MCAN.IFATT:
                _, predicted_interaction, predict_Pseudo, _, _= model(args, Pseudo_data, device, Pseudo_task = True)
                predicted_interaction = F.softmax(predicted_interaction, dim=1)
                predict_Pseudo = F.softmax(predict_Pseudo, dim=1)
                Pseudo_loss = - args.AL.Pseudo_lambda * torch.mean(torch.sum(predicted_interaction * (torch.log(predict_Pseudo + 1e-6)), 1))
                optimizer.zero_grad()
                Pseudo_loss.backward()
                optimizer.step()
                # Pseudo_scheduler.step()
                
            else:
                _, predicted_interaction, predict_Pseudo, _, _= model(args, Pseudo_data, device, Pseudo_task = True)
                predicted_interaction = F.softmax(predicted_interaction, dim=1)
                predict_Pseudo = F.softmax(predict_Pseudo, dim=1)
                Pseudo_loss = - args.AL.Pseudo_lambda * torch.mean(torch.sum(predicted_interaction * (torch.log(predict_Pseudo + 1e-6)), 1))
                optimizer.zero_grad()
                Pseudo_loss.backward()
                optimizer.step()
                # Pseudo_scheduler.step()
    else:
        logger.info('Updating self-training loss')
        for train_i, train_data in enumerate(tqdm(train_loader)):
            label = train_data['label'].squeeze()
            smiles = train_data['smiles']
            cell_line_id = train_data['cell_line_id']

            # With attention mechanism
            if args.MCAN.IFATT:
                _, predicted_interaction, crossatt_gene, crossatt_drug = model(args, train_data, device)
                batch_HSIC_loss = HSIC_loss(
                    crossatt_gene, crossatt_drug, 
                    s_x=args.MODEL.Kernel_bandwidth, 
                    s_y=args.MODEL.Kernel_bandwidth
                ) * args.MODEL.HSIC_loss_weight
                
                if args.predict_task == 'Classification':
                    CE_loss = _classification_loss(
                        predicted_interaction, label, device,
                        nr_loss=nr_loss, domain_rho=domain_rho,
                    )
                    train_loss = CE_loss + batch_HSIC_loss.to(device)
                else:
                    # Regression loss computation
                    # .double() ensures consistent input format for MSE loss calculation
                    predicted_values = predicted_interaction[:, 1].double()
                    MSE_loss = nn.MSELoss()(predicted_values, label.to(device))
                    train_loss = MSE_loss + batch_HSIC_loss.to(device)
                train_losses_a_epoch += train_loss.item()
                HSIC_loss_a_epoch += batch_HSIC_loss.item()
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()
                if not args.AL.AL_TASK and scheduler is not None:
                    scheduler.step()

            else:
                _, predicted_interaction, _, _ = model(args, train_data, device)
                if args.predict_task == 'Classification':
                    CE_loss = _classification_loss(
                        predicted_interaction, label, device,
                        nr_loss=nr_loss, domain_rho=domain_rho,
                    )
                    train_loss = CE_loss
                else:
                    # Regression loss computation
                    predicted_values = predicted_interaction[:, 1].double()
                    MSE_loss = nn.MSELoss()(predicted_values, label.to(device))
                    train_loss = MSE_loss
                    
                train_losses_a_epoch += train_loss.item()
                HSIC_loss_a_epoch += 0
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()
                if not args.AL.AL_TASK and scheduler is not None:
                    scheduler.step()

    train_losses_a_epoch /= len(train_loader)
    HSIC_loss_a_epoch /= len(train_loader)
    return train_losses_a_epoch, HSIC_loss_a_epoch


def youden_threshold(y_true, scores) -> float:
    """Youden J = Sensitivity + Specificity - 1; pick threshold on validation only."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    fpr, tpr, thr = metrics.roc_curve(y_true, scores)
    if len(thr) == 0:
        return 0.5
    optimal_idx = int(np.argmax(tpr - fpr))
    return float(thr[optimal_idx])


def classification_metrics_at_threshold(y_true, scores, threshold: float):
    """Threshold-dependent metrics (Accuracy, F1, Sensitivity, Specificity, ...)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    acc = metrics.accuracy_score(y_true, pred)
    precision = metrics.precision_score(y_true, pred, zero_division=0)
    recall = metrics.recall_score(y_true, pred, zero_division=0)
    f1 = metrics.f1_score(y_true, pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = recall
    return pred, acc, precision, recall, f1, specificity, sensitivity


def fit_youden_threshold(args, model, device, loader) -> float:
    """Fit decision threshold on validation loader (max Youden J)."""
    y_true, scores, _ = _collect_eval_outputs(args, model, device, loader)
    return youden_threshold(y_true, scores)


def _collect_eval_outputs(args, model, device, loader):
    """Run inference; return labels, positive-class scores, mean CE loss."""
    model.eval()
    y_true, scores = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch_data in tqdm(loader, mininterval=1e-9):
            label = batch_data['label'].squeeze()
            _, predicted_scores, _, _ = model(args, batch_data, device)
            if label.dim() == 0:
                label = label.unsqueeze(0)
            if len(label) == 1:
                loss = nn.CrossEntropyLoss(reduction='sum')(predicted_scores, label.to(device))
            else:
                loss = nn.CrossEntropyLoss()(predicted_scores, label.to(device))
            probs = F.softmax(predicted_scores, 1).cpu().numpy()
            y_true.extend(label.cpu().numpy().reshape(-1))
            scores.extend(probs[:, 1])
            total_loss += loss.item()
    mean_loss = total_loss / max(len(loader), 1)
    return np.asarray(y_true), np.asarray(scores), mean_loss


def test(args, model, device, test_loader, split: str = "test",
         decision_threshold: Optional[float] = None):
    """Evaluate model on val/test.

    Classification:
      - AUC / AUPRC: threshold-free.
      - Accuracy, F1, Sensitivity, Specificity: use ``decision_threshold``.
      - split='val': if threshold is None, fit Youden on this loader (for monitoring).
      - split='test': pass threshold fitted on validation (see ``fit_youden_threshold``).
    """
    print(f'\nEvaluating model on {split}...')
    model.eval()
    test_losses_a_epoch = 0.0

    Y, P, S = [], [], []
    with torch.no_grad():
        for i, test_data in enumerate(tqdm(test_loader, mininterval=1e-9)):
            label = test_data['label'].squeeze()
            _, predicted_scores, _, _ = model(args, test_data, device)

            if args.predict_task == 'Classification':
                if label.dim() == 0:
                    label = label.unsqueeze(0)
                if len(label) == 1:
                    criterion = nn.CrossEntropyLoss(reduction='sum')
                    loss = criterion(predicted_scores, label.to(device))
                else:
                    loss = nn.CrossEntropyLoss()(predicted_scores, label.to(device))

                predicted_scores = F.softmax(predicted_scores, 1).to('cpu').data.numpy()
                predicted_labels = np.argmax(predicted_scores, axis=1)
                predicted_scores = predicted_scores[:, 1]
            else:
                predicted_values = predicted_scores[:, 1].double()
                loss = nn.MSELoss()(predicted_scores, label.to(device))
                predicted_scores = predicted_scores[:, 1].double().to('cpu').data.numpy()

            correct_labels = label.to('cpu')
            test_losses_a_epoch += loss.item()
            Y.extend(correct_labels)
            S.extend(predicted_scores)


    if args.predict_task == 'Classification':
        Y = np.asarray(Y)
        S = np.asarray(S)
        AUC = roc_auc_score(Y, S)
        PRC = average_precision_score(Y, S)
        test_losses_a_epoch /= len(test_loader)

        if decision_threshold is None:
            if split == 'val':
                decision_threshold = youden_threshold(Y, S)
            else:
                print(
                    'Warning: evaluating test split without a validation threshold; '
                    'fitting Youden on test (optimistic bias). '
                    'Pass decision_threshold=fit_youden_threshold(..., val_loader).'
                )
                decision_threshold = youden_threshold(Y, S)
        elif split == 'test':
            print(f'Using validation Youden threshold on test: {decision_threshold:.5f}')

        P, acc, precision, recall, f1, specificity, sensitivity = classification_metrics_at_threshold(
            Y, S, decision_threshold
        )
        return Y, P, test_losses_a_epoch, acc, precision, recall, AUC, PRC, sensitivity, specificity, f1
    else:
        test_losses_a_epoch /= len(test_loader)
        mse = mean_squared_error(Y, S)
        rmse = np.sqrt(mse) 
        mae = mean_absolute_error(Y, S)
        r2 = r2_score(Y, S)
        # Pearson correlation coefficient and p-value
        pearsonr_rho, pearsonr_pval = stats.pearsonr(Y, S)
        # Spearman rank correlation coefficient and p-value
        spearmanr_rho, spearmanr_pval = stats.spearmanr(Y, S)

        return Y, S, test_losses_a_epoch, mse, rmse, mae, r2, pearsonr_rho, pearsonr_pval, spearmanr_rho, spearmanr_pval


def save_val_result(args, val_result_savepath: str, epoch_len: int, epoch: int, logger, 
                train_loss_a_epoch: float, HSIC_loss_a_epoch: float, valid_loss_a_epoch: float, 
                valid_AUC: float, valid_PRC: float, valid_Accuracy: float, valid_Precision: float, 
                valid_Sensitivity: float, valid_Specificity: float, valid_F1: float, valid_Recall: float) -> None:
    """Save validation results for classification task."""
    if args.AL.AL_TASK:
        total_Epoch = args.AL.AL_START_Epoch
    else:
        total_Epoch = args.Epoch
    
    logger.info(f'[{epoch}/{total_Epoch}] ' +
            f'train_loss: {train_loss_a_epoch:.5f} ' +
            f'HSIC_loss: {HSIC_loss_a_epoch:.10f} ' +
            f'valid_loss: {valid_loss_a_epoch:.5f} ' +
            f'valid_AUC: {valid_AUC:.5f} ' +
            f'valid_PRC: {valid_PRC:.5f} ' +
            f'valid_Accuracy: {valid_Accuracy:.5f} ' +
            f'valid_Pre cision: {valid_Precision:.5f} ' +
            f'valid_Sensitivity: {valid_Sensitivity:.5f} ' +
            f'valid_Specificity: {valid_Specificity:.5f} ' +
            f'valid_F1: {valid_F1:.5f} ' +
            f'valid_Reacll: {valid_Recall:.5f} ') 
    
    os.makedirs(val_result_savepath, exist_ok=True)
    csv_path = os.path.join(val_result_savepath, 'val_results.csv')
    if not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as file:
            csv.writer(file).writerow([
                "epoch", "train_loss", "HSIC_loss", "val_loss",
                "valid_AUC", "valid_PRC", "valid_Accuracy", "valid_Precision",
                "valid_Sensitivity", "valid_Specificity", "valid_F1", "valid_Recall",
            ])

    with open(csv_path, mode='a', newline='') as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow([epoch,
            f"{train_loss_a_epoch:.5f}",
            f"{HSIC_loss_a_epoch:.10f}",
            f"{valid_loss_a_epoch:.5f}",
            f"{valid_AUC:.5f}",
            f"{valid_PRC:.5f}",
            f"{valid_Accuracy:.5f}",
            f"{valid_Precision:.5f}",
            f"{valid_Sensitivity:.5f}",
            f"{valid_Specificity:.5f}",
            f"{valid_F1:.5f}",
            f"{valid_Recall:.5f}"
        ])

def save_val_result_regression(args, val_result_savepath: str, epoch_len: int, epoch: int, logger, 
                            train_loss_a_epoch: float, HSIC_loss_a_epoch: float, valid_loss_a_epoch: float, 
                            valid_mse: float, valid_rmse: float, valid_mae: float, valid_r2: float, 
                            valid_pearsonr_rho: float, valid_pearsonr_pval: float, 
                            valid_spearmanr_rho: float, valid_spearmanr_pval: float) -> None:
    """Save validation results for regression task."""
    if args.AL.AL_TASK:
        total_Epoch = args.AL.AL_START_Epoch
    else:
        total_Epoch = args.Epoch
    
    logger.info(f'[{epoch}/{total_Epoch}] ' +
            f'train_loss: {train_loss_a_epoch:.5f} ' +
            f'HSIC_loss: {HSIC_loss_a_epoch:.10f} ' +
            f'valid_loss: {valid_loss_a_epoch:.5f} ' +
            f'valid_mse: {valid_mse:.5f} ' +
            f'valid_rmse: {valid_rmse:.5f} ' +
            f'valid_mae: {valid_mae:.5f} ' +
            f'valid_r2: {valid_r2:.5f} ' +
            f'valid_pearsonr_rho: {valid_pearsonr_rho:.5f} ' +
            f'valid_pearsonr_pval: {valid_pearsonr_pval:.5f} ' +
            f'valid_spearmanr_rho: {valid_spearmanr_rho:.5f} ' +
            f'valid_spearmanr_pval: {valid_spearmanr_pval:.5f} ') 

    os.makedirs(val_result_savepath, exist_ok=True)
    csv_path = os.path.join(val_result_savepath, 'val_results.csv')
    if not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as file:
            csv.writer(file).writerow([
                "epoch", "train_loss", "HSIC_loss", "val_loss",
                "valid_mse", "valid_rmse", "valid_mae", "valid_r2",
                "valid_pearsonr_rho", "valid_pearsonr_pval",
                "valid_spearmanr_rho", "valid_spearmanr_pval",
            ])

    with open(csv_path, mode='a', newline='') as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow([epoch,
            f"{train_loss_a_epoch:.5f}",
            f"{HSIC_loss_a_epoch:.10f}",
            f"{valid_loss_a_epoch:.5f}",
            f"{valid_mse:.5f}",
            f"{valid_rmse:.5f}",
            f"{valid_mae:.5f}",
            f"{valid_r2:.5f}",
            f"{valid_pearsonr_rho:.5f}",
            f"{valid_pearsonr_pval:.5f}",
            f"{valid_spearmanr_rho:.5f}",
            f"{valid_spearmanr_pval:.5f}"
        ])



def save_test_result(args, logger, test_result_savepath: str, test_AUC: float, test_PRC: float, 
                    test_Accuracy: float, test_Precision: float, test_Sensitivity: float, 
                    test_Specificity: float, test_F1: float, test_Recall: float) -> None:
    """Save test results for classification task."""
    logger.info(    f'source_test ' +
                    f'test_AUC: {test_AUC:.5f} ' +
                    f'test_PRC: {test_PRC:.5f} ' +
                    f'test_Accuracy: {test_Accuracy:.5f} ' +
                    f'test_Precision: {test_Precision:.5f} ' +
                    f'test_Sensitivity: {test_Sensitivity:.5f} ' +
                    f'test_Specificity: {test_Specificity:.5f} ' +
                    f'test_F1: {test_F1:.5f} ' +
                    f'test_Recall: {test_Recall:.5f} ') 
    with open(test_result_savepath + '/test_results.csv', mode='w', newline='') as file:
                writer = csv.writer(file)
                # Write header
                writer.writerow(["test_AUC", "test_PRC", "test_Accuracy", "test_Precision", "test_Sensitivity", "test_Specificity", "test_F1", "test_Recall"])
                writer.writerow([
                        f"{test_AUC:.5f}", 
                        f"{test_PRC:.5f}", 
                        f"{test_Accuracy:.5f}", 
                        f"{test_Precision:.5f}", 
                        f"{test_Sensitivity:.5f}", 
                        f"{test_Specificity:.5f}", 
                        f"{test_F1:.5f}", 
                        f"{test_Recall:.5f}"
                    ])
    
def save_test_result_regression(args, logger, test_result_savepath: str, test_Y, test_P, _, 
                            test_mse: float, test_rmse: float, test_mae: float, test_r2: float, 
                            test_pearsonr_rho: float, test_pearsonr_pval: float, 
                            test_spearmanr_rho: float, test_spearmanr_pval: float) -> None:
    """Save test results for regression task."""
    logger.info(    f'source_tes' + 
                    f'test_mse: {test_mse:.5f} ' +
                    f'test_rmse: {test_rmse:.5f} ' +
                    f'test_mae: {test_mae:.5f} ' +
                    f'test_r2: {test_r2:.5f} ' +
                    f'test_pearsonr_rho: {test_pearsonr_rho:.5f} ' +
                    f'test_pearsonr_pval: {test_pearsonr_pval:.5f} ' +
                    f'test_spearmanr_rho: {test_spearmanr_rho:.5f} ' +
                    f'test_spearmanr_pval: {test_spearmanr_pval:.5f} ') 
    with open(test_result_savepath + '/test_results.csv', mode='w', newline='') as file:
                writer = csv.writer(file)
                # Write header
                writer.writerow(["test_mse", "test_rmse", "test_mae", "test_r2", "test_pearsonr_rho", "test_pearsonr_pval", "test_spearmanr_rho", "test_spearmanr_pval"])
                writer.writerow([
                        f"{test_mse:.5f}", 
                        f"{test_rmse:.5f}", 
                        f"{test_mae:.5f}", 
                        f"{test_r2:.5f}", 
                        f"{test_pearsonr_rho:.5f}", 
                        f"{test_pearsonr_pval:.5f}", 
                        f"{test_spearmanr_rho:.5f}", 
                        f"{test_spearmanr_pval:.5f}"
                    ])


def show_time(start_time: float, end_time: float, task: str) -> None:
    """Display elapsed time for a task."""
    total_time_seconds = end_time - start_time
    hours = total_time_seconds // 3600
    minutes = (total_time_seconds % 3600) // 60
    seconds = total_time_seconds % 60
    print(f"{task} elapsed time: {int(hours)} hours {int(minutes)} minutes {int(seconds)} seconds")


class ActualSequentialSampler(Sampler):
    """Samples elements sequentially, always in the same order.

    Arguments:
        data_source (Dataset): dataset to sample from
    """

    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        return iter(self.data_source)

    def __len__(self):
        return len(self.data_source)



def row_norms(X, squared: bool = False):
    """Row-wise (squared) Euclidean norm of X.
    
    Equivalent to np.sqrt((X * X).sum(axis=1)), but also supports sparse
    matrices and does not create an X.shape-sized temporary.
    Performs no input validation.
    
    Parameters
    ----------
    X : array_like
        The input array
    squared : bool, optional (default = False)
        If True, return squared norms.
        
    Returns
    -------
    array_like
        The row-wise (squared) Euclidean norm of X.
    """
    norms = np.einsum('ij,ij->i', X, X)

    if not squared:
        np.sqrt(norms, norms)
    return norms

def kmeans_plus_plus_opt(X1, X2, n_clusters: int, init: List[int] = None, 
                        random_state=np.random.RandomState(1234), n_local_trials: Optional[int] = None):
    """Init n_clusters seeds according to k-means++ (adapted from scikit-learn source code).
    
    Parameters
    ----------
    X1, X2 : array or sparse matrix
        The data to pick seeds for. To avoid memory copy, the input data
        should be double precision (dtype=np.float64).
    n_clusters : integer
        The number of seeds to choose
    init : list
        List of points already picked
    random_state : int, RandomState instance
        The generator used to initialize the centers. Use an int to make the
        randomness deterministic.
    n_local_trials : integer, optional
        The number of seeding trials for each center (except the first),
        of which the one reducing inertia the most is greedily chosen.
        Set to None to make the number of trials depend logarithmically
        on the number of seeds (2+log(k)); this is the default.
        
    Notes
    -----
    Selects initial cluster centers for k-mean clustering in a smart way
    to speed up convergence. see: Arthur, D. and Vassilvitskii, S.
    "k-means++: the advantages of careful seeding". ACM-SIAM symposium
    on Discrete algorithms. 2007
    """
    if init is None:
        init = [0]

    n_samples, n_feat1 = X1.shape
    _, n_feat2 = X2.shape
    # x_squared_norms = row_norms(X, squared=True)
    centers1 = np.empty((n_clusters+len(init)-1, n_feat1), dtype=X1.dtype)
    centers2 = np.empty((n_clusters+len(init)-1, n_feat2), dtype=X1.dtype)

    idxs = np.empty((n_clusters+len(init)-1,), dtype=np.int64)

    # Set the number of local seeding trials if none is given
    if n_local_trials is None:
        # This is what Arthur/Vassilvitskii tried, but did not report
        # specific results for other than mentioning in the conclusion
        # that it helped.
        n_local_trials = 2 + int(np.log(n_clusters))

    # Pick first center randomly
    center_id = init

    centers1[:len(init)] = X1[center_id]
    centers2[:len(init)] = X2[center_id]
    idxs[:len(init)] = center_id

    # Initialize list of closest distances and calculate current potential
    distance_to_candidates = outer_product_opt(centers1[:len(init)], centers2[:len(init)], X1, X2).reshape(len(init), -1)

    candidates_pot = distance_to_candidates.sum(axis=1)
    best_candidate = np.argmin(candidates_pot)
    current_pot = candidates_pot[best_candidate]
    closest_dist_sq = distance_to_candidates[best_candidate]

    # Pick the remaining n_clusters-1 points
    for c in range(len(init), len(init)+n_clusters-1):
        # Choose center candidates by sampling with probability proportional
        # to the squared distance to the closest existing center
        rand_vals = random_state.random_sample(n_local_trials) * current_pot
        candidate_ids = np.searchsorted(closest_dist_sq.cumsum(),
                                        rand_vals)
        # XXX: numerical imprecision can result in a candidate_id out of range
        np.clip(candidate_ids, None, closest_dist_sq.size - 1,
                out=candidate_ids)

        # Compute distances to center candidates
        distance_to_candidates = outer_product_opt(X1[candidate_ids], X2[candidate_ids], X1, X2).reshape(len(candidate_ids), -1)

        # update closest distances squared and potential for each candidate
        np.minimum(closest_dist_sq, distance_to_candidates,
                out=distance_to_candidates)
        candidates_pot = distance_to_candidates.sum(axis=1)

        # Decide which candidate is the best
        best_candidate = np.argmin(candidates_pot)
        current_pot = candidates_pot[best_candidate]
        closest_dist_sq = distance_to_candidates[best_candidate]
        best_candidate = candidate_ids[best_candidate]

        idxs[c] = best_candidate

    return None, idxs[len(init)-1:]

def outer_product_opt(c1, d1, c2, d2):
    """Computes euclidean distance between a1xb1 and a2xb2 without evaluating / storing cross products."""
    B1, B2 = c1.shape[0], c2.shape[0]
    t1 = np.matmul(
        np.matmul(c1[:, None, :], c1[:, None, :].swapaxes(2, 1)), 
        np.matmul(d1[:, None, :], d1[:, None, :].swapaxes(2, 1))
    )
    t2 = np.matmul(
        np.matmul(c2[:, None, :], c2[:, None, :].swapaxes(2, 1)), 
        np.matmul(d2[:, None, :], d2[:, None, :].swapaxes(2, 1))
    )
    t3 = np.matmul(c1, c2.T) * np.matmul(d1, d2.T)
    t1 = t1.reshape(B1, 1).repeat(B2, axis=1)
    t2 = t2.reshape(1, B2).repeat(B1, axis=0)
    return t1 + t2 - 2 * t3



def mmd_loss(source_features: torch.Tensor, target_features: torch.Tensor, 
            kernel_mul: float = 2.0, kernel_num: int = 5, fix_sigma: Optional[float] = None) -> torch.Tensor:
    """Compute Maximum Mean Discrepancy (MMD) loss between source and target features."""
    source_batch_size = int(source_features.size()[0])
    target_batch_size = int(target_features.size()[0])
    
    # Handle different batch sizes by taking minimum
    min_batch_size = min(source_batch_size, target_batch_size)
    source_features_trimmed = source_features[:min_batch_size]
    target_features_trimmed = target_features[:min_batch_size]
    
    kernels = gaussian_kernel(source_features_trimmed, target_features_trimmed, 
                            kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    XX = kernels[:min_batch_size, :min_batch_size]
    YY = kernels[min_batch_size:, min_batch_size:]
    XY = kernels[:min_batch_size, min_batch_size:]
    YX = kernels[min_batch_size:, :min_batch_size]
    loss = torch.mean(XX + YY - XY - YX)
    return loss


def gaussian_kernel(source: torch.Tensor, target: torch.Tensor, 
                kernel_mul: float = 2.0, kernel_num: int = 5, 
                fix_sigma: Optional[float] = None) -> torch.Tensor:
    """Compute Gaussian kernel matrix."""
    n_samples = int(source.size()[0]) + int(target.size()[0])
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    L2_distance = ((total0 - total1) ** 2).sum(2)
    
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
    
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    return sum(kernel_val) / len(kernel_val)


def MMD_train(args, model, device, source_loader, target_loader, optimizer, epoch, logger, 
            scheduler=None, lambda_mmd: float = 1.0) -> Tuple[float, float, float]:
    """Train model with MMD domain adaptation loss."""
    model.train()

    total_loss = 0.0
    total_task_loss = 0.0
    total_mmd_loss = 0.0

    # Create iterators for both loaders
    source_iter = iter(source_loader)
    target_iter = iter(target_loader)
    num_batches = min(len(source_loader), len(target_loader))

    logger.info('Training with MMD domain adaptation')
    
    for i in range(num_batches):
        source_data = next(source_iter)
        target_data = next(target_iter)
        source_label = source_data['label'].squeeze()

        # Get model outputs with features
        if args.MCAN.IFATT:
            source_output, source_pred, source_gene, source_drug, source_feature = model(args, source_data, device, output_origin_feature=True)
            target_output, target_pred, target_gene, target_drug, target_feature = model(args, target_data, device, output_origin_feature=True)
        else:
            # For non-attention case, we need to handle the different return format
            source_output, source_pred, _, _ = model(args, source_data, device)
            target_output, target_pred, _, _ = model(args, target_data, device)
            # Use the output features as proxy for domain adaptation
            source_feature = source_output
            target_feature = target_output

        # Task loss
        if args.predict_task == 'Classification':
            if source_label.dim() == 0:
                source_label = source_label.unsqueeze(0)
            task_loss = nn.CrossEntropyLoss()(source_pred, source_label.to(device))
        else:
            predicted_values = source_pred[:, 1].double()
            task_loss = nn.MSELoss()(predicted_values, source_label.to(device))
            
        # MMD loss
        mmd = mmd_loss(source_feature, target_feature)
        loss = task_loss + lambda_mmd * mmd
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
            
        total_loss += loss.item()
        total_task_loss += task_loss.item()
        total_mmd_loss += mmd.item()
    
    avg_loss = total_loss / num_batches
    avg_task_loss = total_task_loss / num_batches
    avg_mmd_loss = total_mmd_loss / num_batches
    
    logger.info(f"Epoch {epoch}: total_loss={avg_loss:.4f}, task_loss={avg_task_loss:.4f}, mmd_loss={avg_mmd_loss:.4f}")
    return avg_loss, avg_task_loss, avg_mmd_loss