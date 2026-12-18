from sklearn import metrics
from tqdm import tqdm
import torch
import numpy as np
import torch.nn as nn

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# 注意：这里去掉了 import getLoader，因为我们把它移到 main.py 去执行了

def run_epoch(data_loader, model, optimizer, criterion, device, grad_clip, is_train=True, scaler=None):
    total_correct = 0
    total_num = 0

    # 分别记录总 Loss 和 三个子 Loss
    total_loss_all = []
    total_bce = []
    total_diff = []
    total_cl = []

    labels = []
    outputs = []

    if is_train:
        model.train()
    else:
        model.eval()

    # 直接使用传进来的 data_loader
    for i, data in tqdm(enumerate(data_loader), desc='加载中...'):

        # 解包 11 个 Tensor（必须和 load_data.py 的返回值一一对应）
        last_problem, last_skill, last_ans, last_pd_q, last_pd_kc, \
            next_problem, next_skill, next_ans, next_pd_q, next_pd_kc, mask = \
            [d.to(device, non_blocking=True) for d in data]

        if is_train:
            # 把多出来的难度 Tensor 传给 model
            predict, diff_loss, cl_loss = model(
                last_problem, last_skill, last_ans, last_pd_q, last_pd_kc,
                next_problem, next_skill, next_ans, next_pd_q, next_pd_kc, mask
            )

            next_predict = torch.masked_select(predict, mask)
            next_true = torch.masked_select(next_ans, mask)

            # 临时检查一下目标标签是否全都是 0 和 1
            assert torch.all((next_true == 0) | (next_true == 1)), "标签中存在非 0 或 1 的脏数据！"

            bce_loss = criterion(next_predict, next_true)
            loss = bce_loss + diff_loss + cl_loss

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_bce.append(bce_loss.item())
            total_diff.append(diff_loss.item())
            total_cl.append(cl_loss.item())
            total_loss_all.append(loss.item())

            labels.extend(next_true.view(-1).data.cpu().numpy())
            outputs.extend(next_predict.view(-1).data.cpu().numpy())

            total_num += len(next_true)

            to_pred = (next_predict >= 0.5).long()
            total_correct += (next_true == to_pred).sum()
        else:
            with torch.no_grad():
                predict, diff_loss, cl_loss = model(
                    last_problem, last_skill, last_ans, last_pd_q, last_pd_kc,
                    next_problem, next_skill, next_ans, next_pd_q, next_pd_kc, mask, False
                )

                next_predict = torch.masked_select(predict, mask)
                next_true = torch.masked_select(next_ans, mask)

                bce_loss = criterion(next_predict, next_true)
                loss = bce_loss + diff_loss + cl_loss

                labels.extend(next_true.view(-1).data.cpu().numpy())
                outputs.extend(next_predict.view(-1).data.cpu().numpy())

                total_bce.append(bce_loss.item())
                total_diff.append(diff_loss.item())
                total_cl.append(cl_loss.item())
                total_loss_all.append(loss.item())

                total_num += len(next_true)

                to_pred = (next_predict >= 0.5).long()
                total_correct += (next_true == to_pred).sum()

    avg_total = np.average(total_loss_all)
    avg_bce = np.average(total_bce)
    avg_diff = np.average(total_diff)
    avg_cl = np.average(total_cl)
    acc = total_correct * 1.0 / total_num
    auc = metrics.roc_auc_score(labels, outputs)

    # 按照顺序返回
    return avg_total, avg_bce, avg_diff, avg_cl, acc, auc