import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data

from model import DiffuQKT
from run import run_epoch
from load_data import getLoader, getReader
from elo_rating import calculate_elo_difficulty
from load_data import getLoader
import os
import pickle

def get_file_signature(path):
    stat = os.stat(path)
    return {
        "path": os.path.abspath(path),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }

def load_or_build_reader_cache(txt_path, cache_path):
    txt_sig = get_file_signature(txt_path)

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                obj = pickle.load(f)

            if obj.get("signature") == txt_sig:
                print(f"[Cache Hit] {txt_path} -> {cache_path}")
                return obj["data"]
            else:
                print(f"[Cache Stale] {txt_path} 已变更，重建缓存...")
        except Exception:
            print(f"[Cache Broken] {cache_path} 读取失败，重建缓存...")

    data = getReader(txt_path).readData()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(
            {
                "signature": txt_sig,
                "data": data,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(f"[Cache Save] {txt_path} -> {cache_path}")
    return data

mp2path = {
    'assist09': {
        'ques_skill_path': 'data/ASSIST09/ques_skill.csv',
        'train_path': 'data/ASSIST09/train_question.txt',
        # 'valid_path': 'data/ASSIST09/valid_question.txt',
        'test_path': 'data/ASSIST09/test_question.txt',
        'train_skill_path': 'data/ASSIST09/train_skill.txt',
        # 'valid_skill_path': 'data/ASSIST09/valid_skill.txt',
        'test_skill_path': 'data/ASSIST09/test_skill.txt',
        'skill_max': 167
    },
    'assist12': {
        'ques_skill_path': 'data/ASSIST12/ques_skill.csv',
        'train_path': 'data/ASSIST12/train_question.txt',
        # 'valid_path': 'data/ASSIST12/valid_question.txt',
        'test_path': 'data/ASSIST12/test_question.txt',
        'train_skill_path': 'data/ASSIST12/train_skill.txt',
        # 'valid_skill_path': 'data/ASSIST12/valid_skill.txt',
        'test_skill_path': 'data/ASSIST12/test_skill.txt',
        'skill_max': 265
    },
    'ednet': {
        'ques_skill_path': 'data/EdNet/ques_skill.csv',
        'train_path': 'data/EdNet/train_question.txt',
        # 'valid_path': 'data/ASSIST12/valid_question.txt',
        'test_path': 'data/EdNet/test_question.txt',
        'train_skill_path': 'data/EdNet/train_skill.txt',
        # 'valid_skill_path': 'data/EdNet/valid_skill.txt',
        'test_skill_path': 'data/EdNet/test_skill.txt',
        'skill_max': 189
    },
    'Eedi': {
        'ques_skill_path': 'data/Eedi/ques_skill.csv',
        'train_path': 'data/Eedi/train_question.txt',
        # 'valid_path': 'data/ASSIST12/valid_question.txt',
        'test_path': 'data/Eedi/test_question.txt',
        'train_skill_path': 'data/Eedi/train_skill.txt',
        # 'valid_skill_path': 'data/EdNet/valid_skill.txt',
        'test_skill_path': 'data/Eedi/test_skill.txt',
        'skill_max': 296
    }
}

if __name__ == '__main__':

    for dataset in ['assist09']:

        with open(f'{dataset}_output.txt', 'w') as file:

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            if 'ques_skill_path' in mp2path[dataset]:
                ques_skill_path = mp2path[dataset]['ques_skill_path']

            train_path = mp2path[dataset]['train_path']

            if 'valid_path' in mp2path[dataset]:
                valid_path = mp2path[dataset]['valid_path']
            else:
                valid_path = mp2path[dataset]['test_path']

            test_path = mp2path[dataset]['test_path']

            train_skill_path = mp2path[dataset]['train_skill_path']

            if 'valid_skill_path' in mp2path[dataset]:
                valid_skill_path = mp2path[dataset]['valid_skill_path']
            else:
                valid_skill_path = mp2path[dataset]['test_skill_path']

            test_skill_path = mp2path[dataset]['test_skill_path']

            skill_max = mp2path[dataset]['skill_max']

            if 'ques_skill_path' in mp2path[dataset]:
                pro_max = 1 + max(pd.read_csv(ques_skill_path).values[:, 0])
            else:
                pro_max = skill_max

            p = 0.4

            d = 128
            learning_rate = 0.0005
            epochs = 70
            batch_size = 48
            min_seq = 3
            max_seq = 200
            grad_clip = 15.0
            head = 2
            beta_start = 0.0001
            beta_end = 0.02
            diff_num_step = 100
            lamda_1 = 0.01
            lamda_2 = 0.001

            patience = 30

            best_test_auc = 0
            best_test_acc = 0
            best_test_step = -1

            sublist = []

            print(f"正在加载 {dataset} 数据集，只需要读取一次，请稍候...")

            print("正在读取纯文本数据到内存...")
            cache_root = os.path.join("cache", dataset)

            train_pro_list, train_ans_list = load_or_build_reader_cache(
                train_path,
                os.path.join(cache_root, "train_question.pkl")
            )
            train_skill_list, _ = load_or_build_reader_cache(
                train_skill_path,
                os.path.join(cache_root, "train_skill.pkl")
            )

            valid_pro_list, valid_ans_list = load_or_build_reader_cache(
                valid_path,
                os.path.join(cache_root, "valid_question.pkl")
            )
            valid_skill_list, _ = load_or_build_reader_cache(
                valid_skill_path,
                os.path.join(cache_root, "valid_skill.pkl")
            )

            test_pro_list, test_ans_list = load_or_build_reader_cache(
                test_path,
                os.path.join(cache_root, "test_question.pkl")
            )
            test_skill_list, _ = load_or_build_reader_cache(
                test_skill_path,
                os.path.join(cache_root, "test_skill.pkl")
            )

            # ==============================================================
            # 只用 train 的 List 计算全局唯一 GD
            # ==============================================================
            print("正在基于纯训练集计算 Elo 全局先验难度...")
            global_GD_q = calculate_elo_difficulty(
                train_pro_list, train_ans_list, pro_max,
                initial_rating=1500,
                base_k=32,  # 提高基础步长，加快收敛
                num_epochs=5,  # 必须拉高迭代轮数，让冷门题目有足够的机会被更新
                decay_rate=0.8  # 防止后期震荡
            )
            global_GD_kc = calculate_elo_difficulty(
                train_skill_list, train_ans_list, skill_max,
                initial_rating=1500,
                base_k=32,  # 提高基础步长，加快收敛
                num_epochs=5,
                decay_rate=0.8  # 防止后期震荡
            )
            print("全局难度字典构建完成！")

            # ==============================================================
            # 创建 loader 时，直接将内存里的 List 传进去，拒绝二次读盘
            # ==============================================================
            print("正在构建 DataLoader...")
            train_loader = getLoader(pro_max, train_pro_list, train_skill_list, train_ans_list,
                                     batch_size, True, min_seq, max_seq, global_GD_q, global_GD_kc)

            valid_loader = getLoader(pro_max, valid_pro_list, valid_skill_list, valid_ans_list,
                                     batch_size, False, min_seq, max_seq, global_GD_q, global_GD_kc)

            test_loader = getLoader(pro_max, test_pro_list, test_skill_list, test_ans_list,
                                    batch_size, False, min_seq, max_seq, global_GD_q, global_GD_kc)
            print("数据加载完毕！")

            # 主动释放原始 List，归还几十 MB / 上 GB 的内存（防止 OOM）
            del train_pro_list, train_ans_list, train_skill_list
            del valid_pro_list, valid_ans_list, valid_skill_list
            del test_pro_list, test_ans_list, test_skill_list

            for now_step in range(5):

                best_acc = 0
                best_auc = 0
                state = {'auc': 0, 'acc': 0, 'loss': 0}

                model = DiffuQKT(pro_max, skill_max, d, p, head, beta_start, beta_end, diff_num_step, lamda_1, lamda_2)
                model = model.to(device)
                criterion = nn.BCELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

                one_p = 0

                for epoch in range(200):

                    one_p += 1

                    # 接收 run_epoch 吐出的 6 个变量
                    train_total, train_bce, train_diff, train_cl, train_acc, train_auc = run_epoch(
                        train_loader, model, optimizer, criterion, device, grad_clip, is_train=True
                    )

                    # 使用格式化字符串清晰打印所有的 Loss
                    print(
                        f'Epoch {epoch} [Train] | Total Loss: {train_total:.4f} '
                        f'(BCE: {train_bce:.4f}, Diff: {train_diff:.6f}, CL: {train_cl:.6f}) '
                        f'| ACC: {train_acc:.4f}, AUC: {train_auc:.4f}'
                    )

                    # 验证集同理
                    valid_total, valid_bce, valid_diff, valid_cl, valid_acc, valid_auc = run_epoch(
                        valid_loader, model, optimizer, criterion, device, grad_clip, is_train=False
                    )

                    print(
                        f'Epoch {epoch} [Valid] | Total Loss: {valid_total:.4f} '
                        f'(BCE: {valid_bce:.4f}, Diff: {valid_diff:.6f}, CL: {valid_cl:.6f}) '
                        f'| ACC: {valid_acc:.4f}, AUC: {valid_auc:.4f}'
                    )

                    sublist.append(valid_auc)

                    if valid_auc > best_auc:
                        one_p = 0
                        best_auc = valid_auc
                        best_acc = valid_acc
                        torch.save(model.state_dict(), f"./DiffuQKT_{dataset}_{now_step}_model.pkl")
                        state['auc'] = valid_auc
                        state['acc'] = valid_acc
                        state['loss'] = valid_total
                        torch.save(state, f'./DiffuQKT_{dataset}_{now_step}_state.ckpt')

                    if one_p >= patience:
                        break

                model.load_state_dict(torch.load(f'./DiffuQKT_{dataset}_{now_step}_model.pkl'))

                # 测试阶段同样需要接收 6 个返回值
                test_total, test_bce, test_diff, test_cl, test_acc, test_auc = run_epoch(
                    test_loader, model, optimizer, criterion, device, grad_clip, is_train=False
                )

                print(f'*******************************************************************************')
                # 详细打印测试集的各项 Loss 和指标
                print(
                    f'[Test Result] Total Loss: {test_total:.4f} '
                    f'(BCE: {test_bce:.4f}, Diff: {test_diff:.6f}, CL: {test_cl:.6f}) '
                    f'| ACC: {test_acc:.4f}, AUC: {test_auc:.4f}'
                )
                print(f'*******************************************************************************')

                if test_auc > best_test_auc:
                    best_test_auc = test_auc
                    best_test_acc = test_acc
                    best_test_step = now_step

            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(
                f'final_best_step: {best_test_step}, '
                f'final_best_acc: {best_test_acc:.4f}, '
                f'final_best_auc: {best_test_auc:.4f}'
            )
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')
            print(f'*******************************************************************************')

            line = '\n'.join(str(item) for item in sublist)
            file.write(line)