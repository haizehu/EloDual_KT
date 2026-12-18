import torch
import torch.utils.data as data
import numpy as np

class getReader():
    def __init__(self, path):
        self.path = path

    def readData(self):

        problem_list = []
        ans_list = []
        split_char = ','

        read = open(self.path, 'r')
        for index, line in enumerate(read):
            if index % 3 == 0:
                pass

            elif index % 3 == 1:
                problems = line.strip().split(split_char)
                problems = list(map(int, problems))
                problem_list.append(problems)

            elif index % 3 == 2:
                ans = line.strip().split(split_char)
                ans = list(map(float, ans))
                ans = [int(x) for x in ans]
                ans_list.append(ans)

        read.close()
        return problem_list, ans_list

def calculate_aligned_personalized_difficulty(problem_list, skill_list, ans_list, GD_q, GD_kc, initial_elo=1500.0,
                                              k_factor=32.0):
    # 1. 映射到 Elo 分数段
    q_elos = 1000.0 + GD_q * 1000.0
    kc_elos = 1000.0 + GD_kc * 1000.0

    pd_q_list = []
    pd_kc_list = []

    for seq_prob, seq_skill, seq_ans in zip(problem_list, skill_list, ans_list):
        seq_pd_q = []
        seq_pd_kc = []

        # 【核心】：维护一个唯一的、对齐的“学生综合能力”
        student_elo = initial_elo

        for prob, skill, ans in zip(seq_prob, seq_skill, seq_ans):
            q_elo = q_elos[prob]
            kc_elo = kc_elos[skill]

            # 2. 基于当前唯一的 student_elo，分别计算对题目和知识点的期望胜率
            E_u_q = 1.0 / (1.0 + 10.0 ** ((q_elo - student_elo) / 400.0))
            E_u_kc = 1.0 / (1.0 + 10.0 ** ((kc_elo - student_elo) / 400.0))

            # 个性化难度 = 1 - 期望胜率
            seq_pd_q.append(1.0 - E_u_q)
            seq_pd_kc.append(1.0 - E_u_kc)

            # 3. 联合更新能力值
            E_u_combined = (E_u_q + E_u_kc) / 2.0

            # 依据真实作答和综合理论胜率的偏差，更新全局唯一的能力基准
            student_elo += k_factor * (float(ans) - E_u_combined)

        pd_q_list.append(seq_pd_q)
        pd_kc_list.append(seq_pd_kc)

    return pd_q_list, pd_kc_list

class KT_Dataset(data.Dataset):
    # 增加 GD_q 和 GD_kc 参数
    def __init__(self, problem_max, problem_list, skill_list, ans_list, min_problem_num, max_problem_num, GD_q, GD_kc):
        self.problem_max = problem_max
        self.min_problem_num = min_problem_num
        self.max_problem_num = max_problem_num

        skill_max = max([max(seq) for seq in skill_list]) if skill_list else 0
        print("Calculating Aligned Personalized Difficulties...")

        # 一次性传入 problem_list 和 skill_list，拿到严格对齐的两个难度矩阵
        pd_q_list, pd_kc_list = calculate_aligned_personalized_difficulty(
            problem_list, skill_list, ans_list, GD_q, GD_kc
        )
        print("Done!")

        self.problem_list, self.ans_list, self.skill_list = [], [], []
        self.pd_q_list, self.pd_kc_list = [], []  # 新增存储列表

        # 同步切分所有数据
        for (problem, ans, skill, pd_q, pd_kc) in zip(problem_list, ans_list, skill_list, pd_q_list, pd_kc_list):
            num = len(problem)
            if num < min_problem_num:
                continue
            elif num > max_problem_num:
                segment = num // max_problem_num

                if num > segment * max_problem_num:
                    self.problem_list.append(problem[:num - segment * max_problem_num])
                    self.ans_list.append(ans[:num - segment * max_problem_num])
                    self.skill_list.append(skill[:num - segment * max_problem_num])
                    self.pd_q_list.append(pd_q[:num - segment * max_problem_num])
                    self.pd_kc_list.append(pd_kc[:num - segment * max_problem_num])

                for i in range(segment):
                    self.problem_list.append(problem[i * max_problem_num:(i + 1) * max_problem_num])
                    self.ans_list.append(ans[i * max_problem_num:(i + 1) * max_problem_num])
                    self.skill_list.append(skill[i * max_problem_num:(i + 1) * max_problem_num])
                    self.pd_q_list.append(pd_q[i * max_problem_num:(i + 1) * max_problem_num])
                    self.pd_kc_list.append(pd_kc[i * max_problem_num:(i + 1) * max_problem_num])
            else:
                self.problem_list.append(problem)
                self.ans_list.append(ans)
                self.skill_list.append(skill)
                self.pd_q_list.append(pd_q)
                self.pd_kc_list.append(pd_kc)

    def __len__(self):
        return len(self.problem_list)

    def __getitem__(self, index):
        # 原有的读取逻辑
        now_problem = np.array(self.problem_list[index])
        now_skill = np.array(self.skill_list[index])
        now_ans = np.array(self.ans_list[index])

        # 读取 PD
        now_pd_q = np.array(self.pd_q_list[index])
        now_pd_kc = np.array(self.pd_kc_list[index])

        use_problem = np.zeros(self.max_problem_num, dtype=int)
        use_skill = np.zeros(self.max_problem_num, dtype=int)
        use_ans = np.zeros(self.max_problem_num, dtype=int)
        use_pd_q = np.zeros(self.max_problem_num, dtype=np.float32)  # 新增
        use_pd_kc = np.zeros(self.max_problem_num, dtype=np.float32)  # 新增

        num = len(now_problem)
        use_problem[-num:] = now_problem
        use_skill[-num:] = now_skill
        use_ans[-num:] = now_ans
        use_pd_q[-num:] = now_pd_q  # 新增
        use_pd_kc[-num:] = now_pd_kc  # 新增

        next_problem = use_problem[1:]
        last_problem = use_problem[:-1]
        next_skill = use_skill[1:]
        last_skill = use_skill[:-1]
        next_ans = use_ans[1:]
        last_ans = use_ans[:-1]

        # 切分 PD
        next_pd_q = use_pd_q[1:]
        last_pd_q = use_pd_q[:-1]
        next_pd_kc = use_pd_kc[1:]
        last_pd_kc = use_pd_kc[:-1]

        mask = np.zeros(self.max_problem_num - 1, dtype=int)
        mask[-num + 1:] = 1

        # 转换为 Tensor 返回
        return (torch.from_numpy(last_problem).long(),
                torch.from_numpy(last_skill).long(),
                torch.from_numpy(last_ans).long(),
                torch.from_numpy(last_pd_q).float(),  # 返回 last 题目难度
                torch.from_numpy(last_pd_kc).float(),  # 返回 last 知识点难度
                torch.from_numpy(next_problem).long(),
                torch.from_numpy(next_skill).long(),
                torch.from_numpy(next_ans).float(),
                torch.from_numpy(next_pd_q).float(),  # 返回 next 题目难度
                torch.from_numpy(next_pd_kc).float(),  # 返回 next 知识点难度
                torch.tensor(mask == 1))



def getLoader(problem_max, problem_list, skill_list, ans_list, batch_size, is_train, min_problem_num, max_problem_num,
              GD_q, GD_kc):

    # 传入 Dataset
    dataset = KT_Dataset(problem_max, problem_list, skill_list, ans_list, min_problem_num, max_problem_num, GD_q, GD_kc)

    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=4,
        pin_memory=True
    )
    return loader