import numpy as np
import pandas as pd
import torch
from RNA import RNA
from torch.nn import functional as F



class iFunction:

    def __init__(self) -> None:
        """"""

    @staticmethod
    def to_number(seq):
        base_dict = {
            'A': 0, 'C': 1, 'G': 2, 'T': 3
        }
        return torch.LongTensor([base_dict[c] for c in seq]).float().unsqueeze(-1)

    @staticmethod
    def to_eiip(seq):
        base_dict = {
            'A': 0.1260, 'T': 0.1335, 'C': 0.1340, 'G': 0.0806
        }
        return torch.tensor([base_dict[c] for c in seq]).float().unsqueeze(-1)

    @staticmethod
    def to_ncp(seq):
        base_dict = {
            'A': [1, 1, 1], 'T': [0, 0, 1], 'C': [0, 1, 0], 'G': [1, 0, 0], 'U': [0, 0, 1]
        }
        return torch.tensor([base_dict[c] for c in seq]).float().T

    @staticmethod
    def to_nd(seq):
        count_dict = {
            'A': 0, 'T': 0, 'C': 0, 'G': 0
        }
        res = []
        for i, (c,) in enumerate(seq):
            count_dict[c] += 1
            res.append(count_dict[c] / (i + 1))
        return torch.tensor(res).float().unsqueeze(-1)


    @staticmethod
    def fe_one_ncp(seq):
        x1 = iFunction.to_one_hot(seq)
        x3 = iFunction.to_ncp(seq)
        x = torch.cat([x1, x3], dim=-1)
        x.numpy()
        return x

    @staticmethod
    def fe_one_eiip(seq):
        x1 = iFunction.to_one_hot(seq)
        x3 = iFunction.to_eiip(seq)
        x = torch.cat([x1, x3], dim=-1)
        x = x.numpy()
        return x

    @staticmethod
    def fe_one_nd(seq):
        x1 = iFunction.to_one_hot(seq)
        x3 = iFunction.to_nd(seq)
        x = torch.cat([x1, x3], dim=-1)
        x = x.numpy()
        return x

    @staticmethod
    def fe_ncp_nd(seq):
        x2 = iFunction.to_ncp(seq)
        x3 = iFunction.to_nd(seq)
        x = torch.cat([x2, x3], dim=-1)
        x = x.numpy()
        return x
    @staticmethod
    def to_one_hot(seq):
        '''独热编码'''
        base_dict = {
            'A': 0, 'C': 3, 'G': 2, 'T': 1,'U': 1
        }
        return F.one_hot(torch.tensor([base_dict.get(c, 4) for c in seq]), 4).float().T

    @staticmethod
    def fe1(seq):
        x1 = iFunction.to_one_hot(seq)
        x2 = iFunction.to_eiip(seq)
        x3 = iFunction.to_ncp(seq)
        x4 = iFunction.to_nd(seq)
        x = torch.cat([x1, x2, x3, x4], dim=-1)
        x = x.numpy()
        return x

    @staticmethod
    def fe_one_eiip_ncp(seq):
        x1 = iFunction.to_one_hot(seq)
        x2 = iFunction.to_eiip(seq)
        x3 = iFunction.to_ncp(seq)
        x = torch.cat([x1, x2, x3], dim=-1)
        x.numpy()
        return x

    @staticmethod
    def fe_one_ncp_nd(seq):
        x1 = iFunction.to_one_hot(seq)
        x2 = iFunction.to_ncp(seq)
        x3 = iFunction.to_nd(seq)
        x = torch.cat([x1, x2, x3], dim=-1)
        x = x.numpy()
        return x

    @staticmethod
    def fe_one_eiip_nd(seq):
        x1 = iFunction.to_one_hot(seq)
        x2 = iFunction.to_nd(seq)
        x3 = iFunction.to_eiip(seq)
        x = torch.cat([x1, x2, x3], dim=-1)
        x = x.numpy()
        return x



    @staticmethod
    def fe_eiip_ncp_nd(seq):
        x1 = iFunction.to_ncp(seq)
        x2 = iFunction.to_nd(seq)
        x3 = iFunction.to_eiip(seq)
        x = torch.cat([x1, x2, x3], dim=-1)
        x = x.numpy()
        return x

    @staticmethod
    def RSS(seq):
        structure, _ = RNA.fold(seq)  # 只取 structure，忽略 energy
        n = len(structure)
        matrix = np.zeros((n, n), dtype=int)
        stack = []
        for i, char in enumerate(structure):
            if char == '(':
                stack.append(i)
            elif char == ')':
                j = stack.pop()
                matrix[i][j] = 1
                matrix[j][i] = 1
        return torch.tensor(matrix, dtype=torch.float32)


    @staticmethod
    def z_curve(seq):
        x, y, z = [0], [0], [0]
        for nucleotide in seq:
            delta_x = 1 if nucleotide in ['A', 'G'] else -1
            delta_y = 1 if nucleotide in ['A', 'C'] else -1
            delta_z = 1 if nucleotide in ['A', 'U', 'T'] else -1
            x.append(x[-1] + delta_x)
            y.append(y[-1] + delta_y)
            z.append(z[-1] + delta_z)
        tensor_3x41 = torch.tensor([x, y, z], dtype=torch.float)
        return tensor_3x41

    @staticmethod
    def CGR(sequence, img_size=64):
        # 设定四个角落的坐标
        corners = {
            'A': np.array([0.0, 0.0]),
            'C': np.array([0.0, 1.0]),
            'G': np.array([1.0, 1.0]),
            'U': np.array([1.0, 0.0])
        }

        # 起点是正中心
        pos = np.array([0.5, 0.5])

        # 初始化二维空间
        points = []

        # 生成CG轨迹
        for base in sequence.upper():
            if base not in corners:
                raise ValueError(f"非法字符 {base} 出现在RNA序列中！必须是A/C/G/U之一。")
            pos = (pos + corners[base]) / 2.0
            points.append(pos.copy())

        points = np.array(points)

        # 将轨迹映射到图像矩阵
        cgr_matrix = np.zeros((img_size, img_size))

        for point in points:
            x = int(point[0] * (img_size - 1))
            y = int(point[1] * (img_size - 1))
            cgr_matrix[y, x] += 1  # 注意y是行，x是列

        # 归一化处理
        cgr_matrix /= cgr_matrix.max()

        return cgr_matrix


    def rna_structure_to_matrix(seq):
        structure, _ = RNA.fold(seq)
        n = len(structure)
        matrix = np.zeros((n, n), dtype=int)
        stack = []
        for i, char in enumerate(structure):
            if char == '(':
                stack.append(i)
            elif char == ')':
                j = stack.pop()
                matrix[i][j] = 1
                matrix[j][i] = 1
        return torch.tensor(matrix, dtype=torch.float32)

