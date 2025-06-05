import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from typing import Union, List, SupportsIndex, Sequence, Callable, Optional, Any
from multimethod import multimethod as singledispatchmethod
from utils.encoder import iFunction
import yaml

with open("D:\scientific_research\my_paper2\paper2_code\config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

class iDataset(Dataset):
    def __init__(self, argc: Sequence[Any], y: Any = None, fe: Optional[Callable] = None) -> None:
        super().__init__()
        self.argc = list(map(lambda x: np.array(x), argc))
        self.X = self.argc[0]
        self.y = np.array(y) if y is not None else np.ones(shape=(len(self.X),))
        self.fe = fe if fe else lambda x: x

    @singledispatchmethod
    def __getitem__(self, index):
        print(index)
        raise NotImplementedError(f"only for int or slice or List[int]")

    @__getitem__.register
    def _(self, index: SupportsIndex):
        if len(self.argc) == 1:
            return self.fe(self.X[index]), self.y[index]
        else:
            return (self.fe(self.X[index]), *tuple(map(lambda x: x[index], self.argc[1:]))), self.y[index]

    @__getitem__.register
    def _(self, index: Union[slice, List[int]]):
        if len(self.argc) == 1:
            return (
                np.stack(list(map(self.fe, self.X[index])), axis=0),
                self.y[index],
            )
        else:
            return (
                (
                    np.stack(list(map(self.fe, self.X[index])), axis=0),
                    *tuple(map(lambda x: x[index], self.argc[1:])),
                ),
                self.y[index],
            )

    def subset(self, indices: Sequence[int]):
        return iDataset(tuple(map(lambda x: x[indices], self.argc)), y=self.y[indices], fe=self.fe)

    def __len__(self):
        return len(self.argc[0])


def get_deepm5C(encode_way,train_path='D:\scientific_research\my_paper2\paper2_code\data\data-coded\m5c-train.pkl',test_path='D:\scientific_research\my_paper2\paper2_code\data\data-coded\m5c-test.pkl'):
   #exp_encode
    if encode_way=='onehot+z_curve+ss_matrix':
        trainset = pd.read_pickle(train_path)
        testset = pd.read_pickle(test_path)
        return iDataset([trainset['one_hot'],trainset['z_curve'],trainset['ss_matrix']], y=trainset['label']), iDataset(
            [testset['one_hot'],testset['z_curve'],testset['ss_matrix']], testset['label'])
