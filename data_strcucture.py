import torch
from torch.utils.data import DataLoader
import csv
from typing import List, Dict, Tuple


def read_csv(path: str) -> torch.Tensor:
    """
    ETTm1을 읽는 함수
    - path: csv 경로
    """

    with open(path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # 첫번째 행 skip
        csv_data = []

        for line in reader:
            line = line[1:]
            csv_data.append(torch.tensor([float(l)
                            for l in line], dtype=torch.float32))

    return torch.stack(csv_data)


def split_dataset(data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Dataset을 나누는 함수
    - data: 원본 Data들
    """
    n = len(data)

    train_end = int(n * 0.7)
    val_end = train_end + int(n * 0.1)

    splits = {}
    splits['train'] = data[:train_end]
    splits['validation'] = data[train_end:val_end]
    splits['test'] = data[val_end:]

    return splits['train'], splits['validation'], splits['test']


def window_dataset(dataset: torch.Tensor, seq_len: int = 84, pred_len: int = 24) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    데이터셋을 질문지와 정답으로 나누는 함수
    - dataset: 이미 나눠진 데이터셋
    - seq_len: Sequence의 길이 (default: 84)
    - pred_len: 예측할 Sequence의 길이 (default: 24)
    """
    windowed_dataset = {'x': [], 'y': []}

    for i in range(len(dataset) - seq_len - pred_len + 1):
        windowed_dataset['x'].append(dataset[i:i + seq_len]) # (N, seq_len, 7)
        # 마지막 열을 선택하고 싶으면 [,-1] 사용
        windowed_dataset['y'].append(
            dataset[i + seq_len:i + seq_len + pred_len, -1]) # (N, 24)

    return torch.stack(windowed_dataset['x']), torch.stack(windowed_dataset['y'])


def fit_normalizer(train_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    평균과 표준편차를 구해주는 함수
    - train_data: 데이터
    """
    mean, std = train_data.mean(dim=0), train_data.std(dim=0)
    std += 1e-7 # std가 0인 경우 방지
    
    return mean, std


def transform(data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """
    구해진 표준편차와 평균을 이용하여 정규화 시켜주는 함수
    - data: train/val/test 데이터들
    - mean: 구해진 평균
    - std: 구해진 표준편차
    """
    return (data - mean) / std
