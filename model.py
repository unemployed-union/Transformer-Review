from typing import Any, List

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Positional Encoding을 해 주는 모듈.
    data(여기서는 84)개 위치 각각에 d_model차원 위치 vector를 더해주는 역할을 한다.
    """

    def __init__(self, d_model: int = 64, max_length: int = 5000) -> None:
        """
        - d_model: 모델의 차원(default = 64)
        - max_length: 최대 길이(토큰의 최대 길이, default = 5000)
        """
        super().__init__()

        # Buffer 위한 Type 미리 정의
        self.pe: torch.Tensor

        # 위치 및 hidden
        pe = torch.zeros(max_length, d_model)
        position = torch.arange(
            0, max_length, dtype=torch.float32).unsqueeze(1)

        # 논문에서 사용한 Positional Encoding 방법 사용
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) *
            (-math.log(10000.0) / d_model)
        )

        # 짝수에는 sin, 홀수에는 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # data와 차원을 맞추기 위함
        pe = pe.unsqueeze(0)  # (1, max_length, d_moel)

        self.register_buffer('pe', pe)

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        seq_len = data.size(1)
        return data + self.pe[:, :seq_len, :]


class InputEmbedding(nn.Module):
    def __init__(self, d_model: int = 64, features: int = 7) -> None:
        """
        원본 feature 입력을 Transformer 내부 표현으로 바꾸는 입력부로 바꿔준다.

        - features: 데이터의 특징 차원 수(default = 7)
        """
        super().__init__()

        # feature 차원을 d_model 차원으로 바꿔주는 함수
        self.input_projection = nn.Linear(features, d_model)
        self.pos_encoding = PositionalEncoding(d_model=d_model)

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        data = self.input_projection(data)
        data = self.pos_encoding(data)

        return data


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 64, head_num: int = 4) -> None:
        """
        - d_model: 모델의 차원(default = 64)
        - head_num: 헤더의 갯수(default = 4)
        """
        super().__init__()

        self.head_num = head_num
        self.d_model = d_model

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        """
        초기 상태에서는 서로 다른 랜덤 변환기지만,
        backpropagation으로 weight가 업데이트 되어
        각 proj마다 알맞는 역할을 학습하게 된다.
        """

        assert d_model % head_num == 0
        self.head_dim = d_model // head_num

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        # (B, 84, features) -> (B, 84, d_model)
        B, L, _ = data.shape

        # 각 요소에 맞게 Projection
        q, k, v = self.q_proj(data), self.k_proj(data), self.v_proj(data)

        # 각 시점의 d_model차원의 표현을 head_num개의 head가 각각 head_dim차원씩 나눠 갖게 만듦
        q = q.reshape(B, L, self.head_num, self.head_dim)
        k = k.reshape(B, L, self.head_num, self.head_dim)
        v = v.reshape(B, L, self.head_num, self.head_dim)

        # head별 attention 계산을 위해 L 차원과 H 차원의 위치를 바꿈
        # 각 head가 독립적으로 84개 시점 사이의 attention을 계산할 수 있게 만드는 것
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        """
        처음부터 (B, H, L, D)로 transpose하면 d_model 차원을 
        head_num * head_dim으로 쪼개는 것이 아닌
        (시점별 차원을 head로 나누는 것이 아닌)
        메모리에 저장된 순서대로 그냥 다시 끼워 넣는 것이 되므로
        의도한대로 작동하지 않는다.
        """

        k_transpose = k.transpose(-2, -1)

        # Query와 Key를 곱해서 attention score 생성
        # Attention Score는 각 query 시점이 각 key 시점을 얼마나 참고할지 나타내는 점수

        attn_score = q.matmul(k_transpose) / math.sqrt(self.head_dim)  # 참고 점수
        attn_weight = torch.softmax(attn_score, dim=-1)  # softmax를 거친 참고 비율
        attn_output = attn_weight.matmul(v)  # 그 비율로 V를 섞은 결과

        # head 별로 나뉘어 있던 결과를 다시 시점별 표현으로 복구하기 위함
        attn_output = attn_output.transpose(-3, -2)
        # Tensor의 Memory 배치를 연속적인 형태로 다시 정리해 주는 함수
        attn_output = attn_output.contiguous()
        attn_output = attn_output.reshape(B, L, self.d_model)

        output = self.out_proj(attn_output)

        return output


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int = 64, ffn_hidden: int = 128, dropout: float = 0.1) -> None:
        """
        Feed Forward Network 구현체.
        각 시점의 표현을 더 풍부한 공간에서 변환한 뒤 
        다시 d_model 차원으로 압축한다.
        GELU를 사용한다.

        - d_model: 모델의 차원(default = 64)
        - ffn_hidden: FFN 차원(default = 128)
        - dropout: Dropout할 값(default = 0.1)
        """
        super().__init__()

        self.extend_dim = nn.Linear(d_model, ffn_hidden)
        self.gelu = nn.GELU()
        self.reduce_dim = nn.Linear(ffn_hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        data = self.extend_dim(data) # 차원을 풍부하게 한 뒤
        data = self.gelu(data) # 데이터를 변환하고
        data = self.dropout(data) # 과적합 방지를 위해 Dropout을 적용한 뒤
        data = self.reduce_dim(data) # 다시 차원을 압축

        return data


class EncoderBlock(nn.Module):
    def __init__(
            self, 
            d_model: int = 64, 
            head_num: int = 4, 
            features: int = 7, 
            ffn_hidden: int = 128, 
            dropout: float = 0.1
        ) -> None:
        super().__init__()

        self.mha = MultiHeadAttention(d_model, head_num)
        self.ffn = FeedForwardNetwork(d_model, ffn_hidden, dropout)

