"""内置 NumPy 小语言模型。

模型仅做演示，但具备真实的“推理权重”：词嵌入矩阵 + 位置嵌入 + 一个前馈层
+ 输出投影层，全部为内存中的 numpy 数组。前向过程为确定性计算：

    h = mean(embed[canon_ids] + pos_embed[positions])
    logits = h @ W1.T + b1 -> tanh -> @ W2.T + b2
    scores = softmax(logits)

模型只认识规范编号（v1 编号）。v2 的输入必须先由词表层换算成规范编号，
因此两版编号对“同一串词”会产生逐位相同的得分。
"""

from __future__ import annotations

import numpy as np

from .vocab import BOS_TOKEN, CANON_TOKENS, TOKEN_TO_CANON, VOCAB_SIZE

EMBED_DIM = 16
HIDDEN_DIM = 32
MAX_POSITIONS = 32
# 固定随机种子，保证每次容器启动权重一致、自测可复现
SEED = 20261206

DTYPE = np.float64

# 四张二维权重矩阵：选型时可各自选择“原精度保存”或“float16 保存”。
# b1 / b2 是偏置（一维），按需求“偏置照旧”，始终以原精度 float64 保存与计算。
MATRIX_NAMES: tuple[str, ...] = ("token_embed", "position_embed", "w1", "w2")
BIAS_NAMES: tuple[str, ...] = ("b1", "b2")
WEIGHT_NAMES: tuple[str, ...] = MATRIX_NAMES + BIAS_NAMES


def forward_with_arrays(
    arrays: dict[str, np.ndarray], canon_ids: list[int]
) -> np.ndarray:
    """用给定权重数组执行前向，输出规范编号空间的 logits（全程 float64 计算）。

    选型时 float16 保存的矩阵会先 ``astype(float16).astype(float64)`` 还原成
    原精度再传入，因此“保存精度”只影响驻留/部署字节与权重数值，不改变前向计算精度。
    """
    if not canon_ids:
        raise ValueError("输入序列至少应包含 BOS")
    if len(canon_ids) > MAX_POSITIONS:
        raise ValueError(f"序列长度 {len(canon_ids)} 超过上限 {MAX_POSITIONS}")
    for cid in canon_ids:
        if not 0 <= cid < VOCAB_SIZE:
            raise ValueError(f"规范编号 {cid} 越界")

    positions = np.arange(len(canon_ids), dtype=np.int64)
    ids = np.asarray(canon_ids, dtype=np.int64)
    h = arrays["token_embed"][ids] + arrays["position_embed"][positions]
    h = h.mean(axis=0)

    hidden = np.tanh(h @ arrays["w1"].T + arrays["b1"])
    logits = hidden @ arrays["w2"].T + arrays["b2"]
    return logits


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax。"""
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


class TinyNumpyLM:
    """纯 numpy 实现的迷你下一词评分模型。"""

    def __init__(self, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)

        # —— 推理权重（驻留内存的 ndarray）——
        self.token_embed = rng.normal(0.0, 0.5, size=(VOCAB_SIZE, EMBED_DIM)).astype(DTYPE)
        self.position_embed = rng.normal(
            0.0, 0.1, size=(MAX_POSITIONS, EMBED_DIM)
        ).astype(DTYPE)
        self.w1 = rng.normal(0.0, 0.5, size=(HIDDEN_DIM, EMBED_DIM)).astype(DTYPE)
        self.b1 = np.zeros(HIDDEN_DIM, dtype=DTYPE)
        self.w2 = rng.normal(0.0, 0.5, size=(VOCAB_SIZE, HIDDEN_DIM)).astype(DTYPE)
        self.b2 = np.zeros(VOCAB_SIZE, dtype=DTYPE)

        self.bos_canon_id = TOKEN_TO_CANON[BOS_TOKEN]
        self._rng = rng  # 预留：本演示不做随机采样

    # —— 权重内存占用 ——
    def weight_arrays(self) -> dict[str, np.ndarray]:
        """返回参与推理的全部权重数组（按名称）。"""
        return {
            "token_embed": self.token_embed,
            "position_embed": self.position_embed,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }

    def weight_bytes(self) -> int:
        """驻留内存的推理权重总字节数（按 ndarray.nbytes 求和）。"""
        return int(sum(arr.nbytes for arr in self.weight_arrays().values()))

    def weight_breakdown(self) -> list[dict[str, object]]:
        return [
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "bytes": int(arr.nbytes),
            }
            for name, arr in self.weight_arrays().items()
        ]

    # —— 前向 ——
    def forward(self, canon_ids: list[int]) -> np.ndarray:
        """输入规范编号序列（已含 BOS），输出每个规范编号的 logits。"""
        return forward_with_arrays(self.weight_arrays(), canon_ids)

    def score(self, canon_ids: list[int]) -> dict[str, np.ndarray]:
        """返回规范编号空间下的 logits 与 softmax 得分（长度均为 VOCAB_SIZE）。"""
        logits = self.forward(canon_ids)
        return {"logits": logits, "probs": softmax_probs(logits)}

    @staticmethod
    def tokens_to_canon_ids(tokens: list[str]) -> list[int]:
        """词项序列 -> 规范编号，未知词落到 <unk>（两版共用同一特殊词角色）。"""
        from .vocab import UNK_TOKEN

        unk_id = TOKEN_TO_CANON[UNK_TOKEN]
        return [TOKEN_TO_CANON.get(tok, unk_id) for tok in tokens]

    def describe(self) -> dict[str, object]:
        return {
            "vocab_size": VOCAB_SIZE,
            "tokens": list(CANON_TOKENS),
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "max_positions": MAX_POSITIONS,
            "dtype": str(DTYPE),
            "seed": SEED,
            "weight_bytes": self.weight_bytes(),
        }
