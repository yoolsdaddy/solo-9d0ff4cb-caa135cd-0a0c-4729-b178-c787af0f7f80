"""权重精度选型：四张矩阵逐张选择 float64 原精度或 float16 保存。

需求口径（与试跑页一一对应）：

* ``token_embed / position_embed / w1 / w2`` 四张二维权重矩阵，每张都可以
  “保留原精度（float64）”或“以 float16 保存”；偏置 ``b1 / b2`` 照旧，始终
  为 float64。
* 字节预算只统计**权重数组的实际驻留（保存）字节数**：选 float16 的矩阵按
  2 字节/元素计数，选原精度的按 8 字节/元素计数，偏置按 float64 计数。
* 前向计算仍用原精度：float16 矩阵先 ``astype(float16).astype(float64)``
  做一次量化-反量化模拟，再以 float64 走与原模型完全相同的前向路径。
* 对预算内的全部 ``2**4 = 16`` 种组合，用整批带词表版本的样例与原模型
  逐词（20 个词元）比较概率，取所有样例 × 所有词元上的最大绝对偏差；
  选最大绝对偏差最小的组合，偏差相同则选驻留字节更省的。
* 预算连最便宜的组合（四张矩阵全 float16 + 偏置 float64）都装不下时，
  不产生候选，调用方据此给出“最低所需字节数”。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .model import (
    BIAS_NAMES,
    MATRIX_NAMES,
    MAX_POSITIONS,
    WEIGHT_NAMES,
    TinyNumpyLM,
    forward_with_arrays,
    softmax_probs,
)
from .vocab import (
    BOS_TOKEN,
    CANON_TOKENS,
    SPECIAL_ROLES,
    TOKEN_TO_CANON,
    VERSIONS,
    VOCAB_SIZE,
)

ORIGINAL_DTYPE = "float64"
HALF_DTYPE = "float16"
CHOICE_DTYPES: tuple[str, ...] = (ORIGINAL_DTYPE, HALF_DTYPE)
DTYPE_ITEMSIZE: dict[str, int] = {ORIGINAL_DTYPE: 8, HALF_DTYPE: 2}

# 概率偏差允许范围（概率本身在 [0,1]，两个分布的逐词绝对差不超过 1）
MIN_TOLERANCE = 0.0
MAX_TOLERANCE = 1.0


class SelectionValidationError(ValueError):
    """选型请求输入不合法（路由层映射为 HTTP 400）。"""


@dataclass(frozen=True)
class Sample:
    """一条带词表版本的样例前缀；input_ids 是该版本编号空间下的前缀。"""

    version: str
    input_ids: tuple[int, ...]

    def canonical_sequence(self) -> list[int]:
        """请求版本编号 -> 规范编号，并在最前面补 <bos> 的规范编号。"""
        # <bos> 的规范编号即 TOKEN_TO_CANON[BOS_TOKEN]（v1 编号 1），
        # 与请求版本无关；样例里的前缀编号才需要逐个数换算。
        bos_canon = TOKEN_TO_CANON[BOS_TOKEN]
        version = VERSIONS[self.version]
        return [bos_canon] + [version.to_canon_id(i) for i in self.input_ids]

    def tokens(self) -> list[str]:
        vocab = VERSIONS[self.version]
        return [vocab.token_for_id(i) for i in self.input_ids]


@dataclass(frozen=True)
class WeightPlan:
    """一种精度组合：四张矩阵各自的保存精度（键顺序固定为 MATRIX_NAMES）。"""

    choices: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # frozen dataclass 里用 object.__setattr__ 规范化，保证键齐全、顺序固定
        normalized = {name: self.choices.get(name, ORIGINAL_DTYPE) for name in MATRIX_NAMES}
        for name, dtype in normalized.items():
            if dtype not in CHOICE_DTYPES:
                raise SelectionValidationError(
                    f"矩阵 {name} 的精度只能是 {ORIGINAL_DTYPE} 或 {HALF_DTYPE}，收到 {dtype!r}"
                )
        object.__setattr__(self, "choices", normalized)

    def mask(self) -> tuple[str, ...]:
        """确定性的组合掩码，例如 ('float64','float16','float16','float16')。"""
        return tuple(self.choices[name] for name in MATRIX_NAMES)

    def short_mask(self) -> str:
        return "".join("F" if d == ORIGINAL_DTYPE else "H" for d in self.mask())

    def to_dict(self) -> dict[str, str]:
        return dict(self.choices)


def all_plans() -> list[WeightPlan]:
    """枚举全部 16 种组合（顺序确定，仅用于最终同偏差时的确定性兜底）。"""
    return [
        WeightPlan(choices=dict(zip(MATRIX_NAMES, combo, strict=True)))
        for combo in itertools.product(CHOICE_DTYPES, repeat=len(MATRIX_NAMES))
    ]


def parse_samples(raw: object) -> list[Sample]:
    """把请求里的 samples 规范化为 Sample 列表并做与 /score 一致的编号校验。"""
    if not isinstance(raw, list) or not raw:
        raise SelectionValidationError("samples 必须是非空数组，每条样例包含 version 与 input_ids")
    samples: list[Sample] = []
    for idx, item in enumerate(raw):
        where = f"第 {idx + 1} 条样例"
        if not isinstance(item, dict):
            raise SelectionValidationError(f"{where}必须是对象 {{\"version\":..., \"input_ids\":[...]}}")
        version = item.get("version")
        if version not in VERSIONS:
            raise SelectionValidationError(
                f"{where}的 version={version!r} 未知，可选 v1 / v2（样例必须带词表版本）"
            )
        ids = item.get("input_ids", [])
        if not isinstance(ids, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in ids
        ):
            raise SelectionValidationError(f"{where}的 input_ids 必须是整数数组")
        if len(ids) >= MAX_POSITIONS:  # 自动补 BOS 后长度为 len+1，不得超过 MAX_POSITIONS
            raise SelectionValidationError(
                f"{where}前缀最多 {MAX_POSITIONS - 1} 个词元（自动补 BOS 后不超过 {MAX_POSITIONS}）"
            )
        vocab = VERSIONS[version]
        for i in ids:
            if not 0 <= i < VOCAB_SIZE:
                raise SelectionValidationError(
                    f"{where}编号 {i} 超出 {version} 词表范围 [0, {VOCAB_SIZE - 1}]"
                )
        samples.append(Sample(version=version, input_ids=tuple(ids)))
    return samples


def parse_budget(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise SelectionValidationError("budget_bytes 必须是整数字节数（>= 0）")
    if raw < 0:
        raise SelectionValidationError("budget_bytes 不能为负数")
    return raw


def parse_tolerance(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SelectionValidationError("max_prob_diff（允许的概率偏差）必须是数字")
    tol = float(raw)
    if not np.isfinite(tol) or tol < MIN_TOLERANCE or tol > MAX_TOLERANCE:
        raise SelectionValidationError("max_prob_diff 必须在 [0, 1] 之间")
    return tol


# —— 字节与权重构造 ——
def matrix_storage_bytes(model: TinyNumpyLM, plan: WeightPlan) -> dict[str, int]:
    return {
        name: int(model.weight_arrays()[name].size) * DTYPE_ITEMSIZE[plan.choices[name]]
        for name in MATRIX_NAMES
    }


def bias_bytes(model: TinyNumpyLM) -> int:
    return int(sum(model.weight_arrays()[name].nbytes for name in BIAS_NAMES))


def plan_total_bytes(model: TinyNumpyLM, plan: WeightPlan) -> int:
    """组合的实际驻留（保存）字节：四张矩阵按所选精度 + 偏置始终 float64。"""
    return sum(matrix_storage_bytes(model, plan).values()) + bias_bytes(model)


def plan_byte_breakdown(model: TinyNumpyLM, plan: WeightPlan) -> dict[str, object]:
    arrays = model.weight_arrays()
    matrices = []
    for name in MATRIX_NAMES:
        arr = arrays[name]
        dtype = plan.choices[name]
        matrices.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "elements": int(arr.size),
                "storage_dtype": dtype,
                "storage_bytes": int(arr.size) * DTYPE_ITEMSIZE[dtype],
                "compute_dtype": ORIGINAL_DTYPE,
                "quantized": dtype == HALF_DTYPE,
            }
        )
    biases = [
        {
            "name": name,
            "shape": list(arrays[name].shape),
            "dtype": str(arrays[name].dtype),
            "bytes": int(arrays[name].nbytes),
        }
        for name in BIAS_NAMES
    ]
    return {
        "matrices": matrices,
        "biases": biases,
        "bias_bytes": bias_bytes(model),
        "total_bytes": plan_total_bytes(model, plan),
    }


def build_compute_arrays(model: TinyNumpyLM, plan: WeightPlan) -> dict[str, np.ndarray]:
    """构造前向用权重：fp16 保存的矩阵量化-反量化回 float64，其余原样引用。"""
    arrays = model.weight_arrays()
    out: dict[str, np.ndarray] = {}
    for name in WEIGHT_NAMES:
        arr = arrays[name]
        if name in MATRIX_NAMES and plan.choices[name] == HALF_DTYPE:
            out[name] = arr.astype(np.float16).astype(np.float64)
        else:
            out[name] = arr
    return out


# —— 整批偏差评估 ——
@dataclass
class WorstLocation:
    sample_index: int
    version: str
    input_ids: list[int]
    input_tokens: list[str]
    canonical_input_ids: list[int]
    canonical_id: int
    token: str
    role: str | None
    version_token_id: int
    orig_score: float
    candidate_score: float
    abs_diff: float

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_index": self.sample_index,
            "version": self.version,
            "input_ids": self.input_ids,
            "input_tokens": self.input_tokens,
            "canonical_input_ids": self.canonical_input_ids,
            "canonical_id": self.canonical_id,
            "token": self.token,
            "role": self.role,
            "version_token_id": self.version_token_id,
            "orig_score": self.orig_score,
            "candidate_score": self.candidate_score,
            "abs_diff": self.abs_diff,
        }


@dataclass
class PlanEvaluation:
    plan: WeightPlan
    total_bytes: int
    max_abs_diff: float
    worst: WorstLocation

    def summary(self) -> dict[str, object]:
        return {
            "choices": self.plan.to_dict(),
            "mask": self.plan.short_mask(),
            "total_bytes": self.total_bytes,
            "max_abs_diff": self.max_abs_diff,
            "worst_token": self.worst.token,
            "worst_sample_index": self.worst.sample_index,
            "worst_version": self.worst.version,
        }


def _baseline_probs(model: TinyNumpyLM, samples: list[Sample]) -> list[np.ndarray]:
    """原模型对整批样例的概率（同规范序列只算一次）。"""
    cache: dict[tuple[int, ...], np.ndarray] = {}
    results: list[np.ndarray] = []
    for sample in samples:
        seq = sample.canonical_sequence()
        key = tuple(seq)
        if key not in cache:
            cache[key] = softmax_probs(forward_with_arrays(model.weight_arrays(), seq))
        results.append(cache[key])
    return results


def evaluate_plan(
    model: TinyNumpyLM,
    samples: list[Sample],
    baseline_probs: list[np.ndarray],
    plan: WeightPlan,
    total_bytes: int | None = None,
) -> PlanEvaluation:
    """用一个组合跑完整批样例，返回最大绝对偏差及其位置。"""
    arrays = build_compute_arrays(model, plan)
    max_diff = -1.0
    worst: WorstLocation | None = None

    for sidx, sample in enumerate(samples):
        seq = sample.canonical_sequence()
        cand = softmax_probs(forward_with_arrays(arrays, seq))
        base = baseline_probs[sidx]
        diffs = np.abs(cand - base)
        cid = int(np.argmax(diffs))
        d = float(diffs[cid])
        if d > max_diff:
            max_diff = d
            version = VERSIONS[sample.version]
            worst = WorstLocation(
                sample_index=sidx,
                version=sample.version,
                input_ids=list(sample.input_ids),
                input_tokens=sample.tokens(),
                canonical_input_ids=seq,
                canonical_id=cid,
                token=CANON_TOKENS[cid],
                role=SPECIAL_ROLES.get(CANON_TOKENS[cid]),
                version_token_id=version.from_canon_id(cid),
                orig_score=float(base[cid]),
                candidate_score=float(cand[cid]),
                abs_diff=d,
            )

    assert worst is not None  # samples 非空
    return PlanEvaluation(
        plan=plan,
        total_bytes=plan_total_bytes(model, plan) if total_bytes is None else total_bytes,
        max_abs_diff=max_diff,
        worst=worst,
    )


def minimum_required_bytes(model: TinyNumpyLM) -> tuple[int, WeightPlan]:
    """最便宜组合：四张矩阵全部 float16，偏置照旧 float64。"""
    cheapest = WeightPlan({name: HALF_DTYPE for name in MATRIX_NAMES})
    return plan_total_bytes(model, cheapest), cheapest


def select_weights(
    model: TinyNumpyLM,
    samples: list[Sample],
    budget_bytes: int,
    tolerance: float,
) -> dict[str, object]:
    """执行完整选型，返回可直接 JSON 化的结果字典。"""
    baseline = _baseline_probs(model, samples)
    min_bytes, cheapest = minimum_required_bytes(model)

    # 先按“实际驻留字节未超预算”过滤：只对预算内组合做整批偏差比较。
    # 字节数是确定性的，先算一次并随计划传递，避免重复求和。
    feasible_plans: list[tuple[WeightPlan, int]] = []
    total_plan_count = 0
    for plan in all_plans():
        total_plan_count += 1
        total = plan_total_bytes(model, plan)
        if total <= budget_bytes:
            feasible_plans.append((plan, total))

    base_response: dict[str, object] = {
        "budget_bytes": budget_bytes,
        "tolerance": tolerance,
        "sample_count": len(samples),
        "matrix_names": list(MATRIX_NAMES),
        "choice_dtypes": list(CHOICE_DTYPES),
        "minimum_required_bytes": min_bytes,
        "minimum_plan": {
            **plan_byte_breakdown(model, cheapest),
            "choices": cheapest.to_dict(),
            "mask": cheapest.short_mask(),
        },
        "budget_feasible_count": len(feasible_plans),
        "total_plan_count": total_plan_count,
    }

    if not feasible_plans:
        # 预算连最便宜的组合都装不下：选型失败，给出最低所需字节数
        return {
            **base_response,
            "feasible": False,
            "qualified": False,
            "best": None,
            "ranking": [],
            "message": (
                f"预算 {budget_bytes} B 装不下任何组合；最低需要 {min_bytes} B"
                "（四张矩阵全部 float16 保存，b1/b2 仍为 float64）。"
            ),
        }

    # 仅对预算内组合跑整批样例评估
    feasible_evals = [
        evaluate_plan(model, samples, baseline, plan, total_bytes=total)
        for plan, total in feasible_plans
    ]

    # 排序：最大绝对偏差升序 -> 驻留字节升序 -> 固定掩码顺序兜底
    plan_order = {plan.short_mask(): idx for idx, plan in enumerate(all_plans())}
    ranked = sorted(
        feasible_evals,
        key=lambda ev: (ev.max_abs_diff, ev.total_bytes, plan_order[ev.plan.short_mask()]),
    )
    best = ranked[0]
    qualified = best.max_abs_diff <= tolerance

    ranking = []
    for rank, ev in enumerate(ranked, start=1):
        row = ev.summary()
        row["rank"] = rank
        row["within_tolerance"] = ev.max_abs_diff <= tolerance
        ranking.append(row)

    best_detail = {
        **plan_byte_breakdown(model, best.plan),
        "choices": best.plan.to_dict(),
        "mask": best.plan.short_mask(),
        "max_abs_diff": best.max_abs_diff,
        "within_tolerance": qualified,
        "worst": best.worst.to_dict(),
    }

    if qualified:
        message = (
            f"选中组合 {best.plan.short_mask()}：驻留 {best.total_bytes} B，"
            f"整批最大概率绝对偏差 {best.max_abs_diff:.3e}，"
            f"未超过允许偏差 {tolerance:.6f}，可应用到试算表单。"
        )
    else:
        message = (
            f"预算内最优组合 {best.plan.short_mask()} 的最大绝对偏差 "
            f"{best.max_abs_diff:.3e} 仍超过允许偏差 {tolerance:.6f}，已标明超差；"
            "当前试算配置保持不变，可放宽偏差或提高预算后重新选型。"
        )

    return {
        **base_response,
        "feasible": True,
        "qualified": qualified,
        "best": best_detail,
        "ranking": ranking,
        "message": message,
    }


def plan_from_request(raw: object) -> WeightPlan | None:
    """解析 /score 请求里的 weight_plan；缺省（None）表示全部原精度。"""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SelectionValidationError("weight_plan 必须是 {矩阵名: 精度} 对象")
    unknown = set(raw) - set(MATRIX_NAMES)
    if unknown:
        raise SelectionValidationError(
            f"weight_plan 含未知矩阵 {sorted(unknown)}，可选：{list(MATRIX_NAMES)}"
        )
    if set(raw) != set(MATRIX_NAMES):
        raise SelectionValidationError(
            f"weight_plan 必须同时给出四张矩阵的精度：{list(MATRIX_NAMES)}"
        )
    return WeightPlan(choices={name: raw[name] for name in MATRIX_NAMES})
