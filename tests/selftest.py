"""端到端自测（标准库 unittest，无需额外依赖）。

覆盖：
1. 词表置换合法性：两版词项/角色一致，v2 仅编号重排，双向映射互逆；
2. 换号一致性：同一串词在 v1/v2 编号下逐词得分完全一致，回包使用请求版本编号；
3. 撤版语义：撤下 v2 后新 v2 请求 409，v1 始终可用；
4. 在途语义：已受理的 v2 延迟请求在撤版后仍按受理时的 v2 编号回包；
5. 权重字节：/model/weights 的汇总与各 ndarray.nbytes 之和一致；
6. 输入校验：越界编号、未知版本、非法延迟等返回 400；
7. 精度选型：16 组合字节阶梯、预算过滤、偏差排序与同偏差省内存兜底、
   预算不足给最低字节、达标/超差标记、最大偏差位置、/select-weights 与
   携带 weight_plan 的 /score（回包仍用请求版本编号）。
"""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from app import selection as sel
from app.model import EMBED_DIM, HIDDEN_DIM, MAX_POSITIONS, TinyNumpyLM
from app.service import create_app
from app.vocab import CANON_TOKENS, V1, V2, VERSIONS, VOCAB_SIZE, validate_versions

# 与网页默认样例批一致的 8 条带版本前缀（4 个词串各有 v1/v2 两种编号）
DEFAULT_BATCH = [
    {"version": "v1", "input_ids": [4, 5, 7]},
    {"version": "v2", "input_ids": [19, 1, 15]},
    {"version": "v1", "input_ids": [8, 9, 10]},
    {"version": "v2", "input_ids": [0, 8, 14]},
    {"version": "v1", "input_ids": [12, 13, 14]},
    {"version": "v2", "input_ids": [18, 6, 11]},
    {"version": "v1", "input_ids": [18, 19, 5]},
    {"version": "v2", "input_ids": [13, 9, 1]},
]

# 实测（固定种子）关键结论，用于回归锁定演示口径
EXPECTED_QUALIFIED_MASK_9000 = "HHHF"  # budget=9000, tol=1e-4 -> w2 保留 fp64
EXPECTED_OVER_MASK_8000 = "HHFH"       # budget=8000, tol=1e-4 -> w1 保留 fp64 仍超差
MIN_REQUIRED_BYTES = 4384
ORIGINAL_TOTAL_BYTES = 16288


class _ZeroWeightModel:
    """所有权重为 0 的假模型：fp16/fp64 取值完全相同，用于同偏差字节兜底测试。"""

    def __init__(self) -> None:
        self._arrays = {
            "token_embed": np.zeros((VOCAB_SIZE, EMBED_DIM), dtype=np.float64),
            "position_embed": np.zeros((MAX_POSITIONS, EMBED_DIM), dtype=np.float64),
            "w1": np.zeros((HIDDEN_DIM, EMBED_DIM), dtype=np.float64),
            "b1": np.zeros(HIDDEN_DIM, dtype=np.float64),
            "w2": np.zeros((VOCAB_SIZE, HIDDEN_DIM), dtype=np.float64),
            "b2": np.zeros(VOCAB_SIZE, dtype=np.float64),
        }

    def weight_arrays(self) -> dict[str, np.ndarray]:
        return self._arrays


class VocabPermutationTests(unittest.TestCase):
    def test_permutation_is_renumber_only(self) -> None:
        validate_versions()  # 启动自检不抛异常
        # 词项集合一致、等长无重复
        self.assertEqual(sorted(V1.tokens), sorted(V2.tokens))
        self.assertEqual(len(set(V2.tokens)), VOCAB_SIZE)
        # v2 确实重排了
        self.assertNotEqual(V1.tokens, V2.tokens)
        # 双向映射互逆
        for cid in range(VOCAB_SIZE):
            v2_id = V2.from_canon_id(cid)
            self.assertEqual(V2.to_canon_id(v2_id), cid)
        # 特殊词角色绑定在相同词项上，只是编号不同
        for role in ("pad", "bos", "eos", "unk"):
            v1_id, v2_id = V1.special_id(role), V2.special_id(role)
            self.assertEqual(V1.token_for_id(v1_id), V2.token_for_id(v2_id))
            self.assertEqual(V1.role_for_id(v1_id), role)
            self.assertEqual(V2.role_for_id(v2_id), role)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app()
        self.client = self.app.test_client()
        # 每个用例前恢复默认：v1/v2 均启用
        self.client.post("/admin/v2", json={"enabled": True})

    def _scores_by_canon(self, resp_json: dict) -> dict[int, float]:
        return {row["canonical_id"]: row["score"] for row in resp_json["scores"]}

    def test_same_words_same_scores_across_versions(self) -> None:
        # 同一串词 ["the", "cat"]，分别换成两版编号
        words = ["the", "cat"]
        v1_ids = [V1.id_for_token(t) for t in words]
        v2_ids = [V2.id_for_token(t) for t in words]
        # 编号确实不同（至少一个不同），但词项相同
        self.assertNotEqual(v1_ids, v2_ids)

        r1 = self.client.post("/score", json={"version": "v1", "input_ids": v1_ids})
        r2 = self.client.post("/score", json={"version": "v2", "input_ids": v2_ids})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        j1, j2 = r1.get_json(), r2.get_json()

        # 回包编号空间正确：行按请求版本编号升序，编号集合为 0..V-1
        self.assertEqual([row["token_id"] for row in j1["scores"]], list(range(VOCAB_SIZE)))
        self.assertEqual([row["token_id"] for row in j2["scores"]], list(range(VOCAB_SIZE)))
        for row in j2["scores"]:
            self.assertEqual(row["token_id"], V2.from_canon_id(row["canonical_id"]))
            self.assertEqual(row["token"], CANON_TOKENS[row["canonical_id"]])

        # 输入词项一致、规范编号一致 -> 同一串词
        self.assertEqual(j1["input_tokens"], j2["input_tokens"])
        self.assertEqual(j1["canonical_input_ids"], j2["canonical_input_ids"])

        # 逐词得分必须一致（同一模型，仅编号不同）
        s1, s2 = self._scores_by_canon(j1), self._scores_by_canon(j2)
        self.assertEqual(set(s1), set(s2))
        for cid in s1:
            self.assertAlmostEqual(s1[cid], s2[cid], places=15)
        # softmax 概率和为 1
        self.assertAlmostEqual(sum(s1.values()), 1.0, places=12)

    def test_disable_rejects_new_v2_but_keeps_v1(self) -> None:
        off = self.client.post("/admin/v2", json={"enabled": False})
        self.assertEqual(off.status_code, 200)
        self.assertEqual(off.get_json()["enabled_versions"], ["v1"])

        bad = self.client.post("/score", json={"version": "v2", "input_ids": [1, 2]})
        self.assertEqual(bad.status_code, 409)
        self.assertIn("撤下", bad.get_json()["error"])

        good = self.client.post("/score", json={"version": "v1", "input_ids": [1, 2]})
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.get_json()["version"], "v1")

        # 重新启用后 v2 恢复
        self.client.post("/admin/v2", json={"enabled": True})
        ok = self.client.post("/score", json={"version": "v2", "input_ids": [1, 2]})
        self.assertEqual(ok.status_code, 200)

    def test_inflight_v2_returns_accepted_numbering_after_disable(self) -> None:
        holder: dict[str, object] = {}

        def delayed_request() -> None:
            resp = self.client.post(
                "/score",
                json={"version": "v2", "input_ids": [V2.id_for_token("the")], "delay": 1.5},
            )
            holder["status"] = resp.status_code
            holder["json"] = resp.get_json()

        t = threading.Thread(target=delayed_request)
        t.start()
        try:
            # 等待服务端受理（请求进入在途表）
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                inflight = self.client.get("/status").get_json()["inflight"]
                if inflight and inflight[0]["version"] == "v2":
                    break
                time.sleep(0.05)
            else:
                self.fail("延迟请求未出现在在途表中")

            # 受理后撤版
            off = self.client.post("/admin/v2", json={"enabled": False})
            self.assertEqual(off.get_json()["inflight_v2"], 1)

            # 撤版后新 v2 请求立即被拒
            rejected = self.client.post(
                "/score", json={"version": "v2", "input_ids": [0]}
            )
            self.assertEqual(rejected.status_code, 409)
        finally:
            t.join(timeout=10)

        self.assertFalse(t.is_alive())
        self.assertEqual(holder["status"], 200)  # 已受理请求正常回包
        body = holder["json"]
        self.assertEqual(body["version"], "v2")
        self.assertEqual(body["accepted_version_snapshot"], "v2")
        # 回包仍按受理时的 v2 编号
        self.assertEqual([r["token_id"] for r in body["scores"]], list(range(VOCAB_SIZE)))
        for row in body["scores"]:
            self.assertEqual(row["token_id"], V2.from_canon_id(row["canonical_id"]))

        self.client.post("/admin/v2", json={"enabled": True})

    def test_weight_bytes_match_arrays(self) -> None:
        info = self.client.get("/model/info").get_json()
        weights = self.client.get("/model/weights").get_json()
        expected = sum(a["bytes"] for a in weights["arrays"])
        self.assertEqual(weights["total_bytes"], expected)
        self.assertEqual(info["weight_bytes"], expected)
        self.assertGreater(expected, 0)
        names = {a["name"] for a in weights["arrays"]}
        self.assertEqual(
            names, {"token_embed", "position_embed", "w1", "b1", "w2", "b2"}
        )

    def test_input_validation(self) -> None:
        # 越界编号
        r = self.client.post("/score", json={"version": "v1", "input_ids": [VOCAB_SIZE]})
        self.assertEqual(r.status_code, 400)
        # 未知版本
        r = self.client.post("/score", json={"version": "v9", "input_ids": [1]})
        self.assertEqual(r.status_code, 400)
        # 非法延迟
        r = self.client.post(
            "/score", json={"version": "v1", "input_ids": [1], "delay": -1}
        )
        self.assertEqual(r.status_code, 400)
        # 非 JSON body
        r = self.client.post("/score", data="not-json", content_type="text/plain")
        self.assertEqual(r.status_code, 400)
        # 空前缀允许（仅 BOS）
        r = self.client.post("/score", json={"version": "v1", "input_ids": []})
        self.assertEqual(r.status_code, 200)

    def test_vocab_and_status_endpoints(self) -> None:
        vocab = self.client.get("/vocab").get_json()
        self.assertEqual(vocab["vocab_size"], VOCAB_SIZE)
        self.assertEqual(len(vocab["entries"]), VOCAB_SIZE)
        # v2 置换表与词表对象一致
        self.assertEqual(vocab["v2_permutation"], list(V2.from_canonical))

        status = self.client.get("/status").get_json()
        self.assertIn("v1", status["enabled_versions"])
        self.assertIn("v2", status["enabled_versions"])
        self.assertEqual(status["inflight"], [])


class SelectionEngineTests(unittest.TestCase):
    """选型核心逻辑（不经过 HTTP）。"""

    def setUp(self) -> None:
        self.model = TinyNumpyLM()
        self.samples = sel.parse_samples(DEFAULT_BATCH)

    def test_plan_space_and_byte_ladder(self) -> None:
        plans = sel.all_plans()
        self.assertEqual(len(plans), 16)  # 2^4
        self.assertEqual(len({p.short_mask() for p in plans}), 16)
        # 字节口径：四张矩阵按所选精度（8/2 B 每元素）+ 偏置始终 float64
        min_bytes, cheapest = sel.minimum_required_bytes(self.model)
        self.assertEqual(min_bytes, MIN_REQUIRED_BYTES)
        self.assertEqual(cheapest.short_mask(), "HHHH")
        self.assertEqual(
            sel.plan_total_bytes(self.model, sel.WeightPlan({n: "float64" for n in sel.MATRIX_NAMES})),
            ORIGINAL_TOTAL_BYTES,
        )
        # 逐数组字节与形状/dtype 一致
        breakdown = sel.plan_byte_breakdown(self.model, cheapest)
        self.assertEqual(
            sum(m["storage_bytes"] for m in breakdown["matrices"]) + breakdown["bias_bytes"],
            MIN_REQUIRED_BYTES,
        )
        for m in breakdown["matrices"]:
            self.assertEqual(m["storage_bytes"], m["elements"] * 2)
            self.assertEqual(m["storage_dtype"], "float16")
            self.assertEqual(m["compute_dtype"], "float64")

    def test_same_words_different_versions_same_canonical_sequence(self) -> None:
        for words in (["the", "cat", "sits"], ["happy", "fast", "cat"]):
            v1 = sel.Sample("v1", tuple(V1.id_for_token(w) for w in words))
            v2 = sel.Sample("v2", tuple(V2.id_for_token(w) for w in words))
            self.assertEqual(v1.canonical_sequence(), v2.canonical_sequence())
            self.assertEqual(v1.tokens(), v2.tokens())

    def test_budget_outcome_pass_over_and_infeasible(self) -> None:
        # 达标场景：9000 B + 1e-4 -> HHHF（w2 保留原精度）
        ok = sel.select_weights(self.model, self.samples, 9000, 1e-4)
        self.assertTrue(ok["feasible"])
        self.assertTrue(ok["qualified"])
        self.assertEqual(ok["budget_feasible_count"], 5)
        self.assertEqual(ok["best"]["mask"], EXPECTED_QUALIFIED_MASK_9000)
        self.assertEqual(ok["best"]["total_bytes"], 8224)
        self.assertLessEqual(ok["best"]["max_abs_diff"], 1e-4)
        # 排名满足 (偏差升序, 字节升序)
        keys = [(r["max_abs_diff"], r["total_bytes"]) for r in ok["ranking"]]
        self.assertEqual(keys, sorted(keys))

        # 超限场景：同批样例只改预算 8000 -> 最优 HHFH 仍超 1e-4
        over = sel.select_weights(self.model, self.samples, 8000, 1e-4)
        self.assertTrue(over["feasible"])
        self.assertFalse(over["qualified"])
        self.assertEqual(over["best"]["mask"], EXPECTED_OVER_MASK_8000)
        self.assertGreater(over["best"]["max_abs_diff"], 1e-4)
        self.assertFalse(over["best"]["within_tolerance"])
        # 所有候选都在预算内
        self.assertTrue(all(r["total_bytes"] <= 8000 for r in over["ranking"]))

        # 预算连最便宜组合都装不下
        none = sel.select_weights(self.model, self.samples, 100, 0.01)
        self.assertFalse(none["feasible"])
        self.assertFalse(none["qualified"])
        self.assertIsNone(none["best"])
        self.assertEqual(none["ranking"], [])
        self.assertEqual(none["minimum_required_bytes"], MIN_REQUIRED_BYTES)

        # 预算足够大时，全原精度组合与原模型逐位一致，偏差为 0
        full = sel.select_weights(self.model, self.samples, ORIGINAL_TOTAL_BYTES, 0.01)
        self.assertEqual(full["budget_feasible_count"], 16)
        self.assertEqual(full["best"]["mask"], "FFFF")
        self.assertEqual(full["best"]["max_abs_diff"], 0.0)
        self.assertTrue(full["qualified"])

    def test_worst_location_is_consistent(self) -> None:
        res = sel.select_weights(self.model, self.samples, 9000, 1e-4)
        w = res["best"]["worst"]
        version = VERSIONS[w["version"]]
        self.assertIn(w["version"], ("v1", "v2"))
        self.assertEqual(w["version_token_id"], version.from_canon_id(w["canonical_id"]))
        self.assertEqual(w["token"], CANON_TOKENS[w["canonical_id"]])
        self.assertEqual(w["input_tokens"], [version.token_for_id(i) for i in w["input_ids"]])
        self.assertAlmostEqual(w["orig_score"] + 0, w["orig_score"])  # 字段存在且为 float
        self.assertAlmostEqual(
            abs(w["orig_score"] - w["candidate_score"]), w["abs_diff"], places=15
        )
        # 全批所有位置的偏差都不应超过上报的最大值
        baseline = sel._baseline_probs(self.model, self.samples)
        plan = sel.WeightPlan(res["best"]["choices"])
        ev = sel.evaluate_plan(self.model, self.samples, baseline, plan)
        self.assertAlmostEqual(ev.max_abs_diff, w["abs_diff"], places=15)

    def test_tie_in_deviation_prefers_cheaper_plan(self) -> None:
        # 零权重模型下所有组合的概率都等于偏置 softmax，偏差全为 0：
        # 同偏差必须按字节升序，即最便宜的 HHHH 胜出。
        zero = _ZeroWeightModel()
        samples = sel.parse_samples([{"version": "v1", "input_ids": [4, 5, 6]}])
        res = sel.select_weights(zero, samples, ORIGINAL_TOTAL_BYTES, 0.01)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["best"]["mask"], "HHHH")
        self.assertEqual(res["best"]["total_bytes"], MIN_REQUIRED_BYTES)
        self.assertEqual(res["best"]["max_abs_diff"], 0.0)
        self.assertEqual(
            [r["mask"] for r in res["ranking"]],
            [p.short_mask() for p in sorted(sel.all_plans(), key=lambda p: sel.plan_total_bytes(zero, p))],
        )


class SelectionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app()
        self.client = self.app.test_client()

    def test_select_endpoint_full_flow(self) -> None:
        r = self.client.post(
            "/select-weights",
            json={"samples": DEFAULT_BATCH, "budget_bytes": 9000, "max_prob_diff": 0.0001},
        )
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        self.assertTrue(j["feasible"])
        self.assertTrue(j["qualified"])
        self.assertEqual(j["sample_count"], 8)
        self.assertEqual(len(j["best"]["matrices"]), 4)
        self.assertEqual(len(j["best"]["biases"]), 2)
        self.assertEqual(len(j["ranking"]), j["budget_feasible_count"])
        self.assertIn("worst", j["best"])

        meta = self.client.get("/selection/meta").get_json()
        self.assertEqual(len(meta["byte_ladder"]), 16)
        self.assertEqual(meta["minimum_required_bytes"], MIN_REQUIRED_BYTES)
        self.assertEqual(meta["original_total_bytes"], ORIGINAL_TOTAL_BYTES)

    def test_select_endpoint_budget_too_small(self) -> None:
        r = self.client.post(
            "/select-weights",
            json={"samples": DEFAULT_BATCH, "budget_bytes": 10, "max_prob_diff": 0.01},
        )
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        self.assertFalse(j["feasible"])
        self.assertEqual(j["minimum_required_bytes"], MIN_REQUIRED_BYTES)
        self.assertIsNotNone(j["minimum_plan"])

    def test_select_endpoint_validation(self) -> None:
        base = {"samples": DEFAULT_BATCH, "budget_bytes": 10000, "max_prob_diff": 0.01}
        bad_payloads = [
            {"samples": [], "budget_bytes": 10000, "max_prob_diff": 0.01},
            {"samples": [{"version": "v3", "input_ids": [1]}], "budget_bytes": 1, "max_prob_diff": 0.01},
            {"samples": [{"version": "v1", "input_ids": [99]}], "budget_bytes": 1, "max_prob_diff": 0.01},
            {"samples": [{"version": "v1", "input_ids": [1]}], "budget_bytes": -1, "max_prob_diff": 0.01},
            {"samples": [{"version": "v1", "input_ids": [1]}], "budget_bytes": 1.5, "max_prob_diff": 0.01},
            {"samples": [{"version": "v1", "input_ids": [1]}], "budget_bytes": 1, "max_prob_diff": 1.5},
            {"samples": "nope", "budget_bytes": 1, "max_prob_diff": 0.01},
        ]
        for payload in bad_payloads:
            r = self.client.post("/select-weights", json=payload)
            self.assertEqual(r.status_code, 400, msg=f"payload should be rejected: {payload}")
        # 非 JSON body
        r = self.client.post("/select-weights", data="x", content_type="text/plain")
        self.assertEqual(r.status_code, 400)

    def test_score_with_selected_plan_keeps_request_version_numbering(self) -> None:
        selection = self.client.post(
            "/select-weights",
            json={"samples": DEFAULT_BATCH, "budget_bytes": 9000, "max_prob_diff": 0.0001},
        ).get_json()
        plan = selection["best"]["choices"]
        self.assertEqual(selection["best"]["mask"], EXPECTED_QUALIFIED_MASK_9000)

        words = ["the", "cat", "sits"]  # 即默认批第 1/2 条，正是该组合偏差最大的前缀
        v2_ids = [V2.id_for_token(w) for w in words]
        self.assertEqual(v2_ids, [19, 1, 15])
        r = self.client.post(
            "/score", json={"version": "v2", "input_ids": v2_ids, "weight_plan": plan}
        )
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        # 回包仍是请求版本（v2）编号升序 0..19，映射与词项正确
        self.assertEqual([row["token_id"] for row in j["scores"]], list(range(VOCAB_SIZE)))
        for row in j["scores"]:
            self.assertEqual(row["token_id"], V2.from_canon_id(row["canonical_id"]))
            self.assertEqual(row["token"], CANON_TOKENS[row["canonical_id"]])
        # 回包携带所用组合与驻留字节（HHHF = 8224）
        self.assertEqual(j["weight_plan"], plan)
        self.assertEqual(j["weight_bytes"], 8224)

        # 与不带 plan 的原模型试算相比，fp16 组合确实带来数值差异（但编号口径不变）
        base = self.client.post("/score", json={"version": "v2", "input_ids": v2_ids}).get_json()
        self.assertEqual(base["weight_bytes"], ORIGINAL_TOTAL_BYTES)
        self.assertTrue(all(d == "float64" for d in base["weight_plan"].values()))
        by_canon_plan = {r["canonical_id"]: r["score"] for r in j["scores"]}
        by_canon_base = {r["canonical_id"]: r["score"] for r in base["scores"]}
        max_diff = max(abs(by_canon_plan[c] - by_canon_base[c]) for c in range(VOCAB_SIZE))
        self.assertGreater(max_diff, 0.0)
        # 同一前缀、同一计算路径：/score 的逐词最大偏差应与选型评估完全一致
        self.assertAlmostEqual(max_diff, selection["best"]["max_abs_diff"], places=12)

    def test_score_rejects_bad_weight_plan(self) -> None:
        r = self.client.post(
            "/score",
            json={"version": "v1", "input_ids": [1], "weight_plan": {"token_embed": "int8"}},
        )
        self.assertEqual(r.status_code, 400)
        r = self.client.post(
            "/score",
            json={"version": "v1", "input_ids": [1], "weight_plan": {"token_embed": "float16"}},
        )
        self.assertEqual(r.status_code, 400)  # 缺其余三张矩阵
        r = self.client.post(
            "/score",
            json={
                "version": "v1",
                "input_ids": [1],
                "weight_plan": {
                    "token_embed": "float16",
                    "position_embed": "float16",
                    "w1": "float16",
                    "w2": "float16",
                    "extra": "float64",
                },
            },
        )
        self.assertEqual(r.status_code, 400)  # 未知矩阵键


if __name__ == "__main__":
    unittest.main(verbosity=2)
