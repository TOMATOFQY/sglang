import types
import unittest

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.srt.models.deepseek_v2 import MoEGate
from sglang.srt.utils import use_intel_amx_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-b-test-cpu")


@unittest.skipUnless(
    torch.cpu._is_amx_tile_supported(), "Intel AMX is required for this test"
)
class TestMoEGateRouterFP32(unittest.TestCase):
    hidden_size = 32
    num_experts = 64

    def _make_gate(self, weight: torch.Tensor) -> MoEGate:
        config = types.SimpleNamespace(
            n_routed_experts=self.num_experts,
            hidden_size=self.hidden_size,
            topk_method="greedy",
        )
        gate = MoEGate(config, quant_config=None)
        self.assertTrue(hasattr(gate, "quant_method"))
        gate.weight = torch.nn.Parameter(weight, requires_grad=False)
        return gate

    def _near_tie_inputs(self, dtype: torch.dtype):
        hidden_states = torch.ones((5, self.hidden_size), dtype=torch.bfloat16)
        weight = -torch.ones(
            (self.num_experts, self.hidden_size), dtype=dtype
        )
        weight[:2].fill_(1)
        # The expert-1 score is larger in FP32 accumulation, while both scores
        # round to the same BF16 value at this magnitude.
        weight[1, 0] = torch.nextafter(
            torch.tensor(1.0, dtype=dtype), torch.tensor(2.0, dtype=dtype)
        )
        return hidden_states, weight

    def test_bf16_weight_full_pack_lifecycle_returns_fp32_logits(self):
        hidden_states, weight = self._near_tie_inputs(torch.bfloat16)
        raw_weight = weight.clone()
        gate = self._make_gate(weight)

        gate.quant_method.process_weights_after_loading(gate)

        self.assertTrue(use_intel_amx_backend(gate))
        self.assertEqual(gate.weight.dtype, torch.bfloat16)
        self.assertFalse(torch.equal(gate.weight, raw_weight))
        logits = gate(hidden_states)
        expected = F.linear(hidden_states.float(), raw_weight.float(), None)

        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.equal(logits.argmax(dim=-1), expected.argmax(dim=-1)))
        # This guards the regression: storing the same accumulators as BF16
        # destroys the near tie and routes every token to expert 0.
        self.assertTrue(
            torch.equal(
                expected.bfloat16().argmax(dim=-1),
                torch.zeros(hidden_states.shape[0], dtype=torch.int64),
            )
        )
        self.assertTrue(
            torch.equal(
                logits.argmax(dim=-1),
                torch.ones(hidden_states.shape[0], dtype=torch.int64),
            )
        )

        topk_weights, topk_ids = torch.ops.sgl_kernel.grouped_topk_cpu(
            hidden_states,
            logits,
            1,
            True,
            8,
            1,
            0,
            None,
            None,
        )
        self.assertEqual(topk_weights.dtype, torch.float32)
        self.assertEqual(topk_ids.dtype, torch.int32)
        self.assertTrue(
            torch.equal(
                topk_ids,
                torch.ones((hidden_states.shape[0], 1), dtype=torch.int32),
            )
        )
        torch.testing.assert_close(topk_weights, torch.ones_like(topk_weights))

    def test_fp32_weight_stays_unpacked_and_uses_fp32_fallback(self):
        hidden_states, weight = self._near_tie_inputs(torch.float32)
        raw_weight = weight.clone()
        gate = self._make_gate(weight)

        gate.quant_method.process_weights_after_loading(gate)

        self.assertFalse(use_intel_amx_backend(gate))
        self.assertEqual(gate.weight.dtype, torch.float32)
        torch.testing.assert_close(gate.weight, raw_weight, rtol=0, atol=0)
        logits = gate(hidden_states)
        expected = F.linear(hidden_states.float(), raw_weight, None)

        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
