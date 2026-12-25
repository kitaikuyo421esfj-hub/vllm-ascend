# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check eager prefill plan dependencies without an NPU runtime."""

import ast
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock


class TestPrefillPlan(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_c8_mxfp.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_start_prefill_plan")
        self.main = Mock()
        self.side = Mock()
        self.npu = NS(current_stream=lambda: self.main, Stream=Mock(return_value=self.side), stream=nullcontext)
        env = dict(torch=NS(npu=self.npu), QFA_MASK_MODE_CAUSAL=1, QFA_LAYOUT_TND="TND")
        exec(compile("from __future__ import annotations\n" + ast.unparse(fn), str(path), "exec"), env)
        self.start = env["_start_prefill_plan"]
        self.meta = NS(query_start_loc_gpu=object(), seq_lens_gpu=object())
        self.lengths = (Mock(), Mock())
        self.backend = NS(
            num_heads=16,
            num_kv_heads=1,
            vllm_config=NS(model_config=NS(enforce_eager=True)),
            _qfa_step_cache=Mock(return_value={}),
            _qfa_step_lengths=Mock(return_value=self.lengths),
            _get_qfa_metadata=Mock(),
        )

    def test_uses_query_maximum_and_orders_buffers(self):
        self.assertIs(self.start(self.backend, self.meta, 20480, 4096), self.side)
        self.side.wait_stream.assert_called_once_with(self.main)
        for length in self.lengths:
            length.record_stream.assert_called_once_with(self.side)
        self.backend._get_qfa_metadata.assert_called_once_with(
            self.meta,
            cu_seqlens_q=self.lengths[0],
            seqused_kv=self.lengths[1],
            max_seqlen_q=4096,
            mask_mode=1,
            layout_q_descale="TND",
        )
        self.backend._get_qfa_metadata.return_value.record_stream.assert_called_once_with(self.main)
        self.backend._qfa_step_cache.return_value["lengths"] = self.lengths
        self.assertIsNone(self.start(self.backend, self.meta, 20480, 4096))
        self.backend._get_qfa_metadata.assert_called_once()

    def test_graph_small_and_missing_lengths_do_not_launch(self):
        self.assertIsNone(self.start(self.backend, self.meta, 1023, 1023))
        self.backend.vllm_config.model_config.enforce_eager = False
        self.assertIsNone(self.start(self.backend, self.meta, 2048, 2048))
        self.backend.vllm_config.model_config.enforce_eager = True
        self.meta.seq_lens_gpu = None
        self.assertIsNone(self.start(self.backend, self.meta, 2048, 2048))
        self.npu.Stream.assert_not_called()


if __name__ == "__main__":
    unittest.main()
