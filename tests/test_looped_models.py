# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import unittest
from typing import cast
from unittest.mock import patch

import torch
from model_fixtures import PROMPTS, TinyModel
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import nn
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from heretic.model import unwrap_gated_projection
from heretic.modifier import Context
from heretic.modifiers.ara import ARA, Parameters, Settings
from heretic.modifiers.backward_restoration import (
    BackwardRestoration,
    collect_frozen_projection_io,
)
from heretic.modifiers.backward_restoration import Parameters as RestorationParameters
from heretic.modifiers.backward_restoration import Settings as RestorationSettings
from heretic.streaming import ForwardStream, LayerStream, open_stream


class _TwiceDecoderLayer(LlamaDecoderLayer):
    """Runs the same weights twice, like the looped layers of Inkling 2."""

    def forward(self, hidden_states, *args, **kwargs):
        hidden_states = super().forward(hidden_states, *args, **kwargs)
        return super().forward(hidden_states, *args, **kwargs)


class LoopedTinyModel(TinyModel):
    """TinyModel whose middle decoder layer runs twice per forward pass."""

    def __init__(self):
        super().__init__()
        self.get_layers()[1].__class__ = _TwiceDecoderLayer


class _GatedOutputProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 4, bias=False)
        self.linear = nn.Linear(4, 4, bias=False)


class LoopedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gated_output_projection_is_unwrapped(self):
        gated = _GatedOutputProjection()
        self.assertIs(unwrap_gated_projection(gated), gated.linear)
        linear = nn.Linear(4, 4)
        self.assertIs(unwrap_gated_projection(linear), linear)
        wrapped = Linear(linear, "default", LoraConfig(), r=2, lora_alpha=2)
        self.assertIs(unwrap_gated_projection(wrapped), wrapped)

    def test_module_io_stacks_passes_of_looped_layers(self):
        model = LoopedTinyModel()
        module_io = model.get_module_io_batched(PROMPTS)
        for layer_index, layer_io in enumerate(module_io):
            for component, modules in layer_io.items():
                inputs, outputs = modules[0]
                if layer_index == 1:
                    self.assertEqual(inputs.shape[:2], (len(PROMPTS), 2))
                    self.assertEqual(outputs.shape[:2], (len(PROMPTS), 2))
                    # The second pass sees the output of the first one.
                    self.assertFalse(torch.equal(inputs[:, 0], inputs[:, 1]))
                else:
                    self.assertEqual(inputs.dim(), 2, (layer_index, component))
                    self.assertEqual(outputs.dim(), 2, (layer_index, component))

    def test_open_stream_uses_forward_stream_only_for_looped_models(self):
        model = TinyModel()
        model.apply_lora(2)
        self.assertIsInstance(open_stream(model, PROMPTS), LayerStream)
        looped = LoopedTinyModel()
        looped.apply_lora(2)
        self.assertIsInstance(open_stream(looped, PROMPTS), ForwardStream)

    def test_forward_stream_matches_native_forward_after_each_edit(self):
        for looped in (False, True):
            with self.subTest(looped=looped):
                model = LoopedTinyModel() if looped else TinyModel()
                model.apply_lora(2)
                stream = ForwardStream(model, PROMPTS)
                for layer_index in range(len(model.get_layers())):
                    for component, modules in model.get_layer_modules(
                        layer_index
                    ).items():
                        module = cast(Linear, modules[0])
                        expected = model.get_module_io_batched(PROMPTS)[layer_index][
                            component
                        ][0]
                        # The second collection stops after the counted calls.
                        for _ in range(2):
                            actual = stream.collect(module)
                            for a, e in zip(actual, expected):
                                torch.testing.assert_close(a, e, atol=0, rtol=0)
                        with torch.no_grad():
                            cast(torch.Tensor, module.lora_A["default"].weight).fill_(
                                0.1
                            )
                            cast(torch.Tensor, module.lora_B["default"].weight).fill_(
                                0.3
                            )
                    stream.advance()
                self.assertTrue(
                    all(not m._forward_hooks for m in model.model.modules())
                )

    def test_forward_stream_removes_hooks_on_failure(self):
        model = LoopedTinyModel()
        stream = ForwardStream(model, PROMPTS)
        module = model.get_layer_modules(1)["attn.o_proj"][0]
        with patch.object(
            model, "_generate_inputs", side_effect=RuntimeError("native failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "native failed"):
                stream.collect(module)
        self.assertFalse(module._forward_hooks)

    def test_ara_on_looped_model_in_both_modes(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                model = LoopedTinyModel()
                ctx = Context(model.settings, model)
                modifier = ARA(
                    heretic_settings=model.settings,
                    settings=Settings(
                        streaming=streaming,
                        lora_rank=2,
                        n_optimization_steps=1,
                        max_iter=3,
                    ),
                )
                with patch.object(
                    ctx, "load_prompts", side_effect=[PROMPTS[:2], PROMPTS[2:]]
                ):
                    modifier.init(ctx)
                parameters = Parameters(0, 3, 0.5, 0.1, 0.2, 1)
                baseline = copy.deepcopy(model.model.state_dict())
                modifier.modify_model(ctx, parameters)
                first = copy.deepcopy(model.model.state_dict())
                looped_lora = [
                    key
                    for key in first
                    if "layers.1." in key and "lora_B" in key and "o_proj" in key
                ]
                self.assertTrue(looped_lora)
                self.assertTrue(
                    any(not torch.equal(first[k], baseline[k]) for k in looped_lora)
                )
                modifier.reset_model(ctx)
                torch.manual_seed(999)
                modifier.modify_model(ctx, parameters)
                for key, value in first.items():
                    torch.testing.assert_close(
                        model.model.state_dict()[key], value, atol=0, rtol=0
                    )
                self.assertTrue(all(p.grad is None for p in model.model.parameters()))

    def test_restoration_on_looped_model_in_both_modes(self):
        teacher = LoopedTinyModel()
        targets = collect_frozen_projection_io(teacher, PROMPTS)
        self.assertEqual(targets[(1, "attn.o_proj", 0)][1].dim(), 3)
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                model = LoopedTinyModel()
                # Perturb the student so that restoration has something to fit.
                with torch.no_grad():
                    for layer_index in range(len(model.get_layers())):
                        for modules in model.get_layer_modules(layer_index).values():
                            cast(nn.Linear, modules[0]).weight.mul_(1.1)
                ctx = Context(model.settings, model)
                modifier = BackwardRestoration(
                    heretic_settings=model.settings,
                    settings=RestorationSettings(
                        original_model="original",
                        streaming=streaming,
                        lora_rank=2,
                        n_optimization_steps=1,
                        max_iter=3,
                    ),
                )
                original_outputs = {key: pair[1] for key, pair in targets.items()}
                with (
                    patch.object(
                        ctx, "load_prompts", side_effect=[PROMPTS[:2], PROMPTS[2:]]
                    ),
                    patch.object(
                        modifier,
                        "_collect_original_outputs",
                        return_value={
                            key: value[:2] for key, value in original_outputs.items()
                        },
                    ),
                ):
                    modifier.init(ctx)
                modifier.modify_model(ctx, RestorationParameters(0, 3, 1.0))
                state = model.model.state_dict()
                self.assertTrue(
                    any(
                        "layers.1." in key
                        and "lora_B" in key
                        and state[key].abs().sum() > 0
                        for key in state
                    )
                )


if __name__ == "__main__":
    unittest.main()
