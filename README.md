# Heroic

Heroic is a fork of [p-e-w/heretic](https://github.com/p-e-w/heretic).

This README is a placeholder. For the documentation of the original project, see [README.upstream.md](README.upstream.md).


## Looped models

Some models (e.g. Inkling 2) run a range of their decoder layers several times
per forward pass, with one set of weights. Heretic edits such a projection once
and fits it on the inputs and outputs of all passes. ARA matches nearest
neighbors on the concatenated outputs of the passes of each prompt.


## Experimental features

The following features are opt-in and under evaluation.

### Streaming ARA

Set `streaming = true` in `[modifier.ARA]` to fit each projection using inputs
that include earlier edits, refreshing MLP inputs after attention edits. Heretic
replays each edited layer over the full prompt sequence, keeping one sequence
boundary per batch on CPU. This uses additional computation and CPU memory.
The default is `streaming = false`. Streaming requires dense, batch-first
projections and does not support token-routed experts or layers offloaded to
disk. Looped models (e.g. Inkling 2), whose decoder layers run more than once
per forward pass, cannot be replayed one layer at a time. For them, Heretic
collects each projection's inputs with a native forward pass over all prompts
that stops after the projection's last call. This needs more computation.


### Backward restoration

After saving a merged ARA checkpoint, use
`heretic.modifiers.backward_restoration.BackwardRestoration` to fit its features
toward the original model on harmless prompts while retaining the edited model's
behavior on a separate set of prompts (e.g. harmful). Set `model` to the edited checkpoint and
`modifier.BackwardRestoration.original_model` to the original. Both modes keep
teacher targets fixed: `streaming = false` fits frozen student inputs, while
`true` refreshes them after each edit. Restoration requires matching vocabularies
and dense projection layouts. Set `scorer.KLDivergence.reference_model` to the
original checkpoint for evaluation. See
[`config.restoration.toml`](config.restoration.toml) for a complete example.
