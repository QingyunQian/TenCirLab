# 0016. Use site tensors as the public open-boundary MPS representation

Date: 2026-12-09. Status: accepted in this change.

## Context

The thermal purification and computational-basis samplers already exchange site tensors. Brickwork truncation needs equal-sized matrices for batched SVDs, and per-shot local-basis readout needs fixed shapes to scan sites. Exposing either packed layout makes callers reconstruct the physical boundaries before using TensorCircuit.

## Decision

Exchange an open-boundary MPS as a tuple of JAX arrays in left-to-right order, each shaped `(left_bond, physical_dimension, right_bond)`. The outer bonds have dimension one. Components document any required normalization or gauge. Sequential sampling takes a normalized MPS canonical at site zero. The tensors from `tuple(circuit.get_tensors())` satisfy the shape convention. Pack and unpack inside the components that need fixed-shape batches.

## Alternatives and consequences

A single padded array also gives static shapes, but exposes unused entries at the physical boundaries and forces padding even when a downstream algorithm supports different bond dimensions. A `tc.MPSCircuit` or a `tc.tnalg` state would couple the interface to one preparation or evolution API. Ordinary site tensors can feed either an upstream circuit or a JAX kernel. Existing specialized uses of `tc.tnalg` can convert their states at the caller boundary. An MPO carries operator input and output indices and keeps its own interface.
