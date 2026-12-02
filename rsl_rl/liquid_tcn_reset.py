"""Batched reset prefill for the frozen exported liquid TCN.

Equivalent to R-1 calls to CachedInference.step with constant reset motion,
including the initial zero-padding transients. Only backbone features are
needed: attention fusion and output heads do not feed any persistent cache.
The bundle and its weights remain unmodified. No physics samples are invented
for the separate real-step warmup counter.
"""
import torch
from torch.nn import functional as F


class BatchedLiquidReset:
    @torch.inference_mode()
    def __init__(self, cache, bank, chunk_size=64):
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError('Reset chunk_size must be a positive integer')
        self.cache = cache
        self.signature = cache._model_signature()
        if cache.model.training or any(p.requires_grad for p in cache.model.parameters()):
            raise ValueError('Batched liquid reset requires a frozen evaluation model')
        self.bank = bank.detach().clone()
        self.embedding, self.modulation = cache.model.encode_properties(
            cache.norm.normalize('properties', self.bank))
        self.history = cache.model.config.receptive_field - 1
        if self.history < 1:
            raise ValueError('Expected a temporal liquid model')
        self.chunk_size = min(chunk_size, cache.environments)
        # Reuse input/projection staging; convolution intermediates are bounded
        # by chunk_size, not total environment count. No temporary cache object.
        self.input = bank.new_empty(self.chunk_size, cache.inputs.shape[1])
        self.features = bank.new_empty(self.chunk_size, cache.model.config.channels, self.history)
        self.positions = {}
        for ring, dim in [(r, 2) for r in cache.caches] + [(r, 1) for r in cache.histories if r is not None]:
            length = ring.shape[dim]
            if length > self.history:
                raise ValueError('Unsupported ring longer than reset prehistory')
            if length not in self.positions:
                slots = torch.arange(length, device=bank.device)
                # Row is the next write cursor modulo ring length; columns are
                # physical ring slots. Values index chronological prehistory.
                self.positions[length] = (slots[None, :]-slots[:, None]) % length + self.history-length
        cache._properties = bank.new_zeros(cache.environments, bank.shape[1])
        if self.modulation is not None:
            cache.modulation = bank.new_zeros(cache.environments, *self.modulation.shape[1:])
            cache._film = tuple((bank.new_ones(cache.environments, cache.model.config.channels, 1),
                                 bank.new_zeros(cache.environments, cache.model.config.channels, 1))
                                for _ in cache.model.blocks)
        cache._ready = True

    def _write_ring(self, ring, features, rows, dim):
        length = ring.shape[dim]
        positions = self.positions[length][self.cache.cursor % length]
        ring[rows] = features.index_select(dim, positions)

    @torch.inference_mode()
    def reset(self, rows, property_indices, motion):
        cache = self.cache
        if (cache.model.training or cache._model_signature() != self.signature
                or not cache._ready):
            raise RuntimeError('Frozen TCN changed/invalidated; rebuild BatchedLiquidReset')
        if motion.shape != (len(rows), 15) or property_indices.shape != (len(rows),):
            raise ValueError('Reset rows, properties and motion must be aligned')
        if not len(rows):
            return
        finite = torch.isfinite(motion).all()
        if motion.is_cuda:
            torch._assert_async(finite, 'Nonfinite reset motion')
        elif not finite:
            raise ValueError('Nonfinite reset motion')
        for start in range(0, len(rows), self.chunk_size):
            ids = rows[start:start+self.chunk_size]
            properties = property_indices[start:start+self.chunk_size]
            n = len(ids)
            inputs = self.input[:n]
            torch.sub(motion[start:start+n], cache.motion_mean, out=inputs[:, :15])
            inputs[:, :15].div_(cache.motion_std)
            inputs[:, 15:].copy_(self.embedding[properties])
            cache.inputs[ids, 15:] = inputs[:, 15:]
            cache._properties[ids] = self.bank[properties]
            modulation = self.modulation[properties] if self.modulation is not None else None
            if modulation is not None:
                cache.modulation[ids] = modulation
            x = self.features[:n]
            x.copy_(cache.model.projection(inputs[..., None]).expand(-1, -1, self.history))
            for i, block in enumerate(cache.model.blocks):
                self._write_ring(cache.caches[2*i], x, ids, 2)
                a = F.silu(block.a(x))
                self._write_ring(cache.caches[2*i+1], a, ids, 2)
                x = x + F.silu(block.b(a))
                if modulation is not None:
                    scale = 1+modulation[:, i, 0, :, None]
                    shift = modulation[:, i, 1, :, None]
                    cache._film[i][0][ids] = scale
                    cache._film[i][1][ids] = shift
                    x = scale*x + shift
                if cache.histories and cache.histories[i] is not None:
                    self._write_ring(cache.histories[i], x.transpose(1, 2), ids, 1)
            cache.age[ids] = self.history
        # Shared cursor and all non-reset rows remain unchanged. The next step
        # consumes exactly the first real motion sample, as in the reference.
