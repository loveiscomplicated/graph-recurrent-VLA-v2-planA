"""Portable Torch implementation of the recurrent Mamba controller."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BlockState = tuple[Tensor, Tensor]
RecurrentState = tuple[BlockState, ...]


class MambaBlock(nn.Module):
    """Reference Mamba block with causal convolution and selective SSM."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        inner_width = expand * d_model
        self.inner_width = inner_width
        self.state_width = d_state
        self.convolution_width = d_conv
        self.time_rank = math.ceil(d_model / 16)
        self.norm = nn.LayerNorm(d_model)
        self.input_projection = nn.Linear(d_model, 2 * inner_width)
        self.convolution = nn.Conv1d(
            inner_width, inner_width, d_conv, groups=inner_width
        )
        self.state_projection = nn.Linear(
            inner_width, self.time_rank + 2 * d_state, bias=False
        )
        self.time_projection = nn.Linear(self.time_rank, inner_width)
        state_indices = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(
            inner_width, 1
        )
        self.log_transition = nn.Parameter(torch.log(state_indices))
        self.skip = nn.Parameter(torch.ones(inner_width))
        self.output_projection = nn.Linear(inner_width, d_model)

    def forward(self, values: torch.Tensor, state: BlockState | None = None) -> tuple[Tensor, BlockState]:
        batch_size, length, _ = values.shape
        projected = self.input_projection(self.norm(values))
        input_values, gate = projected.chunk(2, dim=-1)
        input_values = input_values.transpose(1, 2)
        if state is None:
            convolution_buffer = input_values.new_zeros(
                batch_size, self.inner_width, self.convolution_width - 1
            )
            recurrent_state = input_values.new_zeros(
                batch_size, self.inner_width, self.state_width
            )
        else:
            convolution_buffer, recurrent_state = state
        convolution_sequence = torch.cat((convolution_buffer, input_values), dim=-1)
        input_values = F.silu(self.convolution(convolution_sequence)).transpose(1, 2)
        time_step, input_state, output_state = self.state_projection(input_values).split(
            (self.time_rank, self.state_width, self.state_width), dim=-1
        )
        time_step = F.softplus(self.time_projection(time_step))
        transition = -self.log_transition.exp()
        outputs = []
        for timestep in range(length):
            discrete_transition = torch.exp(
                time_step[:, timestep, :, None] * transition
            )
            recurrent_state = (
                discrete_transition * recurrent_state
                + time_step[:, timestep, :, None]
                * input_state[:, timestep, None, :]
                * input_values[:, timestep, :, None]
            )
            outputs.append(
                (recurrent_state * output_state[:, timestep, None, :]).sum(dim=-1)
            )
        output = (torch.stack(outputs, dim=1) + input_values * self.skip) * F.silu(gate)
        next_state = (
            convolution_sequence[..., length:],
            recurrent_state,
        )
        return values + self.output_projection(output), next_state


class MambaController(nn.Module):
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            MambaBlock(d_model, d_state, d_conv, expand) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, values: Tensor, state: RecurrentState | None = None
    ) -> tuple[Tensor, RecurrentState]:
        next_state = []
        for index, block in enumerate(self.blocks):
            values, block_state = block(values, None if state is None else state[index])
            next_state.append(block_state)
        return self.norm(values), tuple(next_state)
