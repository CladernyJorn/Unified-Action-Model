import math
from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN
import math

import numpy as np
from .modeling_utils import get_1d_sincos_pos_embed_from_grid

class ActionFlowSampler():
    """Sample and normalize flow-matching timesteps for UAM action prediction."""

    def __init__(self, action_flow_sampling):
        self.action_flow_sampling = action_flow_sampling
        assert self.action_flow_sampling in ["randn", "beta", "uniform"]
        if self.action_flow_sampling == "randn":
            pass
        elif self.action_flow_sampling == "beta":
            self.flow_alpha=1.5
            self.flow_beta=1
            self.flow_sig_min=0.001
            self.flow_t_max=1-self.flow_sig_min
            self.flow_beta_dist=torch.distributions.Beta(self.flow_alpha, self.flow_beta)
        elif self.action_flow_sampling == "uniform":
            pass

    def sample_fm_time(self, bsz=1, noise=True) -> torch.LongTensor:
        if noise:
            if self.action_flow_sampling == "uniform":  # uniform between 0 and 1
                """https://github.com/gle-bellier/flow-matching/blob/main/Flow_Matching.ipynb"""
                eps = 1e-5
                t = (torch.rand(1) + torch.arange(bsz) / bsz) % (1 - eps)
            elif self.action_flow_sampling == "beta":
                z = self.flow_beta_dist.sample((bsz,))
                t = self.flow_t_max * z + self.flow_sig_min
            elif self.action_flow_sampling == "randn":
                t = torch.randn(bsz)
        else:
            if self.action_flow_sampling == "randn":  # uniform between 0 and 1
                t=float('-inf')
            elif self.action_flow_sampling in ["beta", "uniform"]:
                t=0.0
        return t

    def process_timestep(self, timestep: torch.LongTensor, timestep_shift: float = 1.0) -> torch.LongTensor:
        """
        post process timestep to [0, 1], apply timestepshift or other tricks
        """
        if self.action_flow_sampling == "randn":
            timestep = torch.sigmoid(timestep)
            timestep = timestep_shift * timestep/(1+(timestep_shift-1)*timestep)
        elif self.action_flow_sampling in ["beta", "uniform"]:
            pass
        return timestep

class Qwen2ActionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, config.action_intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, config.action_intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.action_intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))

class PositionEmbedding1D(nn.Module):
    def __init__(self, max_num_patch_per_side, hidden_size):
        super().__init__()
        self.max_num_patch_per_side = max_num_patch_per_side
        self.hidden_size = hidden_size
        self.pos_embed = nn.Parameter(
            torch.zeros(max_num_patch_per_side, hidden_size), 
            requires_grad=False
        )
        self._init_weights()

    def _init_weights(self):
        pos_embed = get_1d_sincos_pos_embed(self.hidden_size, self.max_num_patch_per_side)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, position_ids):
        return self.pos_embed[position_ids]

def get_1d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    grid_h = np.arange(grid_size, dtype=np.float32)
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid_h)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed

import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F

def manual_attn_varlen(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    causal=False,
    softmax_scale=None,
):
    """
    Manual flash-attention-compatible varlen attention with optional weights for visualization.

    Args:
        q: [total_q_tokens, num_heads, head_dim]
        k: [total_k_tokens, num_kv_heads, head_dim]
        v: [total_k_tokens, num_kv_heads, head_dim]
        cu_seqlens_q: [batch_size + 1]
        cu_seqlens_k: [batch_size + 1]
        max_seqlen_q: int (unused in manual impl, but kept for signature match)
        max_seqlen_k: int (unused in manual impl, but kept for signature match)
        causal: bool
        softmax_scale: float (optional)
    Returns:
        output: [total_q_tokens, num_heads, head_dim]
        attn_weights_list: List of attention weights per sample (for visualization/debugging)
    """
    total_q_tokens, num_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape

    batch_size = len(cu_seqlens_q) - 1

    output = torch.zeros_like(q)

    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    attn_weights_list = []

    for i in range(batch_size):

        start_q, end_q = cu_seqlens_q[i], cu_seqlens_q[i + 1]
        start_k, end_k = cu_seqlens_k[i], cu_seqlens_k[i + 1]

        q_i = q[start_q:end_q]
        k_i = k[start_k:end_k]
        v_i = v[start_k:end_k]
        curr_seq_len_q = end_q - start_q
        curr_seq_len_k = end_k - start_k

        if num_kv_heads != num_heads:
            num_rep = num_heads // num_kv_heads
            k_i = k_i[:, :, None, :].expand(
                curr_seq_len_k, num_kv_heads, num_rep, head_dim
            )
            v_i = v_i[:, :, None, :].expand(
                curr_seq_len_k, num_kv_heads, num_rep, head_dim
            )
            k_i = k_i.reshape(curr_seq_len_k, num_heads, head_dim)
            v_i = v_i.reshape(curr_seq_len_k, num_heads, head_dim)

        q_i = q_i.permute(1, 0, 2).unsqueeze(0)  # [1, H, L_q, D]
        k_i = k_i.permute(1, 0, 2).unsqueeze(0)  # [1, H, L_k, D]
        v_i = v_i.permute(1, 0, 2).unsqueeze(0)  # [1, H, L_k, D]

        attn_scores = torch.matmul(q_i, k_i.transpose(-2, -1)) * softmax_scale

        if causal:

            mask = torch.ones(
                curr_seq_len_q, curr_seq_len_k, device=q.device, dtype=torch.bool
            )
            mask = torch.tril(mask, diagonal=curr_seq_len_k - curr_seq_len_q)
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)

        attn_weights_list.append(attn_weights.squeeze(0))

        output_i = torch.matmul(attn_weights, v_i)

        output_i = output_i.squeeze(0).permute(1, 0, 2)
        output[start_q:end_q] = output_i
    return output, attn_weights_list
