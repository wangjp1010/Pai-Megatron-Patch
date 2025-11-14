# Copyright (c) 2025 Alibaba PAI Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging

import torch
from typing import Dict
from general.m2h_synchronizer import MG2HFSynchronizer as _MG2HFSynchronizer
from general.synchronizer import ParamType

class MG2HFSynchronizer(_MG2HFSynchronizer):
    def __init__(self, load_dir, model_provider_func=None):
        super().__init__(load_dir, model_provider_func)
        self.layout = self.get_hybrid_layout()
        assert self.tp_size == 1, "Currently MCore2HF conversion for Kimi-Linear is only available with TP 1."

    def get_hybrid_layout(self) -> str:
        assert self.args.hybrid_override_pattern is not None
        return self.args.hybrid_override_pattern

    def sync_params(self, mg_model = None, hf_model = None):
        if self.args.transformer_impl != "transformer_engine":
            raise NotImplementedError("Currently only TE model is implemented.")
        
        if mg_model is None:
            mg_model = self._mgmodel
        if hf_model is None:
            hf_model = self._hfmodel

        if mg_model.pre_process:
            self.set_preprocess_state(mg_model=mg_model, hf_model=hf_model)
        
        if mg_model.post_process:
            self.set_postprocess_state(mg_model=mg_model, hf_model=hf_model, is_mamba=True)

        for mg_layer_id, global_mg_layer_id in self._build_pipeline_parallel_mapping().items():
            hf_layer_id = global_mg_layer_id
            if (
                self.tp_rank == 0 and 
                self.ep_rank == 0 and 
                self.etp_rank == 0
            ):
                logging.info(f"Converting layer {hf_layer_id}")

            layer = mg_model.decoder.layers[mg_layer_id]
            hf_layer = hf_model.model.layers[hf_layer_id]

            if self.layout[global_mg_layer_id] == 'M':
                # Linear attention layer (KDA)
                self.set_kda_layer_state(layer.mixer, hf_layer.self_attn)
                self.copy(layer.mixer.in_proj.layer_norm_weight, hf_layer.input_layernorm.weight)
            elif self.layout[global_mg_layer_id] == '-':
                # MoE layer
                self.set_moe_layer_state(layer.mlp, hf_layer.block_sparse_moe)
                self.copy(layer.pre_mlp_layernorm.weight, hf_layer.post_attention_layernorm.weight)
            elif self.layout[global_mg_layer_id] == '*':
                # Full attention layer (MLA)
                self.set_mla_layer_state(layer.self_attention, hf_layer.self_attn)
                self.copy(layer.self_attention.linear_qgkv.layer_norm_weight, hf_layer.input_layernorm.weight)
            else:
                raise ValueError(f"Unrecognized layer type {self.layout[global_mg_layer_id]} in {self.layout}")

    def set_kda_layer_state(self, mixer, hf_mixer):
        """Set Kimi Delta Attention (KDA) layer parameters for MCore2HF conversion."""
        # KDA: qkv projections with convolution
        Nk, Nv, Dk, Dv = (
            hf_mixer.num_heads,
            hf_mixer.num_heads,
            hf_mixer.head_k_dim,
            hf_mixer.head_dim
        )
        
        # Extract and reorganize QKV projections from Megatron format
        split_size_list = [
            Dv * Nv // self.tp_size, 
            Dv * Nv // self.tp_size, 
            Dk * Nk // self.tp_size, 
            Dk * Nk // self.tp_size
        ]
        z, v, k, q = torch.split(
            mixer.in_proj.weight,
            split_size_list,
            dim=0
        )
        
        # Reorganize for HuggingFace format
        q_proj_weight = q.reshape(Nk // self.tp_size, Dk, -1)
        k_proj_weight = k.reshape(Nk // self.tp_size, Dk, -1)
        v_proj_weight = v.reshape(Nk // self.tp_size, Dv, -1)
        
        self.copy(q_proj_weight, hf_mixer.q_proj.weight, param_type=ParamType.QKV_W)
        self.copy(k_proj_weight, hf_mixer.k_proj.weight, param_type=ParamType.QKV_W)
        self.copy(v_proj_weight, hf_mixer.v_proj.weight, param_type=ParamType.QKV_W)

        # Copy convolution weights
        self.copy(mixer.conv1d_q.weight, hf_mixer.q_conv1d.weight, param_type=ParamType.UNIQUE)
        self.copy(mixer.conv1d_k.weight, hf_mixer.k_conv1d.weight, param_type=ParamType.UNIQUE)
        self.copy(mixer.conv1d_v.weight, hf_mixer.v_conv1d.weight, param_type=ParamType.UNIQUE)
        
        # Copy delta attention parameters
        self.copy(mixer.A_log, hf_mixer.A_log, param_type=ParamType.COLUMN)
        self.copy(mixer.dt_bias, hf_mixer.dt_bias, param_type=ParamType.COLUMN)
        
        # Copy gate projections
        self.copy(mixer.f_a_proj.weight, hf_mixer.f_a_proj.weight, param_type=ParamType.COLUMN)
        self.copy(mixer.f_b_proj.weight, hf_mixer.f_b_proj.weight, param_type=ParamType.COLUMN)
        self.copy(mixer.g_a_proj.weight, hf_mixer.g_a_proj.weight, param_type=ParamType.COLUMN)
        self.copy(mixer.g_b_proj.weight, hf_mixer.g_b_proj.weight, param_type=ParamType.COLUMN)
        self.copy(mixer.b_proj.weight, hf_mixer.b_proj.weight, param_type=ParamType.COLUMN)
        
        # Copy output projection
        self.copy(mixer.out_proj.weight, hf_mixer.o_proj.weight, param_type=ParamType.ROW)
        self.copy(mixer.o_norm.weight, hf_mixer.o_norm.weight, param_type=ParamType.UNIQUE)

    def set_mla_layer_state(self, attn, hf_attn):
        """Set Multi-Latent Attention (MLA) layer parameters for MCore2HF conversion."""
        # MLA: compressed attention with low-rank projections
        num_heads = self.args.num_attention_heads
        num_key_value_heads = self.args.num_key_value_heads
        
        # Copy q_proj directly
        self.copy(attn.linear_q.weight, hf_attn.q_proj.weight, param_type=ParamType.COLUMN)
        
        # Copy kv compression projections
        self.copy(attn.kv_a_proj.weight, hf_attn.kv_a_proj_with_mqa.weight, param_type=ParamType.COLUMN)
        self.copy(attn.kv_a_layernorm.weight, hf_attn.kv_a_layernorm.weight, param_type=ParamType.UNIQUE)
        self.copy(attn.kv_b_proj.weight, hf_attn.kv_b_proj.weight, param_type=ParamType.COLUMN)
        
        # Copy output projection
        self.copy(attn.linear_proj.weight, hf_attn.o_proj.weight, param_type=ParamType.ROW)

    def _build_pipeline_parallel_mapping(self) -> Dict[int, int]:
        remained_num_layers = self.args.num_layers
        remained_stages = self.pp_size
        pp_layers_per_stage = [remained_num_layers // remained_stages] * remained_stages

        pp_mapping = {
            i: v for i, v in enumerate(
                range(
                    sum(pp_layers_per_stage[:self.pp_rank]), 
                    sum(pp_layers_per_stage[:self.pp_rank + 1])
                )
            )
        }
        return pp_mapping