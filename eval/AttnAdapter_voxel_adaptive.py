import math
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional, Tuple
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, repeat_kv, apply_rotary_pos_emb

# Global variables for ACD method
NOISY_ATTENTION_CACHE = {}
NOISY_KV_CACHE = {}
USE_ACD = False
IS_NOISY_INFERENCE = False
CD_ALPHA = 0.15
CURRENT_STEP = 0
ACD_METHOD = "voxel_adaptive"  # New voxel-based adaptive method

class AttnAdapter(LlamaAttention):

    def __init__(self, config: LlamaConfig, enh_para: float, sup_para: float, layer_idx: int = 0):
        super().__init__(config)
        self.enh_para = enh_para
        self.sup_para = sup_para
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        global NOISY_ATTENTION_CACHE, NOISY_KV_CACHE, USE_ACD, IS_NOISY_INFERENCE, CURRENT_STEP
        
        bsz, q_len, _ = hidden_states.size()

        if self.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.pretraining_tp
            query_slices = self.q_proj.weight.split((self.num_heads * self.head_dim) // self.pretraining_tp, dim=0)
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        # Voxel-based Adaptive ACD method
        if USE_ACD:
            if IS_NOISY_INFERENCE:
                # Store noisy attention weights and key-value states
                NOISY_ATTENTION_CACHE[self.layer_idx] = attn_weights.clone().detach()
                NOISY_KV_CACHE[self.layer_idx] = {
                    'key_states': key_states.clone().detach(),
                    'value_states': value_states.clone().detach()
                }
            else:
                # Clean inference: apply voxel-based adaptive ACD
                if self.layer_idx in NOISY_ATTENTION_CACHE and self.layer_idx in NOISY_KV_CACHE:
                    if CURRENT_STEP == 0:
                        cached_attn = NOISY_ATTENTION_CACHE[self.layer_idx]
                        if attn_weights.shape == cached_attn.shape:
                            attn_weights = self._apply_voxel_adaptive_acd(attn_weights, cached_attn)
                    else:
                        # Compute updated noisy attention for subsequent steps
                        noisy_attn_weights = self._compute_extended_noisy_attention(
                            query_states, key_states, value_states)
                        if noisy_attn_weights is not None:
                            attn_weights = self._apply_voxel_adaptive_acd(attn_weights, noisy_attn_weights)

        # Apply attention mask before softmax
        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask

        # Apply softmax
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
    def _apply_voxel_adaptive_acd2(self, clean_attn, noisy_attn):
        """
        Apply voxel-based adaptive ACD method with different preprocessing strategies:
        - Different methods preprocess clean/noisy attention differently
        - Then apply voxel-wise adaptive subtraction:
        * If clean_attention - noisy_attention > 0 at a position: alpha = 0 (no subtraction)
        * If clean_attention - noisy_attention <= 0 at a position: alpha = CD_ALPHA
        
        This preserves positions where clean attention is naturally higher than noisy attention,
        and only applies contrastive distillation where noise might be beneficial.
        """
        global CD_ALPHA, ACD_METHOD
        
        # Step 1: Preprocess clean and noisy attention based on method
        if ACD_METHOD == "adaptive":
            # Method 1: Adaptive scaling based on magnitude statistics (preprocessing)
            clean_mean = torch.mean(clean_attn, dim=-1, keepdim=True)
            clean_std = torch.std(clean_attn, dim=-1, keepdim=True)
            noisy_mean = torch.mean(noisy_attn, dim=-1, keepdim=True)
            noisy_std = torch.std(noisy_attn, dim=-1, keepdim=True)
            
            # Normalize both to have similar scales
            clean_processed = (clean_attn - clean_mean) / (clean_std + 1e-8)
            noisy_processed = (noisy_attn - noisy_mean) / (noisy_std + 1e-8)
            
            # Store normalization parameters for denormalization later
            norm_mean = clean_mean
            norm_std = clean_std
            
        elif ACD_METHOD == "temperature_scaled":
            # Method 2: Temperature-scaled preprocessing
            temperature = 0.5  # Lower temperature for sharper distributions
            clean_processed = clean_attn / temperature
            noisy_processed = noisy_attn / temperature
            
            # Store temperature for scaling back later
            scale_factor = temperature
            
        else:  # "logit_subtract" or "voxel_adaptive" or default
            # Method 3: No preprocessing, use original values
            clean_processed = clean_attn
            noisy_processed = noisy_attn
        
        # Step 2: Compute the difference between preprocessed clean and noisy attention
        attn_diff = clean_processed - noisy_processed  # Shape: [bsz, num_heads, q_len, kv_seq_len]
        
        # Step 3: Create adaptive alpha mask based on voxel-wise differences
        # Where attn_diff > 0: alpha = 0 (clean attention is already higher)
        # Where attn_diff <= 0: alpha = CD_ALPHA (apply subtraction)
        adaptive_alpha = torch.where(
            attn_diff > 0,
            torch.zeros_like(attn_diff),  # alpha = 0
            torch.full_like(attn_diff, CD_ALPHA)  # alpha = CD_ALPHA
        )
        
        # Step 4: Apply voxel-wise adaptive contrastive distillation on preprocessed values
        result_processed = clean_processed - adaptive_alpha * noisy_processed
        
        # Step 5: Post-process (denormalize/descale) based on method
        if ACD_METHOD == "adaptive":
            # Denormalize back to original scale
            result_attn = result_processed * norm_std + norm_mean
            
        elif ACD_METHOD == "temperature_scaled":
            # Scale back from temperature
            result_attn = result_processed * scale_factor
            
        else:  # "logit_subtract" or "voxel_adaptive" or default
            # No post-processing needed
            result_attn = result_processed
        
        return result_attn
    def _apply_voxel_adaptive_acd(self, clean_attn, noisy_attn):
        """
        Apply voxel-based adaptive ACD method:
        - If clean_attention - noisy_attention > 0 at a position: alpha = 0 (no subtraction)
        - If clean_attention - noisy_attention <= 0 at a position: alpha = CD_ALPHA (original subtraction)
        
        This preserves positions where clean attention is naturally higher than noisy attention,
        and only applies contrastive distillation where noise might be beneficial.
        """
        global CD_ALPHA
        
        # Compute the difference between clean and noisy attention
        attn_diff = clean_attn - noisy_attn  # Shape: [bsz, num_heads, q_len, kv_seq_len]
        
        # Create adaptive alpha mask based on voxel-wise differences
        # Where attn_diff > 0: alpha = 0 (clean attention is already higher)
        # Where attn_diff <= 0: alpha = CD_ALPHA (apply original subtraction)
        adaptive_alpha = torch.where(
            attn_diff > 0,
            torch.zeros_like(attn_diff),  # alpha = 0
            #torch.full_like(attn_diff, -CD_ALPHA),  # alpha = -CD_ALPHA to enhance positive differences     
            torch.full_like(attn_diff, CD_ALPHA)  # alpha = CD_ALPHA
        )
        
        # Apply voxel-wise adaptive contrastive distillation
        result_attn = clean_attn - adaptive_alpha * noisy_attn
        
        return result_attn

    def _apply_traditional_acd(self, clean_attn, noisy_attn):
        """Traditional ACD methods for comparison"""
        global ACD_METHOD, CD_ALPHA
        
        if ACD_METHOD == "logit_subtract":
            # Method 1: Direct subtraction (original)
            return clean_attn - CD_ALPHA * noisy_attn
            
        elif ACD_METHOD == "adaptive":
            # Method 2: Adaptive scaling based on magnitude statistics
            clean_mean = torch.mean(clean_attn, dim=-1, keepdim=True)
            clean_std = torch.std(clean_attn, dim=-1, keepdim=True)
            noisy_mean = torch.mean(noisy_attn, dim=-1, keepdim=True)
            noisy_std = torch.std(noisy_attn, dim=-1, keepdim=True)
            
            # Normalize both to have similar scales
            clean_normalized = (clean_attn - clean_mean) / (clean_std + 1e-8)
            noisy_normalized = (noisy_attn - noisy_mean) / (noisy_std + 1e-8)
            
            # Apply contrast and denormalize
            contrast_normalized = clean_normalized - CD_ALPHA * noisy_normalized
            result = contrast_normalized * clean_std + clean_mean
            
            return result
            
        elif ACD_METHOD == "temperature_scaled":
            # Method 3: Temperature-scaled contrast
            temperature = 0.5  # Lower temperature for sharper distributions
            clean_scaled = clean_attn / temperature
            noisy_scaled = noisy_attn / temperature
            
            # Apply contrast with temperature scaling
            contrast_scaled = clean_scaled - CD_ALPHA * noisy_scaled
            return contrast_scaled * temperature
            
        else:
            # Fallback to direct subtraction
            return clean_attn - CD_ALPHA * noisy_attn

    def _compute_extended_noisy_attention(self, query_states, key_states, value_states):
        """Compute noisy attention with extended key-value states"""
        try:
            cached_kv = NOISY_KV_CACHE[self.layer_idx]
            cached_key_states = cached_kv['key_states']
            cached_value_states = cached_kv['value_states']
            
            current_kv_len = key_states.shape[-2]
            cached_kv_len = cached_key_states.shape[-2]
            
            if current_kv_len > cached_kv_len:
                # Extend cached key-value with current tokens
                extended_key = torch.cat([
                    cached_key_states,
                    key_states[:, :, cached_kv_len:, :]
                ], dim=2)
            else:
                # Truncate cached key-value to current length
                extended_key = cached_key_states[:, :, :current_kv_len, :]
            
            # Ensure correct dimensions after repeat_kv
            extended_key = repeat_kv(extended_key, self.num_key_value_groups)
            
            # Compute noisy attention
            noisy_attn_weights = torch.matmul(query_states, extended_key.transpose(2, 3)) / math.sqrt(self.head_dim)
            
            return noisy_attn_weights
            
        except Exception as e:
            # Fallback: return None if computation fails
            print(f"Warning: Failed to compute extended noisy attention for layer {self.layer_idx}: {e}")
            return None

    def get_attention_statistics(self, clean_attn, noisy_attn):
        """Get statistics about attention differences for analysis"""
        attn_diff = clean_attn - noisy_attn
        
        stats = {
            'total_positions': attn_diff.numel(),
            'positive_diff_positions': (attn_diff > 0).sum().item(),
            'negative_diff_positions': (attn_diff <= 0).sum().item(),
            'positive_ratio': (attn_diff > 0).float().mean().item(),
            'mean_positive_diff': attn_diff[attn_diff > 0].mean().item() if (attn_diff > 0).any() else 0.0,
            'mean_negative_diff': attn_diff[attn_diff <= 0].mean().item() if (attn_diff <= 0).any() else 0.0,
            'std_diff': attn_diff.std().item(),
            'layer_idx': self.layer_idx
        }
        
        return stats

# Helper functions
def set_acd_mode(use_acd: bool):
    global USE_ACD
    USE_ACD = use_acd

def set_noisy_inference_mode(is_noisy: bool):
    global IS_NOISY_INFERENCE
    IS_NOISY_INFERENCE = is_noisy

def set_cd_alpha(alpha: float):
    global CD_ALPHA
    CD_ALPHA = alpha

def set_acd_method(method: str):
    """
    Set ACD method:
    - 'voxel_adaptive': Voxel-based adaptive alpha (new method)
    - 'logit_subtract': Direct subtraction
    - 'adaptive': Adaptive normalization-based contrast
    - 'temperature_scaled': Temperature-scaled contrast
    """
    global ACD_METHOD
    valid_methods = ["voxel_adaptive", "logit_subtract", "adaptive", "temperature_scaled"]
    if method in valid_methods:
        ACD_METHOD = method
        print(f"ACD method set to: {method}")
    else:
        raise ValueError(f"Invalid ACD method '{method}'. Choose from: {valid_methods}")

def get_acd_method():
    """Get current ACD method"""
    global ACD_METHOD
    return ACD_METHOD

def clear_noisy_cache():
    global NOISY_ATTENTION_CACHE, NOISY_KV_CACHE
    NOISY_ATTENTION_CACHE.clear()
    NOISY_KV_CACHE.clear()

def increment_step():
    global CURRENT_STEP
    CURRENT_STEP += 1

def reset_step():
    global CURRENT_STEP
    CURRENT_STEP = 0

def get_cache_stats():
    """Get statistics about cached attention for debugging"""
    global NOISY_ATTENTION_CACHE, NOISY_KV_CACHE
    stats = {
        'num_cached_layers': len(NOISY_ATTENTION_CACHE),
        'cache_shapes': {}
    }
    
    for layer_idx in NOISY_ATTENTION_CACHE:
        attn_shape = NOISY_ATTENTION_CACHE[layer_idx].shape
        kv_shapes = {
            'key': NOISY_KV_CACHE[layer_idx]['key_states'].shape,
            'value': NOISY_KV_CACHE[layer_idx]['value_states'].shape
        }
        stats['cache_shapes'][layer_idx] = {
            'attention': attn_shape,
            'kv': kv_shapes
        }
    
    return stats

def get_attention_analysis():
    """Get detailed analysis of attention patterns across layers"""
    global NOISY_ATTENTION_CACHE
    analysis = {
        'layer_stats': {},
        'global_stats': {
            'total_layers': len(NOISY_ATTENTION_CACHE),
            'avg_attention_magnitude': 0.0,
            'attention_variance': 0.0
        }
    }
    
    if not NOISY_ATTENTION_CACHE:
        return analysis
    
    all_attentions = []
    for layer_idx, attn in NOISY_ATTENTION_CACHE.items():
        layer_stats = {
            'shape': list(attn.shape),
            'mean': attn.mean().item(),
            'std': attn.std().item(),
            'min': attn.min().item(),
            'max': attn.max().item()
        }
        analysis['layer_stats'][layer_idx] = layer_stats
        all_attentions.append(attn.flatten())
    
    if all_attentions:
        all_attn_tensor = torch.cat(all_attentions)
        analysis['global_stats']['avg_attention_magnitude'] = all_attn_tensor.mean().item()
        analysis['global_stats']['attention_variance'] = all_attn_tensor.var().item()
    
    return analysis
