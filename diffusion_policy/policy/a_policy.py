from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import math
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers import DDIMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.model.vision.vision_tactile_encoder import VisionTactileEncoder
from diffusion_policy.common.pytorch_util import dict_apply
from x2robot_dataset.common.data_utils import decode_text
class DiffusionUnetImagePolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDIMScheduler,
            obs_encoder: VisionTactileEncoder,
            lm_encoder: nn.Module = None,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            input_pertub=0.1,
            num_attention_heads=8,
            attention_dropout=0.1,
            mask_type=None,
            mask_keys=None,
            # parameters passed to step
            **kwargs):
        super().__init__()

        # parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        action_horizon = shape_meta['action']['horizon']
        # n_obs_steps = shape_meta['obs']['agent_pos']['horizon']
        # get feature dim
        self.rgb_keys = set()
        self.lowdim_keys = set()
        self.tactile_keys = set()
        self.force_keys = set()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                self.rgb_keys.add(key)
            elif type == 'low_dim':
                self.lowdim_keys.add(key)
            elif type == 'tactile':
                self.tactile_keys.add(key)
            elif type == 'force':
                self.force_keys = [key]
        # obs_feature_dim = obs_encoder.output_shape()[0]
        obs_feature_dim_dict = obs_encoder.output_shape()
        # print(f'obs_feature_dim:{obs_feature_dim}')
        # self.norm_ignore_keys = self.rgb_keys
        self.norm_ignore_keys = self.rgb_keys.union(self.tactile_keys).union(self.force_keys)
        # if lm_encoder is not None, check instruction 
        # if lm_encoder is not None:
        #     lm_feature_dim = lm_encoder.output_shape()[0]
        #     obs_feature_dim += lm_feature_dim
        #     print(f'after add: obs_feature_dim:{obs_feature_dim}, lm_feature_dim:{lm_feature_dim}')
        # self.use_tactile = len(self.tactile_keys) > 0
        self.use_force = len(self.force_keys) > 0
        # if self.use_tactile:
        #     # 添加触觉编码器
        #     self.tactile_encoder = nn.Sequential(
        #         # 左右夹爪各60维,共120维
        #         nn.Linear(120, 128),
        #         nn.LayerNorm(128),
        #         nn.ReLU(),
        #         nn.Linear(128, 64),
        #         nn.LayerNorm(64),
        #         nn.ReLU(),
        #         nn.Linear(64, 32)  # 压缩到64维用于融合
        #     ) 
        #     obs_feature_dim += 32
        #     print(f'after add tactile encoder: obs_feature_dim:{obs_feature_dim}, tactile_feature_dim:{32}')
        # self.mask_type = mask_type
        # self.mask_keys = mask_keys
        # if mask_type == 'mask_only' and mask_keys and len(mask_keys) > 0:
        #     before_dim = obs_feature_dim
        #     obs_feature_dim += obs_encoder.output_img_instruct_shape()[0] * len(mask_keys) 
        #     print(f'after add: obs_feature_dim:{obs_feature_dim}, before_dim:{before_dim}')

        # create diffusion model
        assert obs_as_global_cond, 'assert obs_as_global_cond'

        input_dim = action_dim
        # global_cond_dim = obs_feature_dim * n_obs_steps
        # global_cond_dim = obs_feature_dim
        global_cond_dim = obs_feature_dim_dict['global_cond_dim']

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )
        

        self.obs_encoder = obs_encoder
        # self.lm_encoder = lm_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()

        self.obs_feature_dim_dict = obs_feature_dim_dict
        self.num_attention_heads = num_attention_heads
        cross_attention_dim = obs_feature_dim_dict["rgb_features"][-1] # 2048
        assert cross_attention_dim % num_attention_heads == 0, \
            f"cross_attention_dim {cross_attention_dim} must be divisible by num_attention_heads {num_attention_heads}"
        
        self.cross_attention_dim = cross_attention_dim
        self.head_dim = cross_attention_dim // num_attention_heads
        self.global_cond_dim = global_cond_dim

        self.action_dim = action_dim
        self.action_horizon = action_horizon # used for training

        self.obs_as_global_cond = obs_as_global_cond
        self.input_pertub = input_pertub
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(cross_attention_dim, cross_attention_dim)
        self.k_proj = nn.Linear(cross_attention_dim, cross_attention_dim)
        self.v_proj = nn.Linear(cross_attention_dim, cross_attention_dim)
        
        # Output projection
        self.out_proj = nn.Linear(cross_attention_dim, cross_attention_dim)
        
        # Dropout
        self.attention_dropout = nn.Dropout(attention_dropout)
        
        # Force threshold for confidence
        self.force_threshold = 1e-3

        self.align_mlp = nn.Linear(
            self.global_cond_dim + self.obs_feature_dim_dict['lowdim_features'][-2] * self.obs_feature_dim_dict['lowdim_features'][-1],
            self.global_cond_dim
        )

        # self.obs_feature_dim = obs_feature_dim
        # self.action_dim = action_dim
        # self.action_horizon = action_horizon # used for training

        # # self.n_obs_steps = n_obs_steps
        # self.obs_as_global_cond = obs_as_global_cond
        # self.input_pertub = input_pertub
        # self.kwargs = kwargs

        # if num_inference_steps is None:
        #     num_inference_steps = noise_scheduler.config.num_train_timesteps
        # self.num_inference_steps = num_inference_steps

    def register_visual_instruct(self, visual_instructor):
        self.visual_instructor = visual_instructor

    def _confidence_cross_attention(self, nobs_features_dict):
        """
        Cross attention mechanism where RGB features query both RGB and tactile features.
        Tactile attention weights are modulated by force-based confidence.
        
        Args:
            nobs_features_dict: Dictionary containing:
                - rgb_features: (B, T, Nr, D) e.g., (B, 1, 3, 2048)
                - tactile_features: (B, T, Nt, D) e.g., (B, 1, 2, 2048)
                - force: (B, T, 6)
        
        Returns:
            global_features: (B, T, Nr, D) - Same size as rgb_features
        """
        rgb_features = nobs_features_dict['rgb_features']  # (B, T, Nr, D)
        tactile_features = nobs_features_dict['tactile_features']  # (B, T, Nt, D)
        force = nobs_features_dict['force']  # (B, T, 6)
        
        B, T, Nr, D = rgb_features.shape
        _, _, Nt, _ = tactile_features.shape
        
        # Process each timestep
        output_features = []
        
        # TODO: This part is silly, actually we can process all timesteps at once
        # but i'm to tired to do it now.
        for t in range(T):
            # Extract features for current timestep
            rgb_t = rgb_features[:, t]  # (B, Nr, D)
            tactile_t = tactile_features[:, t]  # (B, Nt, D)
            force_t = force[:, t]  # (B, 6)
            
            # Calculate force-based confidence for tactile features
            force_norm = torch.norm(force_t, p=2, dim=-1, keepdim=True)  # (B, 1)
            is_contact = (force_norm > self.force_threshold).float()  # (B, 1)
            
            # Concatenate RGB and tactile features for keys and values
            combined_features = torch.cat([rgb_t, tactile_t], dim=1)  # (B, Nr+Nt, D)
            
            # Multi-head cross attention
            global_t = self._multi_head_cross_attention( # (B, Nr, D)
                query=rgb_t,  # (B, Nr, D)
                key_value=combined_features,   # combined_features,  # (B, Nr+Nt, D)
                confidence=is_contact,  # (B, 1)
                num_rgb=Nr,
                num_tactile=Nt
            )

            combined_features = rgb_t + global_t

            
            output_features.append(combined_features.unsqueeze(1))  # Add time dimension back
        
        # Concatenate along time dimension
        global_features = torch.cat(output_features, dim=1)  # (B, T, Nr, D)
        global_features = global_features.reshape(B, -1)  # Ensure shape is correct
        global_features = self.align_mlp(
            torch.cat([global_features, nobs_features_dict['lowdim_features'].reshape(B, -1)], dim=-1)
        )  # (B, T, D)
        
        return global_features

    def _multi_head_cross_attention(self, query, key_value, confidence, num_rgb, num_tactile):
        """
        Multi-head cross attention with confidence modulation for tactile features.
        
        Args:
            query: (B, Nr, D) - RGB features as queries
            key_value: (B, Nr+Nt, D) - Combined RGB and tactile features
            confidence: (B, 1) - Force-based confidence score
            num_rgb: Number of RGB features
            num_tactile: Number of tactile features
        
        Returns:
            output: (B, Nr, D) - Attended features, same size as query
        """
        B, N_q, D = query.shape
        N_kv = key_value.shape[1]
        
        # Linear projections
        Q = self.q_proj(query)  # (B, Nr, D)
        K = self.k_proj(key_value)  # (B, Nr+Nt, D)
        V = self.v_proj(key_value)  # (B, Nr+Nt, D)
        
        # Reshape for multi-head attention
        Q = Q.view(B, N_q, self.num_attention_heads, self.head_dim).transpose(1, 2)  # (B, H, Nr, D/H)
        K = K.view(B, N_kv, self.num_attention_heads, self.head_dim).transpose(1, 2)  # (B, H, Nr+Nt, D/H)
        V = V.view(B, N_kv, self.num_attention_heads, self.head_dim).transpose(1, 2)  # (B, H, Nr+Nt, D/H)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, Nr, Nr+Nt)
        
        # Apply confidence modulation to tactile attention weights
        # Create confidence mask: 1.0 for RGB, confidence value for tactile
        confidence_mask = torch.ones(B, 1, 1, N_kv).to(scores.device)  # (B, 1, 1, Nr+Nt)
        confidence_mask[:, :, :, num_rgb:] = confidence.unsqueeze(1).unsqueeze(1)  # Apply confidence to tactile part
        
        # Apply confidence mask to scores before softmax
        scores = scores * confidence_mask
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)  # (B, H, Nr, Nr+Nt)
        
        # Apply dropout
        attention_weights = self.attention_dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)  # (B, H, Nr, D/H)
        
        # Reshape and combine heads
        attended = attended.transpose(1, 2).contiguous().view(B, N_q, D)  # (B, Nr, D)
        
        # Output projection
        output = self.out_proj(attended)  # (B, Nr, D)
        
        return output

    def get_attention_weights(self, nobs_features_dict):
        """
        Get attention weights for visualization purposes.
        Returns the attention weights from RGB features to all features.
        """
        raise NotImplementedError("This method is not implemented yet.")
        rgb_features = nobs_features_dict['rgb_features']  # (B, T, Nr, D)
        tactile_features = nobs_features_dict['tactile_features']  # (B, T, Nt, D)
        force = nobs_features_dict['force']  # (B, T, 6)
        
        B, T, Nr, D = rgb_features.shape
        _, _, Nt, _ = tactile_features.shape
        
        all_weights = []
        
        for t in range(T):
            rgb_t = rgb_features[:, t]  # (B, Nr, D)
            tactile_t = tactile_features[:, t]  # (B, Nt, D)
            force_t = force[:, t]  # (B, 6)
            
            # Calculate confidence
            force_norm = torch.norm(force_t, p=2, dim=-1, keepdim=True)  # (B, 1)
            is_contact = (force_norm > self.force_threshold).float()  # (B, 1)
            
            # Concatenate features
            combined_features = torch.cat([rgb_t, tactile_t], dim=1)  # (B, Nr+Nt, D)
            
            # Get Q and K
            Q = self.q_proj(rgb_t)  # (B, Nr, D)
            K = self.k_proj(combined_features)  # (B, Nr+Nt, D)
            
            # Reshape for multi-head
            Q = Q.view(B, Nr, self.num_attention_heads, self.head_dim).transpose(1, 2)
            K = K.view(B, Nr + Nt, self.num_attention_heads, self.head_dim).transpose(1, 2)
            
            # Compute scores
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # Apply confidence mask
            confidence_mask = torch.ones(B, 1, 1, Nr + Nt).to(scores.device)
            confidence_mask[:, :, :, Nr:] = is_contact.unsqueeze(1).unsqueeze(1)
            scores = scores * confidence_mask
            
            # Get attention weights
            weights = F.softmax(scores, dim=-1)  # (B, H, Nr, Nr+Nt)
            
            all_weights.append(weights)
        
        return all_weights

    # ========= inference  ============
    def conditional_sample(self, 
            condition_data,
            condition_mask,
            local_cond=None,
            global_cond=None,
            generator=None,
            prev_action_chunk=None,
            # keyword arguments to scheduler.step
            **kwargs
        ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory

    def predict_action(self, batch) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        instructions: language instruction
        img_instructions: image instruction
        """

        # if in trainning mode and self has visual_instructor, use it to modify input observation
        # we do not modify input observation in inference time because the modification will be done outside the model
        if torch.is_grad_enabled() and hasattr(self, 'visual_instructor'):
            batch = self.visual_instructor.modify_obs(batch)

        assert 'valid_mask' not in batch
        # Relative Action does not need agent_pos
        if 'agent_pos' in self.lowdim_keys:
            nobs = self.normalizer.normalize(batch['obs'], ignore_keys=self.norm_ignore_keys)
        else:
            if 'agent_pos' in batch['obs']:
                batch['obs'].pop('agent_pos')
            nobs = self.normalizer.normalize(batch['obs'], ignore_keys=self.norm_ignore_keys)

        # nobs = self.normalizer.normalize(batch['obs'])
        # nobs = batch['obs']
        B = nobs['face_view'].shape[0]
        T = self.action_horizon
        Da = self.action_dim
        # Do = self.obs_feature_dim

        # 简化instruction处理 - 现在直接是字符串列表
        # instructions = batch.get('instruction', None)
        
        global_cond = None
        # B,T,C,H,W - 不再需要ignore instruction
        this_nobs = nobs
        # batched_static_text = None
        # batched_dynamic_text = None
        # if 'static_text' in batch and 'dynamic_text' in batch:
        #     batched_static_text = batch['static_text']
        #     batched_dynamic_text = batch['dynamic_text']        
        # build input
        device = self.device
        dtype = self.dtype
        # condition through global feature
        # nobs_features = self.obs_encoder(this_nobs, batched_static_text, batched_dynamic_text)
        nobs_features_dict = self.obs_encoder(this_nobs)
        # if self.mask_type == 'mask_only' and self.mask_keys and len(self.mask_keys) > 0:
        #     for mask_key in self.mask_keys:
        #         img_instruction = batch[mask_key]
        #         img_instruct_features = self.obs_encoder.forward_img_instruction(img_instruction)
        #         nobs_features = torch.concat([nobs_features, img_instruct_features], dim=-1)
        # if self.lm_encoder is not None and instructions is not None:
        #     this_instruct = instructions
        #     nlm_features = self.lm_encoder(this_instruct)
        #     nobs_features = torch.concat([nobs_features, nlm_features], dim=-1)
        # if self.use_tactile:
        #     tactile_data = batch['tactile']
        #     tactile_data_normalized = self.normalizer['tactile'].normalize(tactile_data)
        #     # First encode the tactile data
        #     tactile_data_features = self.tactile_encoder(tactile_data_normalized)  # [B, T, 32]
        #     # Average pool over the time dimension
        #     tactile_data_features = torch.mean(tactile_data_features, dim=1)  # [B, 32]
        #     nobs_features = torch.concat([nobs_features, tactile_data_features], dim=-1)
        
        # # reshape back to B, Do
        # global_cond = nobs_features.reshape(B, -1)
        # # empty data for action
        # cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        # cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        global_cond = self._confidence_cross_attention(nobs_features_dict) # (B, T, Nr, D)
        global_cond = global_cond.reshape(global_cond.shape[0], -1)

        cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data, 
            condition_mask=cond_mask,
            local_cond=None,
            global_cond=global_cond,
            **self.kwargs)
        
        # unnormalize prediction
        assert nsample.shape == (B, T, Da)
        action_pred = self.normalizer['action'].unnormalize(nsample)
        
        result = {
            'action': action_pred,
            'action_pred': action_pred
        }
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def train_step_forward(self, batch):
        # if self has visual_instructor, use it to modify input observation
        if hasattr(self, 'visual_instructor'):
            batch = self.visual_instructor.modify_obs(batch)

        # normalize input
        assert 'valid_mask' not in batch
        # Relative Action does not need agent_pos
        if 'agent_pos' in self.lowdim_keys:
            nobs = self.normalizer.normalize(batch['obs'], ignore_keys=self.norm_ignore_keys)
        else:
            if 'agent_pos' in batch['obs']:
                batch['obs'].pop('agent_pos')
            nobs = self.normalizer.normalize(batch['obs'], ignore_keys=self.norm_ignore_keys)
                    
        # nobs = self.normalizer.normalize(batch['obs'])
        # DEBUG: Print shapes before normalization
        assert batch['action'].shape[-1] == self.action_dim, f"action.shape: {batch['action'].shape}, action_dim: {self.action_dim}"
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        # 简化instruction处理 - 现在直接是字符串列表
        # instructions = batch.get('instruction', None)
        
        batch_size = nactions.shape[0]
        global_cond = None
        trajectory = nactions
        # B,T,C,H,W - 不再需要ignore instruction
        this_nobs = nobs
        # batched_static_text = None
        # batched_dynamic_text = None
        # if 'static_text' in batch and 'dynamic_text' in batch:
        #     batched_static_text = batch['static_text']
        #     batched_dynamic_text = batch['dynamic_text']
        # nobs_features = self.obs_encoder(this_nobs, batched_static_text, batched_dynamic_text)
        nobs_features_dict = self.obs_encoder(this_nobs)
        # if self.lm_encoder is not None:
        #     # this_instruct = self.lm_encoder(instructions).squeeze(1).repeat([1, To, 1]).reshape(batch_size*To, -1)
        #     nlm_features = self.lm_encoder(instructions)
        #     # print(f'nobs_features shape: {nobs_features.shape}, nlm_features: {nlm_features.shape}')
        #     nobs_features = torch.concat([nobs_features, nlm_features], dim=-1)
        # if self.use_tactile:
        #     tactile_data = batch['tactile']
        #     tactile_data_normalized = self.normalizer['tactile'].normalize(tactile_data)
        #     # First encode the tactile data
        #     tactile_data_features = self.tactile_encoder(tactile_data_normalized)  # [B, T, 32]
        #     # Average pool over the time dimension
        #     tactile_data_features = torch.mean(tactile_data_features, dim=1)  # [B, 32]
        #     nobs_features = torch.concat([nobs_features, tactile_data_features], dim=-1)

        # if self.mask_type == 'mask_only' and self.mask_keys and len(self.mask_keys) > 0:
        #     for mask_key in self.mask_keys:
        #         img_instruction = batch[mask_key]
        #         img_instruct_features = self.obs_encoder.forward_img_instruction(img_instruction)
        #         nobs_features = torch.concat([nobs_features, img_instruct_features], dim=-1)
        # print(f'nobs_features.shape: {nobs_features.shape}')
        # reshape back to B, Do
        # global_cond = nobs_features.reshape(batch_size, -1)
        global_cond = self._confidence_cross_attention(nobs_features_dict) # (B, T, Nr, D)
        global_cond = global_cond.reshape(global_cond.shape[0], -1)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        # input perturbation by adding additonal noise to alleviate exposure bias
        # reference: https://github.com/forever208/DDPM-IP
        noise_new = noise + self.input_pertub * torch.randn(trajectory.shape, device=trajectory.device)

        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (nactions.shape[0],), device=trajectory.device
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise_new, timesteps)
        
        # Predict the noise residual
        pred = self.model(
            noisy_trajectory,
            timesteps, 
            local_cond=None,
            global_cond=global_cond
        )

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        return pred, target

    def forward(self, batch, predict=False):
        if predict:
            return self.predict_action(batch)
        else:
            return self.train_step_forward(batch)

