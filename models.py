import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from momentfm import MOMENTPipeline
from MoRF import MoRF
import loralib as lora
# from mona import Mona

# ==========================================
# 修正：LPT (Late Prompt Tuning) 核心模块
# 严格区分实例无关(NPG)与实例相关(APPG/MPPG)
# ==========================================
class PromptGenerator(nn.Module):
    """
    统一的 Prompt Generator，支持 NPG(实例无关), APPG(平均池化), MPPG(最大池化)
    """
    def __init__(self, d_model, prompt_len=5, bottleneck_dim=16, pool_type='mean', activation_type='relu'):
        super(PromptGenerator, self).__init__()
        self.prompt_len = prompt_len
        self.d_model = d_model
        self.pool_type = pool_type 
        
        if self.pool_type == 'naive':
            self.fixed_prompt = nn.Parameter(torch.zeros(1, prompt_len, d_model))
            nn.init.uniform_(self.fixed_prompt, -0.01, 0.01)
            
        elif self.pool_type in ['mean', 'max']:
            self.down_proj = nn.Linear(d_model, bottleneck_dim)
            
            if activation_type.lower() == 'relu':
                self.activation = nn.ReLU()
            elif activation_type.lower() == 'gelu':
                self.activation = nn.GELU()
            elif activation_type.lower() == 'silu':
                self.activation = nn.SiLU()
            elif activation_type.lower() == 'tanh':
                self.activation = nn.Tanh()
            elif activation_type.lower() == 'leaky_relu':
                self.activation = nn.LeakyReLU()
            else:
                raise ValueError("不支持的激活函数类型。请选择 'relu', 'gelu', 'silu', 'tanh', 或 'leaky_relu'")
                
            self.up_proj = nn.Linear(bottleneck_dim, d_model * prompt_len)
        else:
            raise ValueError("pool_type 必须是 'mean', 'max' 或 'naive'")

    def forward(self, x):
        batch_size = x.size(0)
        
        if self.pool_type == 'naive':
            prompt = self.fixed_prompt.expand(batch_size, -1, -1)
            return prompt
            
        if self.pool_type == 'mean':
            pooled = torch.mean(x, dim=1)  
        elif self.pool_type == 'max':
            pooled = torch.max(x, dim=1)[0] 

        h = self.activation(self.down_proj(pooled))
        prompt = self.up_proj(h)
        prompt = prompt.view(batch_size, self.prompt_len, self.d_model)
        return prompt
    

class FourBranchGatedMSPPG(nn.Module):
    """
    优化版：四分支多尺度门控池化提示生成器 (4-Branch Gated MS-PPG)
    """
    def __init__(self, d_model, prompt_len=5, bottleneck_dim=16, reduction=4):
        super(FourBranchGatedMSPPG, self).__init__()
        self.prompt_len = prompt_len
        self.d_model = d_model
        
        self.conv_3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv_5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.conv_7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        
        self.local_act = nn.GELU()
        
        gate_hidden_dim = max(d_model // reduction, 16)
        self.gating_network = nn.Sequential(
            nn.Linear(d_model, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 4 * d_model)
        )
        
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck_dim, d_model)
        self.pooling = nn.AdaptiveAvgPool1d(prompt_len)

    def forward(self, x):
        B, N, D = x.shape
        x_t = x.transpose(1, 2)
        
        x_0 = x_t               
        x_3 = self.local_act(self.conv_3(x_t))  
        x_5 = self.local_act(self.conv_5(x_t))  
        x_7 = self.local_act(self.conv_7(x_t))  
        
        context = F.adaptive_avg_pool1d(x_t, 1).squeeze(-1) 
        gate_weights = self.gating_network(context) 
        gate_weights = gate_weights.view(B, 4, D, 1) 
        
        gate_weights = F.softmax(gate_weights, dim=1) 
        
        x_fused = (x_0 * gate_weights[:, 0] + 
                   x_3 * gate_weights[:, 1] + 
                   x_5 * gate_weights[:, 2] + 
                   x_7 * gate_weights[:, 3])
        
        p_hat = self.down_proj(x_fused.transpose(1, 2)) 
        p_hat = p_hat.transpose(1, 2) 
        p_hat = self.pooling(p_hat) 
        p_hat = self.activation(p_hat).transpose(1, 2) 
        prompt = self.up_proj(p_hat)                   
        
        return prompt


class EnhancedFourBranchGatedMSPPG(nn.Module):
    """
    终极强化版：融合了 LayerNorm、Avg+Max 门控、Channel Mixing
    """
    def __init__(self, d_model, prompt_len=5, bottleneck_dim=16, reduction=4):
        super(EnhancedFourBranchGatedMSPPG, self).__init__()
        self.prompt_len = prompt_len
        self.d_model = d_model
        
        self.conv_3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv_5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.conv_7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.local_act = nn.GELU()
        
        gate_hidden_dim = max(d_model // reduction, 16)
        self.gating_network = nn.Sequential(
            nn.Linear(d_model, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 4 * d_model)
        )
        
        self.channel_mixing = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU()
        )
        
        self.norm_fused = nn.LayerNorm(d_model)
        self.norm_prompt = nn.LayerNorm(d_model)

        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck_dim, d_model)
        self.pooling = nn.AdaptiveAvgPool1d(prompt_len)

    def forward(self, x):
        B, N, D = x.shape
        x_t = x.transpose(1, 2) 
        
        x_0 = x_t               
        x_3 = self.local_act(self.conv_3(x_t))  
        x_5 = self.local_act(self.conv_5(x_t))  
        x_7 = self.local_act(self.conv_7(x_t))  
        
        context_avg = F.adaptive_avg_pool1d(x_t, 1).squeeze(-1) 
        context_max = F.adaptive_max_pool1d(x_t, 1).squeeze(-1) 
        context = context_avg + context_max 
        
        gate_weights = self.gating_network(context) 
        gate_weights = gate_weights.view(B, 4, D, 1) 
        gate_weights = F.softmax(gate_weights, dim=1) 
        
        x_fused_t = (x_0 * gate_weights[:, 0] + 
                     x_3 * gate_weights[:, 1] + 
                     x_5 * gate_weights[:, 2] + 
                     x_7 * gate_weights[:, 3])
                     
        x_fused = x_fused_t.transpose(1, 2) 
        
        x_fused = self.channel_mixing(x_fused) 
        x_fused = self.norm_fused(x_fused)
        
        p_hat = self.down_proj(x_fused) 
        p_hat = p_hat.transpose(1, 2) 
        p_hat = self.pooling(p_hat) 
        p_hat = self.activation(p_hat).transpose(1, 2) 
        
        prompt = self.up_proj(p_hat) 
        prompt = self.norm_prompt(prompt)                  
        
        return prompt


class ADWMPromptGenerator(nn.Module):
    """
    创新方案 2：融合 ADWM (IFW + CFW) 的双层权重提示生成器
    加入了 cfw_mode 参数，完美支持四组 Ablation Study (消融实验)
    """
    def __init__(self, d_model, prompt_len=5, bottleneck_dim=16, cfw_mode='dynamic', window_size=3):
        super(ADWMPromptGenerator, self).__init__()
        self.prompt_len = prompt_len
        self.d_model = d_model
        self.cfw_mode = cfw_mode
        
        # ==========================================
        # 1. Base LPT: 基础实例感知提示生成
        # ==========================================
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck_dim, d_model * prompt_len)
        
        # ==========================================
        # 2. IFW (Intra-layer Feature Weighting) 层内权重
        # 作用：捕捉特征的异构性，在通道维度对 Prompt 进行重加权
        # ==========================================
        self.ifw_mlp = nn.Sequential(
            nn.Linear(d_model, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, d_model),
            nn.Sigmoid() # 输出 (0, 1) 的通道级权重
        )
        
        # ==========================================
        # 3. CFW (Cross-layer Feature Weighting) 跨层权重
        # 作用：评估当前层特征的相关性，决定该层 Prompt 对最终结果的贡献度
        # ==========================================
        if self.cfw_mode == 'dynamic':
            self.cfw_mlp = nn.Sequential(
                nn.Linear(d_model, bottleneck_dim // 2),
                nn.ReLU(),
                nn.Linear(bottleneck_dim // 2, 1),
                nn.Sigmoid() # 输出 (0, 1) 的动态标量
            )
        elif self.cfw_mode == 'static':
            # 静态可学习权重，初始化为平均值，全局固定
            self.cfw_weight = nn.Parameter(torch.tensor([1.0 / window_size]))
        elif self.cfw_mode == 'mean':
            # 固定的平均池化权重，不可学习
            self.cfw_weight = 1.0 / window_size
        # 如果是 'none' (如 Last Layer Only)，则不需要定义 CFW 模块

    def forward(self, x):
        B, N, D = x.shape
        
        # 提取当前层的全局上下文
        pooled = torch.mean(x, dim=1) # [B, D]
        
        # --- Step 1: 生成基础 Prompt ---
        h = self.activation(self.down_proj(pooled))
        base_prompt = self.up_proj(h)
        base_prompt = base_prompt.view(B, self.prompt_len, D) # [B, L, D]
        
        # --- Step 2: 应用 IFW (层内重加权) ---
        ifw_weights = self.ifw_mlp(pooled).unsqueeze(1) # [B, 1, D]
        ifw_prompt = base_prompt * ifw_weights          # 抑制冗余通道
        
        # --- Step 3: 应用 CFW (跨层贡献度加权) ---
        if self.cfw_mode == 'dynamic':
            cfw_dynamic_weight = self.cfw_mlp(pooled).unsqueeze(1) # [B, 1, 1]
            final_prompt = ifw_prompt * cfw_dynamic_weight
        elif self.cfw_mode == 'static':
            final_prompt = ifw_prompt * self.cfw_weight.view(1, 1, 1)
        elif self.cfw_mode == 'mean':
            final_prompt = ifw_prompt * self.cfw_weight
        else:
            # 'none' 模式，完全不使用 CFW
            final_prompt = ifw_prompt
            
        return final_prompt


# ==========================================
# 新增模块：方案一 相关性感知协方差加权 (CACW)
# ==========================================
class CACW(nn.Module):
    """
    实现 ADWM 论文中的 Correlation-Aware Covariance Weighting
    通过计算通道间的协方差矩阵，提取特征的冗余与异构性
    """
    def __init__(self, d_model, bottleneck_dim=16):
        super(CACW, self).__init__()
        # 对应 ADWM 中的函数 g(·)，采用线性层 + LeakyReLU
        self.mlp = nn.Sequential(
            nn.Linear(d_model, bottleneck_dim),
            nn.LeakyReLU(),
            nn.Linear(bottleneck_dim, 1)
        )

    def forward(self, x):
        # x: [Batch, Seq_len, D_model]
        B, N, D = x.shape
        
        # 1. Mean-centering (特征去均值化)
        x_mean = x.mean(dim=1, keepdim=True)
        x_centered = x - x_mean
        
        # 2. 计算协方差矩阵 C [B, D, D]
        # (X^T * X) / (N - 1)
        cov = torch.bmm(x_centered.transpose(1, 2), x_centered) / (N - 1 + 1e-5)
        
        # 3. 归一化 (Normalization)
        # 获取每个通道特征向量的 L2 范数: [B, 1, D]
        norms = torch.norm(x_centered, dim=1, keepdim=True)
        # norm_matrix: [B, D, 1] x [B, 1, D] -> [B, D, D]
        norm_matrix = torch.bmm(norms.transpose(1, 2), norms) + 1e-5
        
        # 得到规范化后的相关性矩阵 \tilde{C}
        cov_normalized = cov / norm_matrix
        
        # 4. 权重生成 (Weights Generation)
        # [B, D, D] -> MLP -> [B, D, 1]
        raw_weights = self.mlp(cov_normalized)
        
        # 为了网络稳定性，加入 Sigmoid 将权重约束在 (0, 1) 区间
        channel_weights = torch.sigmoid(raw_weights)
        
        return channel_weights # [B, D, 1]

class CACWPromptGenerator(nn.Module):
    """
    基于 CACW 增强的 Prompt Generator
    """
    def __init__(self, d_model, prompt_len=5, bottleneck_dim=16):
        super(CACWPromptGenerator, self).__init__()
        self.prompt_len = prompt_len
        self.d_model = d_model
        
        # 核心 CACW 模块
        self.cacw = CACW(d_model, bottleneck_dim)
        
        # Prompt 生成器 (与常规 APPG 类似，但输入是经 CACW 净化后的特征)
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck_dim, d_model * prompt_len)
        
    def forward(self, x):
        # x: [Batch, Seq_len, D_model]
        B, N, D = x.shape
        
        # 1. 获取基于协方差的相关性通道权重
        channel_weights = self.cacw(x) # [B, D, 1]
        
        # 2. 提取全局上下文并应用通道权重过滤冗余
        pooled = torch.mean(x, dim=1) # [B, D]
        weighted_pooled = pooled * channel_weights.squeeze(-1) # [B, D]
        
        # 3. 生成 Prompt 向量
        h = self.activation(self.down_proj(weighted_pooled))
        prompt = self.up_proj(h)
        prompt = prompt.view(B, self.prompt_len, self.d_model)
        
        return prompt


class LPTLayerWrapper(nn.Module):
    """
    包裹中间层，实现 Late Prompt 注入
    """
    def __init__(self, orig_layer, prompt_generator, prompt_len):
        super(LPTLayerWrapper, self).__init__()
        self.orig_layer = orig_layer
        self.prompt_generator = prompt_generator
        self.prompt_len = prompt_len

    def forward(self, x, attention_mask=None, **kwargs):
        prompt = self.prompt_generator(x) 
        
        x_prompted = torch.cat([prompt, x], dim=1)
        
        if attention_mask is not None:
            pad_val = 0.0 if attention_mask.is_floating_point() else 1
            attention_mask = F.pad(attention_mask, (self.prompt_len, 0), value=pad_val)
            
        if 'position_bias' in kwargs and kwargs['position_bias'] is not None:
            kwargs['position_bias'] = F.pad(kwargs['position_bias'], 
                                            (self.prompt_len, 0, self.prompt_len, 0), 
                                            value=0.0)
        
        output = self.orig_layer(x_prompted, attention_mask=attention_mask, **kwargs)
        
        output_list = list(output) if isinstance(output, tuple) else [output]
        
        output_list[0] = output_list[0][:, self.prompt_len:, :]
        
        for i in range(1, len(output_list)):
            if isinstance(output_list[i], torch.Tensor):
                if len(output_list[i].shape) == 4 and output_list[i].shape[-1] == x_prompted.shape[1]:
                    output_list[i] = output_list[i][:, :, self.prompt_len:, self.prompt_len:]
        
        return tuple(output_list) if isinstance(output, tuple) else output_list[0]


# ==========================================
# 原始代码及模型获取逻辑
# ==========================================
def get_model(cfg):
    model_name = "AutonLab/MOMENT-1-small"  #"AutonLab/MOMENT-1-small",
    dtype = torch.float16
    if cfg.pre_trained_model =='classification':
        if cfg.finetune_type == 'Finetune_Full':
            model = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs={
                'task_name': 'classification', 
                'n_channels': cfg.n_channels, 
                'num_class': cfg.num_class,
                'freeze_encoder': False, 
                'freeze_embedder': False, 
                'freeze_head': False, 
                'enable_gradient_checkpointing': False,
                'reduction': 'concat',
                'torch_dtype': dtype,
            },
            local_files_only=False
            )
        else:
            model = MOMENTPipeline.from_pretrained(
            model_name, 
            model_kwargs={
                'task_name': 'classification', 
                'n_channels': cfg.n_channels, 
                'num_class': cfg.num_class,
                'freeze_encoder': True, 
                'freeze_embedder': True, 
                'freeze_head': False, 
                'enable_gradient_checkpointing': False,
                'reduction': 'concat',
                'torch_dtype': dtype,
            },
            local_files_only=False
        )
    elif cfg.pre_trained_model =='embedding':
        model = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs={'task_name': 'embedding',
                          'freeze_encoder': True, 
                          'freeze_embedder': True, 
                          'torch_dtype': dtype,
            },
            local_files_only=False
        )
        
    model.init()

    # 1. LoRA
    if cfg.finetune_type == 'LoRA':
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                if any(key in name for key in ['q', 'k', 'v', 'o']) and 'SelfAttention' in name:
                    new_layer = lora.Linear(module.in_features, module.out_features, r=8, lora_alpha=32)
                    new_layer.weight = module.weight
                    parent = model.get_submodule(name.rsplit('.', 1)[0])
                    setattr(parent, name.split('.')[-1], new_layer)

        lora.mark_only_lora_as_trainable(model)
        for param in model.head.linear.parameters():
            param.requires_grad = True

    # 2. MoRF_Full
    if cfg.finetune_type == 'MoRF_Full':
        encoder_layers = model.encoder.block
        for i, layer in enumerate(encoder_layers):
            morf_module = MoRF(cfg, 1, 1, cfg.kernel_sizes, routing_type=cfg.routing_type, top_k=cfg.top_k)
            class MoRFLayerWrapper(nn.Module):
                def __init__(self, morf, orig_layer):
                    super().__init__()
                    self.morf = morf
                    self.orig_layer = orig_layer
                def forward(self, x, attention_mask=None, **kwargs):
                    x = x.unsqueeze(1) 
                    x = self.morf(x)
                    x = x.squeeze(1)    
                    return self.orig_layer(x, attention_mask=attention_mask, **kwargs)
            model.encoder.block[i] = MoRFLayerWrapper(morf_module, layer)

    # 3. Adapter_Full
    if cfg.finetune_type == 'Adapter_Full':
        encoder_layers = model.encoder.block
        for i, layer in enumerate(encoder_layers):
            in_features = layer.layer[-1].DenseReluDense.wo.out_features
            Adapter_module = Adapter(in_features, cfg.alpha, reduction=4)
            class AdapterLayerWrapper(nn.Module):
                def __init__(self, adapter, orig_layer):
                    super().__init__()
                    self.adapter = adapter
                    self.orig_layer = orig_layer
                def forward(self, x, attention_mask=None, **kwargs):
                    output  = self.orig_layer(x, attention_mask=attention_mask, **kwargs)
                    output_list = list(output)
                    output_list[0] = self.adapter(output_list[0])
                    return tuple(output_list) 
            model.encoder.block[i] = AdapterLayerWrapper(Adapter_module, layer)

    # 4. Adapter Head
    if cfg.finetune_type in ['Adapter']:
        in_features = model.head.linear.in_features
        class AdapterHead(nn.Module):
            def __init__(self, adapter, original_head):
                super().__init__()
                self.dropout = original_head.dropout
                self.adapter = adapter
                self.linear = original_head.linear
            def forward(self, x, input_mask=None): 
                x = torch.mean(x, dim=1)
                x = self.dropout(x)
                x = self.adapter(x)
                x = self.linear(x)
                return x
        model.head = AdapterHead(Adapter(in_features, cfg.alpha, reduction=4), model.head)

    # 5. LPT (Late Prompt Tuning) 注入
    if cfg.finetune_type == 'LPT':
        encoder_layers = model.encoder.block
        num_layers = len(encoder_layers)
        
        prompt_layer_idx = cfg.prompt_layer
        if prompt_layer_idx < 0 or prompt_layer_idx >= num_layers:
            raise ValueError(f"插入层数不能超过模型总层数！请设置 0 到 {num_layers-1} 之间的数字。")
        
        d_model = model.config.d_model if hasattr(model.config, 'd_model') else 1024 
        prompt_len = 5
        
        generator = PromptGenerator(d_model=d_model, prompt_len=prompt_len, pool_type='mean', activation_type='relu')

        target_layer = encoder_layers[prompt_layer_idx]
        model.encoder.block[prompt_layer_idx] = LPTLayerWrapper(
            orig_layer=target_layer, 
            prompt_generator=generator,  
            prompt_len=prompt_len
        )
        
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
        for param in model.encoder.block[prompt_layer_idx].prompt_generator.parameters():
            param.requires_grad = True
            
        print(f"微调方式：LPT (Late Prompt Tuning) 插入在第 {prompt_layer_idx} 层")

    # 6. 多尺度门控 LPT (MSPPG_LPT) 注入
    if cfg.finetune_type == 'MSPPG_LPT':
        encoder_layers = model.encoder.block
        num_layers = len(encoder_layers)
        
        prompt_layer_idx = cfg.prompt_layer
        if prompt_layer_idx < 0 or prompt_layer_idx >= num_layers:
            raise ValueError(f"插入层数不能超过模型总层数！请设置 0 到 {num_layers-1} 之间的数字。")
        
        d_model = model.config.d_model if hasattr(model.config, 'd_model') else 1024 
        prompt_len = 5
        
        generator = FourBranchGatedMSPPG(d_model=d_model, prompt_len=prompt_len, bottleneck_dim=16)

        target_layer = encoder_layers[prompt_layer_idx]
        model.encoder.block[prompt_layer_idx] = LPTLayerWrapper(
            orig_layer=target_layer, 
            prompt_generator=generator, 
            prompt_len=prompt_len
        )
        
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
        for param in model.encoder.block[prompt_layer_idx].prompt_generator.parameters():
            param.requires_grad = True
            
        print(f"微调方式：MSPPG_LPT (多尺度门控变体) 插入在第 {prompt_layer_idx} 层")

    # 7. 强化多尺度门控 LPT (Enhanced_MSPPG_LPT) 注入
    if cfg.finetune_type == 'Enhanced_MSPPG_LPT':
        encoder_layers = model.encoder.block
        num_layers = len(encoder_layers)
        
        prompt_layer_idx = cfg.prompt_layer
        if prompt_layer_idx < 0 or prompt_layer_idx >= num_layers:
            raise ValueError(f"插入层数不能超过模型总层数！请设置 0 到 {num_layers-1} 之间的数字。")
        
        d_model = model.config.d_model if hasattr(model.config, 'd_model') else 1024 
        prompt_len = 5
        
        generator = EnhancedFourBranchGatedMSPPG(d_model=d_model, prompt_len=prompt_len, bottleneck_dim=16)

        target_layer = encoder_layers[prompt_layer_idx]
        model.encoder.block[prompt_layer_idx] = LPTLayerWrapper(
            orig_layer=target_layer, 
            prompt_generator=generator, 
            prompt_len=prompt_len
        )
        
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
        for param in model.encoder.block[prompt_layer_idx].prompt_generator.parameters():
            param.requires_grad = True
            
        print(f"微调方式：Enhanced_MSPPG_LPT (加入Norm/双重门控/通道混合) 插入在第 {prompt_layer_idx} 层")

    # ==========================================
    # 8. 新增：基于 CACW 的相关性感知提示微调 (CACW_LPT)
    # ==========================================
    if cfg.finetune_type == 'CACW_LPT':
        encoder_layers = model.encoder.block
        num_layers = len(encoder_layers)
        
        prompt_layer_idx = cfg.prompt_layer
        if prompt_layer_idx < 0 or prompt_layer_idx >= num_layers:
            raise ValueError(f"插入层数不能超过模型总层数！请设置 0 到 {num_layers-1} 之间的数字。")
        
        d_model = model.config.d_model if hasattr(model.config, 'd_model') else 1024 
        prompt_len = 5
        
        # 实例化基于 CACW 的相关性感知提示生成器
        generator = CACWPromptGenerator(d_model=d_model, prompt_len=prompt_len, bottleneck_dim=16)

        target_layer = encoder_layers[prompt_layer_idx]
        model.encoder.block[prompt_layer_idx] = LPTLayerWrapper(
            orig_layer=target_layer, 
            prompt_generator=generator, 
            prompt_len=prompt_len
        )
        
        # 冻结所有参数，仅训练分类头和 CACW 提示生成器
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
        for param in model.encoder.block[prompt_layer_idx].prompt_generator.parameters():
            param.requires_grad = True
            
        print(f"微调方式：CACW_LPT (结合 ADWM 相关性特征净化的 Prompt Tuning) 插入在第 {prompt_layer_idx} 层")


    # ==========================================
    # 9. 创新方案二：ADWM_LPT (双层权重集成) - 附带消融实验开关
    # ==========================================
    if cfg.finetune_type == 'ADWM_LPT':
        encoder_layers = model.encoder.block
        num_layers = len(encoder_layers)
        
        start_layer_idx = cfg.prompt_layer
        if start_layer_idx < 0 or start_layer_idx >= num_layers:
            raise ValueError(f"插入层数不能超过模型总层数！请设置 0 到 {num_layers-1} 之间的数字。")
        
        d_model = model.config.d_model if hasattr(model.config, 'd_model') else 1024 
        prompt_len = 5
        
        # 固定最佳跨度窗口大小为 3（对应层 4, 5, 6）
        window_size = 3
        end_layer_idx = min(start_layer_idx + window_size, num_layers)

        # ------------------------------------------------------------
        # CFW 消融实验总开关
        # 可选值: 
        # 'last_layer' : 无 CFW，仅在最后层(层6)插入 (你要跑的第一个实验！)
        # 'mean'       : 层 4,5,6 平均固定权重 (1/3)
        # 'static'     : 层 4,5,6 全局静态可学习权重
        # 'dynamic'    : 你的最终方法，动态实例感知权重
        # ------------------------------------------------------------
        cfw_ablation = 'last_layer'

        if cfw_ablation == 'last_layer':
            # 仅取 {4,5,6} 中的最后一层，即索引为 end_layer_idx - 1 的层
            candidate_layers = [end_layer_idx - 1] 
            cfw_mode_for_generator = 'none'
        else:
            # 取 {4,5,6} 全部三层
            candidate_layers = list(range(start_layer_idx, end_layer_idx))
            cfw_mode_for_generator = cfw_ablation

        # 为每个候选层实例化对应的 ADWM 生成器并包裹
        for layer_idx in candidate_layers:
            generator = ADWMPromptGenerator(
                d_model=d_model, 
                prompt_len=prompt_len, 
                bottleneck_dim=16,
                cfw_mode=cfw_mode_for_generator,
                window_size=window_size
            )
            target_layer = encoder_layers[layer_idx]
            model.encoder.block[layer_idx] = LPTLayerWrapper(
                orig_layer=target_layer, 
                prompt_generator=generator, 
                prompt_len=prompt_len
            )
        
        # 冻结与解冻参数
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
            
        # 解冻所有插入了生成器的层
        for layer_idx in candidate_layers:
            for param in model.encoder.block[layer_idx].prompt_generator.parameters():
                param.requires_grad = True
                
        print(f"微调方式：ADWM_LPT | 消融模式: {cfw_ablation} | 插入层分布于: {candidate_layers}")

    return model


class Adapter(nn.Module):
    def __init__(self, c_in, alpha, reduction=4):
        super(Adapter, self).__init__()
        self.alpha = alpha
        self.fc = nn.Sequential(
            nn.Linear(c_in, 8, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(8, c_in, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        short_cut = x
        x = self.fc(x)
        if self.alpha is None:
            x = short_cut + x
        else:
            x = self.alpha * short_cut + (1 - self.alpha) * x
        return x

class Model_HAR(nn.Module):
    def __init__(self, cfg):
        super(Model_HAR, self).__init__()
        self.cfg = cfg
        self.feature_model = get_model(cfg)
        if self.cfg.finetune_type == 'MoRF':
            self.morf = MoRF(cfg, 1, 1, cfg.kernel_sizes, routing_type=cfg.routing_type, top_k=cfg.top_k)
        self.alpha = cfg.alpha

    def forward(self, x):
        if self.cfg.finetune_type == 'MoRF':
            if self.cfg.mode == 'CAM':
                x = torch.squeeze(x, 1)
            x = x.reshape(x.shape[0], 1, x.shape[1], x.shape[2])
            x = self.morf(x)
            x = x.squeeze(1)
            
        x = x.permute(0, 2, 1)
        x = self.feature_model(x_enc=x)
        if self.training:
            return x.logits
        else:
            return x.logits, x.embeddings


def main():
    # 测试代码保持不变...
    pass

if __name__ == "__main__":
    main()