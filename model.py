"""
ResViT: Residual Vision Transformer for Image-to-Image Translation
Complete standalone implementation with pretrained model loading support
"""

import copy
import logging
import math
from os.path import join as pjoin

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn import Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage

logger = logging.getLogger(__name__)

# Constants for pretrained weight loading
ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"


def np2th(weights, conv=False):
    """Convert numpy weights to torch, optionally convert HWIO to OIHW for conv layers."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class ModelConfig:
    """Configuration for ResViT model"""

    def __init__(self, model_name='b16'):
        self.name = model_name
        # 修改这一行，将 grid 从 (16, 16) 改为 (8, 8)
        self.patches = {'size': (16, 16), 'grid': (8, 8)}

        if model_name == 'b16':
            self.hidden_size = 768
            self.transformer = {
                'mlp_dim': 3072,
                'num_heads': 12,
                'num_layers': 12,
                'attention_dropout_rate': 0.0,
                'dropout_rate': 0.1
            }
        elif model_name == 'l16':
            self.hidden_size = 1024
            self.transformer = {
                'mlp_dim': 4096,
                'num_heads': 16,
                'num_layers': 24,
                'attention_dropout_rate': 0.0,
                'dropout_rate': 0.1
            }
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        self.patch_size = 16
        self.activation = 'softmax'
        self.pretrained_path = None


class Attention(nn.Module):
    """Multi-head self-attention module"""

    def __init__(self, config, vis=False):
        super(Attention, self).__init__()
        self.vis = vis
        self.num_attention_heads = config.transformer["num_heads"]
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)

        self.out = Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights


class Mlp(nn.Module):
    """MLP module with GELU activation"""

    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        self.act_fn = F.gelu
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Embeddings(nn.Module):
    """Patch embeddings with positional encoding"""

    def __init__(self, config, img_size, in_channels=3):
        super(Embeddings, self).__init__()
        self.config = config
        img_size = _pair(img_size)
        grid_size = config.patches["grid"]
        patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
        patch_size_real = (patch_size[0] * 16, patch_size[1] * 16)
        n_patches = (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])
        in_channels = 1024

        # Learnable patch embeddings
        self.patch_embeddings = Conv2d(
            in_channels=in_channels,
            out_channels=config.hidden_size,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Learnable positional encodings
        self.positional_encoding = nn.Parameter(torch.zeros(1, n_patches, config.hidden_size))
        self.dropout = Dropout(config.transformer["dropout_rate"])

    def forward(self, x):
        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)
        embeddings = x + self.positional_encoding
        embeddings = self.dropout(embeddings)
        return embeddings


class Block(nn.Module):
    """Transformer block with pre-normalization"""

    def __init__(self, config, vis=False):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config, vis)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x, weights

    def load_from(self, weights, n_block):
        """Load pretrained weights for this block"""
        ROOT = f"Transformer/encoderblock_{n_block}"
        with torch.no_grad():
            # Load attention weights - 使用 / 而不是 pjoin 避免Windows路径问题
            query_weight = np2th(weights[f"{ROOT}/{ATTENTION_Q}/kernel"]).view(self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[f"{ROOT}/{ATTENTION_K}/kernel"]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[f"{ROOT}/{ATTENTION_V}/kernel"]).view(self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[f"{ROOT}/{ATTENTION_OUT}/kernel"]).view(self.hidden_size, self.hidden_size).t()

            query_bias = np2th(weights[f"{ROOT}/{ATTENTION_Q}/bias"]).view(-1)
            key_bias = np2th(weights[f"{ROOT}/{ATTENTION_K}/bias"]).view(-1)
            value_bias = np2th(weights[f"{ROOT}/{ATTENTION_V}/bias"]).view(-1)
            out_bias = np2th(weights[f"{ROOT}/{ATTENTION_OUT}/bias"]).view(-1)

            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)

            # Load MLP weights
            mlp_weight_0 = np2th(weights[f"{ROOT}/{FC_0}/kernel"]).t()
            mlp_weight_1 = np2th(weights[f"{ROOT}/{FC_1}/kernel"]).t()
            mlp_bias_0 = np2th(weights[f"{ROOT}/{FC_0}/bias"]).t()
            mlp_bias_1 = np2th(weights[f"{ROOT}/{FC_1}/bias"]).t()

            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            # Load layer norm weights
            self.attention_norm.weight.copy_(np2th(weights[f"{ROOT}/{ATTENTION_NORM}/scale"]))
            self.attention_norm.bias.copy_(np2th(weights[f"{ROOT}/{ATTENTION_NORM}/bias"]))
            self.ffn_norm.weight.copy_(np2th(weights[f"{ROOT}/{MLP_NORM}/scale"]))
            self.ffn_norm.bias.copy_(np2th(weights[f"{ROOT}/{MLP_NORM}/bias"]))


class Encoder(nn.Module):
    """Transformer encoder with multiple blocks"""

    def __init__(self, config, vis=False):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        for _ in range(config.transformer["num_layers"]):
            layer = Block(config, vis)
            self.layer.append(copy.deepcopy(layer))

    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


class ResnetBlock(nn.Module):
    """Residual convolutional block"""

    def __init__(self, dim, padding_type='reflect', norm_layer=nn.BatchNorm2d,
                 use_dropout=False, use_bias=False):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError(f'padding [{padding_type}] is not implemented')

        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
            norm_layer(dim),
            nn.ReLU(True)
        ]

        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1

        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
            norm_layer(dim)
        ]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class ChannelCompression(nn.Module):
    """Channel compression module with residual connection"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(ChannelCompression, self).__init__()

        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip = None

        self.block = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                      kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels,
                      kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.block(x)
        out += (x if self.skip is None else self.skip(x))
        out = F.relu(out)
        return out


class ARTBlock(nn.Module):
    """Attention Residual Transformer Block - combines CNN and Transformer"""

    def __init__(self, config, input_dim, img_size=224, transformer=None):
        super(ARTBlock, self).__init__()
        self.transformer = transformer
        self.config = config
        ngf = 64
        mult = 4
        use_bias = False
        norm_layer = nn.BatchNorm2d
        padding_type = 'reflect'

        if self.transformer:
            # Downsample
            model = [
                nn.Conv2d(ngf * 4, ngf * 8, kernel_size=3, stride=2, padding=1, bias=use_bias),
                norm_layer(ngf * 8),
                nn.ReLU(True),
                nn.Conv2d(ngf * 8, 1024, kernel_size=3, stride=2, padding=1, bias=use_bias),
                norm_layer(1024),
                nn.ReLU(True)
            ]
            setattr(self, 'downsample', nn.Sequential(*model))

            # Patch embeddings
            self.embeddings = Embeddings(config, img_size=img_size, in_channels=input_dim)

            # Upsampling block
            model = [
                nn.ConvTranspose2d(self.config.hidden_size, ngf * 8, kernel_size=3,
                                   stride=2, padding=1, output_padding=1, bias=use_bias),
                norm_layer(ngf * 8),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=3,
                                   stride=2, padding=1, output_padding=1, bias=use_bias),
                norm_layer(ngf * 4),
                nn.ReLU(True)
            ]
            setattr(self, 'upsample', nn.Sequential(*model))

            # Channel compression
            self.cc = ChannelCompression(ngf * 8, ngf * 4)

        # Residual CNN
        model = [
            ResnetBlock(ngf * mult, padding_type=padding_type,
                        norm_layer=norm_layer, use_dropout=False, use_bias=use_bias)
        ]
        setattr(self, 'residual_cnn', nn.Sequential(*model))

    def forward(self, x):
        if self.transformer:
            # Downsample
            down_sampled = self.downsample(x)
            # Embed
            embedding_output = self.embeddings(down_sampled)
            # Feed to transformer
            transformer_out, attn_weights = self.transformer(embedding_output)
            B, n_patch, hidden = transformer_out.size()
            # Reshape from (B, n_patch, hidden) to (B, hidden, h, w)
            h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
            transformer_out = transformer_out.permute(0, 2, 1)
            transformer_out = transformer_out.contiguous().view(B, hidden, h, w)
            # Upsample transformer output
            transformer_out = self.upsample(transformer_out)
            # Concatenate transformer output and resnet output
            x = torch.cat([transformer_out, x], dim=1)
            # Channel compression
            x = self.cc(x)
        # Residual CNN
        x = self.residual_cnn(x)
        return x


class ResViT(nn.Module):
    """
    ResViT: Residual Vision Transformer
    Combines CNN encoder-decoder with Transformer blocks for image-to-image translation
    """

    def __init__(self, config, input_dim=3, img_size=256, output_dim=3, vis=False):
        super(ResViT, self).__init__()
        self.transformer_encoder = Encoder(config, vis)
        self.config = config
        ngf = 64
        use_bias = False
        norm_layer = nn.BatchNorm2d
        padding_type = 'reflect'

        # Encoder layers
        # Layer 1: Initial convolution
        self.encoder_1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_dim, ngf, kernel_size=7, padding=0, bias=use_bias),
            norm_layer(ngf),
            nn.ReLU(True)
        )

        # Layer 2: Downsample 1
        self.encoder_2 = nn.Sequential(
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
            norm_layer(ngf * 2),
            nn.ReLU(True)
        )

        # Layer 3: Downsample 2
        self.encoder_3 = nn.Sequential(
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1, bias=use_bias),
            norm_layer(ngf * 4),
            nn.ReLU(True)
        )

        # ART Blocks (Information Bottleneck)
        # Only art_1 and art_6 use transformer, others use CNN only
        self.art_1 = ARTBlock(self.config, input_dim, img_size, transformer=self.transformer_encoder)
        self.art_2 = ARTBlock(self.config, input_dim, img_size, transformer=None)
        self.art_3 = ARTBlock(self.config, input_dim, img_size, transformer=None)
        self.art_4 = ARTBlock(self.config, input_dim, img_size, transformer=None)
        self.art_5 = ARTBlock(self.config, input_dim, img_size, transformer=None)
        self.art_6 = ARTBlock(self.config, input_dim, img_size, transformer=self.transformer_encoder)
        self.art_7 = ARTBlock(self.config, input_dim, img_size, transformer=None)
        self.art_8 = ARTBlock(self.config, input_dim, img_size, transformer=None)
        self.art_9 = ARTBlock(self.config, input_dim, img_size, transformer=None)

        # Decoder layers
        # Layer 1: Upsample 1
        self.decoder_1 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=3, stride=2,
                               padding=1, output_padding=1, bias=use_bias),
            norm_layer(ngf * 2),
            nn.ReLU(True)
        )

        # Layer 2: Upsample 2
        self.decoder_2 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=3, stride=2,
                               padding=1, output_padding=1, bias=use_bias),
            norm_layer(ngf),
            nn.ReLU(True)
        )

        # Layer 3: Output convolution
        self.decoder_3 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_dim, kernel_size=7, padding=0),
            nn.Tanh()
        )

    def forward(self, x):
        """
        Forward pass through ResViT
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            Output tensor of shape (B, output_dim, H, W)
        """
        # Pass input through CNN encoder
        x = self.encoder_1(x)  # (B, 64, H, W)
        x = self.encoder_2(x)  # (B, 128, H/2, W/2)
        x = self.encoder_3(x)  # (B, 256, H/4, W/4)

        # Information Bottleneck with ART blocks
        x = self.art_1(x)  # With Transformer
        x = self.art_2(x)  # CNN only
        x = self.art_3(x)
        x = self.art_4(x)
        x = self.art_5(x)
        x = self.art_6(x)  # With Transformer
        x = self.art_7(x)
        x = self.art_8(x)
        x = self.art_9(x)

        # Decoder
        x = self.decoder_1(x)  # (B, 128, H/2, W/2)
        x = self.decoder_2(x)  # (B, 64, H, W)
        x = self.decoder_3(x)  # (B, output_dim, H, W)
        return x

    def load_from(self, weights):
        """
        Load pretrained weights from npz file
        Args:
            weights: Dictionary of pretrained weights from npz file
        """
        with torch.no_grad():
            if self.config.name == 'b16':
                # Load patch embedding weights
                self.art_1.embeddings.patch_embeddings.weight.copy_(
                    np2th(weights["embedding/kernel"], conv=True))
                self.art_1.embeddings.patch_embeddings.bias.copy_(
                    np2th(weights["embedding/bias"]))

                self.art_6.embeddings.patch_embeddings.weight.copy_(
                    np2th(weights["embedding/kernel"], conv=True))
                self.art_6.embeddings.patch_embeddings.bias.copy_(
                    np2th(weights["embedding/bias"]))

            # Load encoder norm
            self.transformer_encoder.encoder_norm.weight.copy_(
                np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer_encoder.encoder_norm.bias.copy_(
                np2th(weights["Transformer/encoder_norm/bias"]))

            # Load positional embeddings for art_1
            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])
            posemb_new = self.art_1.embeddings.positional_encoding

            if posemb.size() == posemb_new.size():
                self.art_1.embeddings.positional_encoding.copy_(posemb)
            elif posemb.size()[1] - 1 == posemb_new.size()[1]:
                posemb = posemb[:, 1:]
                self.art_1.embeddings.positional_encoding.copy_(posemb)
            else:
                logger.info(f"Resizing positional embedding: {posemb.size()} to {posemb_new.size()}")
                ntok_new = posemb_new.size(1)
                _, posemb_grid = posemb[:, :1], posemb[0, 1:]
                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(ntok_new))
                print(f'Resizing positional embedding grid: {gs_old} to {gs_new}')
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                posemb = posemb_grid
                self.art_1.embeddings.positional_encoding.copy_(np2th(posemb))

            # Load positional embeddings for art_6
            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])
            posemb_new = self.art_6.embeddings.positional_encoding

            if posemb.size() == posemb_new.size():
                self.art_6.embeddings.positional_encoding.copy_(posemb)
            elif posemb.size()[1] - 1 == posemb_new.size()[1]:
                posemb = posemb[:, 1:]
                self.art_6.embeddings.positional_encoding.copy_(posemb)
            else:
                logger.info(f"Resizing positional embedding: {posemb.size()} to {posemb_new.size()}")
                ntok_new = posemb_new.size(1)
                _, posemb_grid = posemb[:, :1], posemb[0, 1:]
                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(ntok_new))
                print(f'Resizing positional embedding grid: {gs_old} to {gs_new}')
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                posemb = posemb_grid
                self.art_6.embeddings.positional_encoding.copy_(np2th(posemb))

            # Load transformer encoder blocks
            for bname, block in self.transformer_encoder.named_children():
                for uname, unit in block.named_children():
                    unit.load_from(weights, n_block=uname)

        print("Pretrained weights loaded successfully!")


def create_resvit_model(model_name='b16', input_dim=3, img_size=256,
                        output_dim=3, pretrained_path=None):
    """
    Create a ResViT model with optional pretrained weights

    Args:
        model_name: Model variant ('b16' or 'l16')
        input_dim: Number of input channels
        img_size: Input image size
        output_dim: Number of output channels
        pretrained_path: Path to pretrained npz file

    Returns:
        ResViT model
    """
    config = ModelConfig(model_name)
    model = ResViT(config, input_dim=input_dim, img_size=img_size,
                   output_dim=output_dim, vis=False)

    if pretrained_path is not None:
        print(f"Loading pretrained weights from {pretrained_path}")
        weights = np.load(pretrained_path)
        model.load_from(weights)

    return model


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    """
    Test the ResViT model with random input
    """
    print("=" * 80)
    print("ResViT Model Test")
    print("=" * 80)

    # Model configuration
    model_name = 'b16'  # Options: 'b16' or 'l16'
    input_channels = 3
    output_channels = 3
    img_size = 128
    batch_size = 1

    # Path to pretrained weights (set to None if not using pretrained weights)
    # Example: pretrained_path = './model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz'
    pretrained_path = 'imagenet21k_R50+ViT-B_16.npz'

    print(f"\nModel Configuration:")
    print(f"  Model variant: {model_name}")
    print(f"  Input channels: {input_channels}")
    print(f"  Output channels: {output_channels}")
    print(f"  Image size: {img_size}x{img_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Pretrained weights: {'Yes' if pretrained_path else 'No'}")

    # Create model
    print("\n" + "-" * 80)
    print("Creating model...")
    model = create_resvit_model(
        model_name=model_name,
        input_dim=input_channels,
        img_size=img_size,
        output_dim=output_channels,
        pretrained_path=pretrained_path
    )

    # Print model statistics
    num_params = count_parameters(model)
    print(f"\nModel Statistics:")
    print(f"  Total trainable parameters: {num_params:,}")
    print(f"  Model size (MB): {num_params * 4 / (1024 ** 2):.2f}")

    # Set model to evaluation mode
    model.eval()

    # Create random input
    print("\n" + "-" * 80)
    print("Testing forward pass...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    model = model.to(device)
    input_tensor = torch.randn(batch_size, input_channels, img_size, img_size).to(device)

    print(f"  Input shape: {input_tensor.shape}")

    # Forward pass
    with torch.no_grad():
        output = model(input_tensor)

    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")

    # Verify shapes
    assert output.shape == (batch_size, output_channels, img_size, img_size), \
        f"Output shape mismatch! Expected {(batch_size, output_channels, img_size, img_size)}, got {output.shape}"

    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
