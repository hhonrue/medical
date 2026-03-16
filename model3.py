"""
QEMCGAN: Quantized Evolutionary Gradient Aware Multiobjective Cyclic GAN
Implementation based on: IEEE JOURNAL OF BIOMEDICAL AND HEALTH INFORMATICS, VOL. 28, NO. 3, MARCH 2024

Note: This file implements the Generator architecture of QEMCGAN.
The Evolutionary Strategy (Population Management, NSGA-II Selection) belongs to the training loop logic.
This model represents a single individual in the population, compatible with standard training pipelines.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub


# =========================================================================
# 1. Basic Blocks (Section III.A.1)
# =========================================================================

class ResidualBlock(nn.Module):
    """
    ResNet Block as described in Section III.A.1:
    "A block is the most basic form of a CNN... convolutional 2D layer,
    batch normalisation layer and Leaky ReLU... The obtained results are
    combined due to the parallel connection."
    """

    def __init__(self, dim, use_dropout=False):
        super(ResidualBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, use_dropout)

    def build_conv_block(self, dim, use_dropout):
        conv_block = []
        # Padding to keep size constant (Reflection padding is standard in GANs to reduce artifacts)
        conv_block += [nn.ReflectionPad2d(1)]

        # Layer 1: Conv -> BN -> LeakyReLU
        # Paper explicitly mentions Batch Normalization to handle exploding gradients
        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.2, True)
        ]

        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        conv_block += [nn.ReflectionPad2d(1)]

        # Layer 2: Conv -> BN
        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(dim)
        ]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        # "The obtained results are combined due to the parallel connection" (Residual Add)
        out = x + self.conv_block(x)
        return out


# =========================================================================
# 2. Generator Architecture (QEMCGAN)
# =========================================================================

class QEMCGANGenerator(nn.Module):
    """
    Generator Network for QEMCGAN.
    Structure: Encoder -> Bottleneck (ResNet Blocks) -> Decoder
    Includes QuantStub/DeQuantStub for quantization readiness (Section III.B).
    """

    def __init__(self, input_nc, output_nc, ngf=64, n_blocks=9, img_size=256):
        super(QEMCGANGenerator, self).__init__()

        # Quantization Stubs (for potential QAT or PTQ)
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

        model = []

        # --- Encoder ---
        # Initial Convolution: 7x7 kernel
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=False),
            nn.BatchNorm2d(ngf),
            nn.LeakyReLU(0.2, True)
        ]

        # Downsampling layers (Section III.A.1: "Conv2D layer... stride of 2")
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ngf * mult * 2),
                nn.LeakyReLU(0.2, True)
            ]

        # --- Bottleneck ---
        # Residual Blocks (Recurring in parallel fashion)
        mult = 2 ** n_downsampling
        for i in range(n_blocks):
            model += [ResidualBlock(ngf * mult)]

        # --- Decoder ---
        # Upsampling layers (Section III.A.1: "Conv2D Transpose")
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                   kernel_size=3, stride=2,
                                   padding=1, output_padding=1,
                                   bias=False),
                nn.BatchNorm2d(int(ngf * mult / 2)),
                nn.LeakyReLU(0.2, True)  # Paper mentions ReLU for combined results, Leaky often used throughout
            ]

        # Output Layer
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()  # Activation to map to [-1, 1]
        ]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        # Enable quantization observation if configured
        x = self.quant(input)
        x = self.model(x)
        x = self.dequant(x)
        return x


# =========================================================================
# 3. Interface for train.py
# =========================================================================

def create_resvit_model(model_name='b16', input_dim=3, img_size=256,
                        output_dim=3, pretrained_path=None):
    """
    Drop-in replacement function for train.py.
    Instantiates the QEMCGAN Generator.

    Args:
        model_name: Ignored (kept for compatibility)
        input_dim: Input channels (e.g., 3 for RGB, 1 for Grayscale)
        img_size: Image resolution
        output_dim: Output channels
        pretrained_path: Path to weights (optional)
    """
    print(f"-" * 60)
    print(f"Initializing QEMCGAN Generator (Paper: IEEE JBHI 2024)")
    print(f"Architecture: ResNet-based Encoder-Decoder with Batch Normalization")
    print(f"Quantization Aware: Structure ready for QuantStub/DeQuantStub")
    print(f"-" * 60)

    # Determine number of residual blocks based on image size
    # Standard practice: 6 blocks for 128x128, 9 blocks for 256x256 or higher
    n_blocks = 9 if img_size >= 256 else 6

    model = QEMCGANGenerator(
        input_nc=input_dim,
        output_nc=output_dim,
        ngf=64,  # Base number of filters (standard for GANs)
        n_blocks=n_blocks,
        img_size=img_size
    )

    if pretrained_path:
        print(f"Loading weights from {pretrained_path}...")
        try:
            # Handling potential key mismatch if loading diverse checkpoints
            state_dict = torch.load(pretrained_path, map_location='cpu')
            if 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']
            model.load_state_dict(state_dict, strict=False)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Initializing with random weights.")

    return model


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model structure
    print("Testing QEMCGAN Generator structure...")
    img_size = 128
    model = create_resvit_model(img_size=img_size, input_dim=3, output_dim=3)

    # Create dummy input
    x = torch.randn(1, 3, img_size, img_size)

    # Forward pass
    model.eval()
    with torch.no_grad():
        out = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameter count: {count_parameters(model):,}")
    print("Test complete.")