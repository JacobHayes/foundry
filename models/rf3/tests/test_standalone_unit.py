#!/usr/bin/env python3
"""Unit tests for standalone RF3 model components.

Tests individual components of the standalone RF3 implementation in isolation,
following the same pattern as test_chiral_metrics.py and test_write_confidence.py.

Usage:
    pytest test_standalone_unit.py -v
    pytest test_standalone_unit.py -v -k "test_triangle"  # Run specific tests
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Add paths for imports
REPO_ROOT = Path(__file__).parents[4]  # rf3/
sys.path.insert(0, str(REPO_ROOT / "KernelEvolve" / "models" / "RosettaFold3"))

from model import (
    RF3Config,
    TriangleAttention,
    TriangleMultiplication,
    DistogramHead,
    PairformerBlock,
    create_test_inputs,
)


class TestRF3Config:
    """Test RF3Config dataclass."""

    def test_default_values(self):
        """Test that RF3Config has expected default values."""
        config = RF3Config()

        assert config.c_s == 384
        assert config.c_z == 128
        assert config.c_atom == 128
        assert config.c_atompair == 16
        assert config.c_s_inputs == 449
        assert config.c_token == 768
        assert config.sigma_data == 16.0
        assert config.n_pairformer_blocks == 48
        assert config.n_diffusion_blocks == 24
        assert config.n_msa_blocks == 4

    def test_custom_values(self):
        """Test that RF3Config accepts custom values."""
        config = RF3Config(
            c_s=256,
            c_z=64,
            n_pairformer_blocks=2,
        )

        assert config.c_s == 256
        assert config.c_z == 64
        assert config.n_pairformer_blocks == 2
        # Other values should remain default
        assert config.c_atom == 128


class TestCreateTestInputs:
    """Test the create_test_inputs utility function."""

    def test_output_structure(self):
        """Test that create_test_inputs returns correct structure."""
        inputs = create_test_inputs(
            n_tokens=10,
            n_atoms=40,
            n_msa=2,
            n_recycles=1,
            diffusion_batch_size=1,
            device="cpu",
            dtype=torch.float32,
        )

        assert "input" in inputs
        assert "n_cycle" in inputs
        assert "f" in inputs["input"]
        assert "t" in inputs["input"]

    def test_tensor_shapes(self):
        """Test that tensors have correct shapes."""
        n_tokens, n_atoms, n_msa = 10, 40, 2
        inputs = create_test_inputs(
            n_tokens=n_tokens,
            n_atoms=n_atoms,
            n_msa=n_msa,
            n_recycles=1,
            diffusion_batch_size=1,
            device="cpu",
            dtype=torch.float32,
        )

        f = inputs["input"]["f"]

        # Check key tensor shapes
        assert f["atom_to_token_map"].shape == (n_atoms,)
        assert f["ref_pos"].shape == (n_atoms, 3)
        assert f["residue_index"].shape == (n_tokens,)
        assert f["token_bonds"].shape == (n_tokens, n_tokens)
        assert f["msa_stack"].shape[1] == n_msa
        assert f["msa_stack"].shape[2] == n_tokens

    def test_atom_to_token_mapping(self):
        """Test that atom_to_token_map correctly maps atoms to tokens."""
        n_tokens, n_atoms = 10, 40
        inputs = create_test_inputs(
            n_tokens=n_tokens,
            n_atoms=n_atoms,
            device="cpu",
        )

        atom_to_token_map = inputs["input"]["f"]["atom_to_token_map"]

        # All values should be in valid range
        assert atom_to_token_map.min() >= 0
        assert atom_to_token_map.max() < n_tokens

    def test_dtype_consistency(self):
        """Test that tensors have consistent dtype."""
        inputs = create_test_inputs(
            n_tokens=10,
            n_atoms=40,
            device="cpu",
            dtype=torch.float32,
        )

        f = inputs["input"]["f"]

        # Float tensors should have correct dtype
        assert f["ref_pos"].dtype == torch.float32
        assert f["profile"].dtype == torch.float32


class TestTriangleAttention:
    """Test TriangleAttention module."""

    @pytest.fixture
    def triangle_attention(self):
        """Create a TriangleAttention module for testing."""
        return TriangleAttention(
            d_pair=128,
            n_head=4,
            d_hidden=32,
            p_drop=0.0,
            start_node=True,
            use_cuequivariance=False,  # Use vanilla for CPU testing
        )

    def test_output_shape(self, triangle_attention):
        """Test that output has same shape as input."""
        B, L, d_pair = 1, 20, 128
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output = triangle_attention(pair)

        assert output.shape == pair.shape

    def test_no_nan_output(self, triangle_attention):
        """Test that output contains no NaN values."""
        B, L, d_pair = 1, 20, 128
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output = triangle_attention(pair)

        assert not torch.isnan(output).any(), "Output contains NaN values"

    def test_deterministic(self, triangle_attention):
        """Test that forward pass is deterministic."""
        B, L, d_pair = 1, 20, 128
        torch.manual_seed(42)
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output1 = triangle_attention(pair.clone())
            output2 = triangle_attention(pair.clone())

        assert torch.allclose(output1, output2), "Forward pass is not deterministic"

    @pytest.mark.parametrize("start_node", [True, False])
    def test_start_node_variants(self, start_node):
        """Test both start_node=True and start_node=False variants."""
        module = TriangleAttention(
            d_pair=128,
            n_head=4,
            d_hidden=32,
            start_node=start_node,
            use_cuequivariance=False,
        )

        B, L, d_pair = 1, 15, 128
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output = module(pair)

        assert output.shape == pair.shape
        assert not torch.isnan(output).any()


class TestTriangleMultiplication:
    """Test TriangleMultiplication module."""

    @pytest.fixture
    def triangle_mult_outgoing(self):
        """Create an outgoing TriangleMultiplication module."""
        return TriangleMultiplication(
            d_pair=128,
            d_hidden=128,
            direction="outgoing",
            use_cuequivariance=False,
        )

    @pytest.fixture
    def triangle_mult_incoming(self):
        """Create an incoming TriangleMultiplication module."""
        return TriangleMultiplication(
            d_pair=128,
            d_hidden=128,
            direction="incoming",
            use_cuequivariance=False,
        )

    def test_output_shape(self, triangle_mult_outgoing):
        """Test that output has same shape as input."""
        B, L, d_pair = 1, 20, 128
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output = triangle_mult_outgoing(pair)

        assert output.shape == pair.shape

    def test_no_nan_output(self, triangle_mult_outgoing):
        """Test that output contains no NaN values."""
        B, L, d_pair = 1, 20, 128
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output = triangle_mult_outgoing(pair)

        assert not torch.isnan(output).any(), "Output contains NaN values"

    @pytest.mark.parametrize("direction", ["outgoing", "incoming"])
    def test_direction_variants(self, direction):
        """Test both outgoing and incoming directions."""
        module = TriangleMultiplication(
            d_pair=128,
            d_hidden=128,
            direction=direction,
            use_cuequivariance=False,
        )

        B, L, d_pair = 1, 15, 128
        pair = torch.randn(B, L, L, d_pair)

        with torch.no_grad():
            output = module(pair)

        assert output.shape == pair.shape
        assert not torch.isnan(output).any()

    def test_invalid_direction_raises(self):
        """Test that invalid direction raises ValueError."""
        with pytest.raises(ValueError, match="direction must be"):
            TriangleMultiplication(
                d_pair=128,
                direction="invalid",
            )


class TestDistogramHead:
    """Test DistogramHead module."""

    @pytest.fixture
    def distogram_head(self):
        """Create a DistogramHead module."""
        return DistogramHead(
            c_z=128,
            bins=64,
        )

    def test_output_shape(self, distogram_head):
        """Test that output has correct shape."""
        B, L, c_z = 1, 20, 128
        n_bins = 64
        z = torch.randn(B, L, L, c_z)

        with torch.no_grad():
            output = distogram_head(z)

        assert output.shape == (B, L, L, n_bins)

    def test_no_nan_output(self, distogram_head):
        """Test that output contains no NaN values."""
        B, L, c_z = 1, 20, 128
        z = torch.randn(B, L, L, c_z)

        with torch.no_grad():
            output = distogram_head(z)

        assert not torch.isnan(output).any(), "Output contains NaN values"

    def test_symmetry(self, distogram_head):
        """Test that distogram output is symmetric."""
        B, L, c_z = 1, 20, 128
        # Create symmetric input
        z = torch.randn(B, L, L, c_z)
        z = (z + z.transpose(1, 2)) / 2

        with torch.no_grad():
            output = distogram_head(z)

        # Output should be approximately symmetric
        output_transposed = output.transpose(1, 2)
        assert torch.allclose(output, output_transposed, atol=1e-5), \
            "Distogram output is not symmetric for symmetric input"


class TestPairformerBlock:
    """Test PairformerBlock module."""

    @pytest.fixture
    def pairformer_block(self):
        """Create a PairformerBlock module."""
        return PairformerBlock(
            c_s=384,
            c_z=128,
            p_drop=0.0,
            triangle_multiplication={"d_hidden": 128},
            triangle_attention={"n_head": 4, "d_hidden": 32, "p_drop": 0.0},
            attention_pair_bias={"n_head": 4},
        )

    def test_output_shapes(self, pairformer_block):
        """Test that outputs have correct shapes."""
        B, I = 1, 20
        c_s, c_z = 384, 128

        S_I = torch.randn(B, I, c_s)
        Z_II = torch.randn(B, I, I, c_z)

        with torch.no_grad():
            S_out, Z_out = pairformer_block(S_I, Z_II)

        assert S_out.shape == S_I.shape
        assert Z_out.shape == Z_II.shape

    def test_no_nan_output(self, pairformer_block):
        """Test that outputs contain no NaN values."""
        B, I = 1, 20
        c_s, c_z = 384, 128

        S_I = torch.randn(B, I, c_s)
        Z_II = torch.randn(B, I, I, c_z)

        with torch.no_grad():
            S_out, Z_out = pairformer_block(S_I, Z_II)

        assert not torch.isnan(S_out).any(), "S_out contains NaN values"
        assert not torch.isnan(Z_out).any(), "Z_out contains NaN values"

    def test_deterministic(self, pairformer_block):
        """Test that forward pass is deterministic."""
        B, I = 1, 20
        c_s, c_z = 384, 128

        torch.manual_seed(42)
        S_I = torch.randn(B, I, c_s)
        Z_II = torch.randn(B, I, I, c_z)

        with torch.no_grad():
            S_out1, Z_out1 = pairformer_block(S_I.clone(), Z_II.clone())
            S_out2, Z_out2 = pairformer_block(S_I.clone(), Z_II.clone())

        assert torch.allclose(S_out1, S_out2), "S output is not deterministic"
        assert torch.allclose(Z_out1, Z_out2), "Z output is not deterministic"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
