from typing import Tuple
import torch

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    Helper function to reshape frequency tensor to have the same shape as the target tensor 'x'
    for the purpose of broadcasting the frequency tensor during element-wise operations.

    Args:
        freqs_cis (torch.Tensor): Frequency tensor to be reshaped.
        x (torch.Tensor): Target tensor for broadcasting compatibility.

    Returns:
        torch.Tensor: Reshaped frequency tensor.

    Raises:
        AssertionError: If the frequency tensor doesn't match the expected shape.
        AssertionError: If the target tensor 'x' doesn't have the expected number of dimensions.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(shape)

def apply_rotary_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    RoPE implemented by splitting each head vector into pairs of (even, odd)
    dims, computing cos/sin for each position and frequency, and applying the
    2x2 rotation:
        [ cos  -sin ] [x_even]
        [ sin   cos ] [x_odd ]
    Args/Shapes:
        query: (B, S, Hq, D)  where D == head_dim (must be even)
        key:   (B, S, Hk, D)
    Returns:
        query_out, key_out with same shapes and dtype as inputs.
    """
    _, seqlen, _, D = query.shape
    assert D == head_dim, "head_dim mismatch"
    assert D % 2 == 0, "head_dim must be even for RoPE pairwise rotation"
    device = query.device
    dtype = query.dtype
    #7. todo 
    #compute frequencies for half the dims 
    dim_half = D // 2
    #frequency per pair index i = 0..dim_half-1
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim_half, device=device, dtype=torch.float32) / dim_half))
    #positions 0..S-1
    positions = torch.arange(seqlen, device=device, dtype=torch.float32)  
    #outer product 
    angles = torch.einsum("n,d->nd", positions, inv_freq) 
    #compute cos and sin pair
    cos = torch.cos(angles).to(device=device, dtype=torch.float32)
    sin = torch.sin(angles).to(device=device, dtype=torch.float32)
    #reshape cos sin 
    cos = cos.view(1, seqlen, 1, dim_half)  
    sin = sin.view(1, seqlen, 1, dim_half)
    #split query , key into even and odd dims
    q_even = query[..., ::2].float()
    q_odd  = query[..., 1::2].float()
    k_even = key[..., ::2].float()
    k_odd  = key[..., 1::2].float()

    # q_rot_even = q_even * cos - q_odd * sin
    # q_rot_odd  = q_even * sin + q_odd * cos
    # -----------------------------
    q_rot_even = q_even * cos - q_odd * sin
    q_rot_odd  = q_even * sin + q_odd * cos

    k_rot_even = k_even * cos - k_odd * sin
    k_rot_odd  = k_even * sin + k_odd * cos

    #interleave even odd
    q_out = torch.stack((q_rot_even, q_rot_odd), dim=-1).flatten(-2)  # shape (B,S,H,D)
    k_out = torch.stack((k_rot_even, k_rot_odd), dim=-1).flatten(-2)
    q_out = q_out.to(dtype)
    k_out = k_out.to(dtype)

    return q_out, k_out
