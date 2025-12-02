"""
Location-Sensitive Attention Mechanism for Tacotron2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocationSensitiveAttention(nn.Module):
    """
    Location-sensitive attention mechanism
    Uses location convolution (kernel_size=31) to track attention history
    """
    
    def __init__(self, attention_dim=128, attention_rnn_dim=1024, 
                 embedding_dim=512, location_kernel_size=31, location_filters=32):
        """
        Args:
            attention_dim: Attention dimension
            attention_rnn_dim: Decoder RNN dimension
            embedding_dim: Encoder output dimension
            location_kernel_size: Kernel size for location convolution
            location_filters: Number of filters for location convolution
        """
        super(LocationSensitiveAttention, self).__init__()
        
        self.attention_dim = attention_dim
        self.embedding_dim = embedding_dim
        self.attention_rnn_dim = attention_rnn_dim
        
        # Location convolution (tracks attention history)
        self.location_conv = nn.Conv1d(
            in_channels=2,  # 2 for previous attention weights (cumulative and current)
            out_channels=location_filters,
            kernel_size=location_kernel_size,
            padding=(location_kernel_size - 1) // 2,
            bias=False
        )
        
        # Location projection
        self.location_layer = nn.Linear(location_filters, attention_dim, bias=False)
        
        # Query projection (from decoder state)
        self.query_layer = nn.Linear(attention_rnn_dim, attention_dim, bias=False)
        
        # Key projection (from encoder outputs)
        self.key_layer = nn.Linear(embedding_dim, attention_dim, bias=False)
        
        # Value projection (from encoder outputs)
        self.value_layer = nn.Linear(embedding_dim, embedding_dim, bias=False)
        
        # Score projection
        self.score_layer = nn.Linear(attention_dim, 1, bias=False)
        
        # Mask value for padding
        self.mask_value = -1e9
    
    def forward(self, query, keys, values, attention_weights_cum, attention_weights_prev, mask=None):
        """
        Forward pass
        
        Args:
            query: (B, attention_rnn_dim) - Decoder RNN output
            keys: (B, T, embedding_dim) - Encoder outputs
            values: (B, T, embedding_dim) - Encoder outputs (same as keys)
            attention_weights_cum: (B, T) - Cumulative attention weights
            attention_weights_prev: (B, T) - Previous attention weights
            mask: (B, T) - Mask for padding positions
        
        Returns:
            context: (B, embedding_dim) - Context vector
            attention_weights: (B, T) - Attention weights
        """
        batch_size = query.size(0)
        seq_len = keys.size(1)
        
        # Prepare location features
        # Stack cumulative and previous attention weights: (B, 2, T)
        location_features = torch.stack([attention_weights_cum, attention_weights_prev], dim=1)
        
        # Location convolution: (B, 2, T) -> (B, location_filters, T)
        location_conv_output = self.location_conv(location_features)
        
        # Transpose and project: (B, location_filters, T) -> (B, T, attention_dim)
        location_conv_output = location_conv_output.transpose(1, 2)
        location_features = self.location_layer(location_conv_output)  # (B, T, attention_dim)
        
        # Project query: (B, attention_rnn_dim) -> (B, attention_dim)
        query_proj = self.query_layer(query)  # (B, attention_dim)
        
        # Project keys: (B, T, embedding_dim) -> (B, T, attention_dim)
        keys_proj = self.key_layer(keys)  # (B, T, attention_dim)
        
        # Compute attention scores
        # Expand query: (B, attention_dim) -> (B, 1, attention_dim)
        query_expanded = query_proj.unsqueeze(1)  # (B, 1, attention_dim)
        
        # Add location features to keys
        # keys_proj: (B, T, attention_dim), location_features: (B, T, attention_dim)
        # query_expanded: (B, 1, attention_dim)
        attention_scores = self.score_layer(
            torch.tanh(query_expanded + keys_proj + location_features)
        )  # (B, T, 1)
        
        attention_scores = attention_scores.squeeze(-1)  # (B, T)
        
        # Apply mask if provided
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, self.mask_value)
        
        # Softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=1)  # (B, T)
        
        # Compute context vector: weighted sum of values
        # attention_weights: (B, T), values: (B, T, embedding_dim)
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (B, 1, T)
            values  # (B, T, embedding_dim)
        )  # (B, 1, embedding_dim)
        
        context = context.squeeze(1)  # (B, embedding_dim)
        
        return context, attention_weights

