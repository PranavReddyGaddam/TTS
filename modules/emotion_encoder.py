"""
Emotion-Conditioned Encoder for Tacotron2
Includes character embeddings, convolutional layers, BiLSTM, and emotion conditioning
"""

import torch
import torch.nn as nn


class EmotionEncoder(nn.Module):
    """
    Encoder with emotion conditioning
    Architecture:
    - Character embeddings
    - 3× Conv1D layers
    - BiLSTM (256 hidden × 2 directions = 512 output)
    - Emotion embedding (5 emotions → 512 dim)
    - Emotion broadcasting and addition to encoder outputs
    """
    
    def __init__(self, n_symbols=256, embedding_dim=512, encoder_lstm_hidden=256, 
                 n_emotions=5, encoder_conv_kernel=5, encoder_conv_channels=512):
        """
        Args:
            n_symbols: Number of input symbols (characters)
            embedding_dim: Embedding dimension
            encoder_lstm_hidden: Hidden size for encoder LSTM
            n_emotions: Number of emotion classes
            encoder_conv_kernel: Kernel size for convolutional layers
            encoder_conv_channels: Number of channels in convolutional layers
        """
        super(EmotionEncoder, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.encoder_lstm_hidden = encoder_lstm_hidden
        
        # Character embeddings
        self.embedding = nn.Embedding(n_symbols, embedding_dim)
        
        # 3× Conv1D layers with batch normalization
        self.convolutions = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embedding_dim, encoder_conv_channels, encoder_conv_kernel, 
                         padding=(encoder_conv_kernel - 1) // 2),
                nn.BatchNorm1d(encoder_conv_channels),
                nn.ReLU(),
                nn.Dropout(0.5)
            ),
            nn.Sequential(
                nn.Conv1d(encoder_conv_channels, encoder_conv_channels, encoder_conv_kernel,
                         padding=(encoder_conv_kernel - 1) // 2),
                nn.BatchNorm1d(encoder_conv_channels),
                nn.ReLU(),
                nn.Dropout(0.5)
            ),
            nn.Sequential(
                nn.Conv1d(encoder_conv_channels, embedding_dim, encoder_conv_kernel,
                         padding=(encoder_conv_kernel - 1) // 2),
                nn.BatchNorm1d(embedding_dim),
                nn.ReLU(),
                nn.Dropout(0.5)
            )
        ])
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            embedding_dim,
            encoder_lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # Emotion embedding layer
        self.emotion_embedding = nn.Embedding(n_emotions, embedding_dim)
    
    def forward(self, text_input, text_lengths, emotions):
        """
        Forward pass
        
        Args:
            text_input: (B, T) - Character indices
            text_lengths: (B,) - Actual lengths of sequences
            emotions: (B,) - Emotion indices
        
        Returns:
            encoder_outputs: (B, T, 512) - Encoder outputs with emotion conditioning
        """
        # Character embeddings: (B, T) -> (B, T, embedding_dim)
        embedded = self.embedding(text_input)  # (B, T, 512)
        
        # Transpose for Conv1d: (B, T, embedding_dim) -> (B, embedding_dim, T)
        x = embedded.transpose(1, 2)
        
        # Apply 3× Conv1D layers
        for conv in self.convolutions:
            x = conv(x)
        
        # Transpose back: (B, embedding_dim, T) -> (B, T, embedding_dim)
        x = x.transpose(1, 2)
        
        # Pack sequences for LSTM
        packed = nn.utils.rnn.pack_padded_sequence(
            x, text_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM: (B, T, embedding_dim) -> (B, T, encoder_lstm_hidden * 2)
        # Since bidirectional LSTM has hidden_size * 2 = 256 * 2 = 512
        lstm_outputs, _ = self.lstm(packed)
        
        # Unpack sequences
        encoder_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            lstm_outputs, batch_first=True
        )
        
        # encoder_outputs shape: (B, T, 512)
        
        # Emotion conditioning
        # Get emotion embeddings: (B,) -> (B, 512)
        emotion_emb = self.emotion_embedding(emotions)  # (B, 512)
        
        # Broadcast emotion embedding: (B, 512) -> (B, 1, 512) -> (B, T, 512)
        emotion_emb = emotion_emb.unsqueeze(1).expand(-1, encoder_outputs.size(1), -1)
        
        # Add emotion embedding to encoder outputs
        encoder_outputs = encoder_outputs + emotion_emb  # (B, T, 512)
        
        return encoder_outputs

