"""
Autoregressive Decoder for Tacotron2
Includes prenet, decoder LSTM, linear projections, stop token prediction, and postnet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Prenet(nn.Module):
    """
    Prenet: 2× FC layers with dropout
    """
    
    def __init__(self, in_dim=80, prenet_dim=256, dropout=0.5):
        super(Prenet, self).__init__()
        self.layers = nn.ModuleList([
            nn.Linear(in_dim, prenet_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prenet_dim, prenet_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Postnet(nn.Module):
    """
    Postnet: 5× Conv1D layers for post-processing mel-spectrograms
    """
    
    def __init__(self, n_mels=80, postnet_dim=512, postnet_kernel=5, postnet_n_convolutions=5):
        super(Postnet, self).__init__()
        
        self.convolutions = nn.ModuleList()
        
        # First 4 convolutions: (n_mels -> postnet_dim -> postnet_dim -> postnet_dim -> postnet_dim)
        for i in range(postnet_n_convolutions - 1):
            in_channels = n_mels if i == 0 else postnet_dim
            self.convolutions.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, postnet_dim, postnet_kernel,
                             padding=(postnet_kernel - 1) // 2),
                    nn.BatchNorm1d(postnet_dim),
                    nn.Tanh(),
                    nn.Dropout(0.5)
                )
            )
        
        # Last convolution: (postnet_dim -> n_mels)
        self.convolutions.append(
            nn.Sequential(
                nn.Conv1d(postnet_dim, n_mels, postnet_kernel,
                         padding=(postnet_kernel - 1) // 2),
                nn.BatchNorm1d(n_mels),
                nn.Dropout(0.5)
            )
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, n_mels, T) - Mel-spectrogram
        
        Returns:
            output: (B, n_mels, T) - Post-processed mel-spectrogram
        """
        for conv in self.convolutions:
            x = conv(x)
        return x


class Decoder(nn.Module):
    """
    Autoregressive Decoder with prenet, LSTM, attention, and postnet
    """
    
    def __init__(self, n_mels=80, embedding_dim=512, attention_rnn_dim=1024,
                 decoder_rnn_dim=1024, prenet_dim=256, postnet_dim=512,
                 attention_dim=128, max_decoder_steps=1000, gate_threshold=0.5,
                 p_attention_dropout=0.1, p_decoder_dropout=0.1):
        """
        Args:
            n_mels: Number of mel bins
            embedding_dim: Encoder output dimension
            attention_rnn_dim: Attention RNN hidden size
            decoder_rnn_dim: Decoder RNN hidden size
            prenet_dim: Prenet dimension
            postnet_dim: Postnet dimension
            attention_dim: Attention dimension
            max_decoder_steps: Maximum decoder steps during inference
            gate_threshold: Threshold for stop token
            p_attention_dropout: Dropout for attention RNN
            p_decoder_dropout: Dropout for decoder RNN
        """
        super(Decoder, self).__init__()
        
        self.n_mels = n_mels
        self.embedding_dim = embedding_dim
        self.attention_rnn_dim = attention_rnn_dim
        self.decoder_rnn_dim = decoder_rnn_dim
        self.max_decoder_steps = max_decoder_steps
        self.gate_threshold = gate_threshold
        
        # Prenet
        self.prenet = Prenet(n_mels, prenet_dim)
        
        # Attention RNN (first LSTM layer)
        self.attention_rnn = nn.LSTMCell(
            prenet_dim + embedding_dim,  # prenet output + context
            attention_rnn_dim
        )
        
        # Attention mechanism (will be passed from outside)
        # We'll handle attention separately in Tacotron2
        
        # Decoder RNN (second LSTM layer)
        self.decoder_rnn = nn.LSTMCell(
            attention_rnn_dim + embedding_dim,  # attention RNN output + context
            decoder_rnn_dim
        )
        
        # Linear projection to mel bins
        self.mel_projection = nn.Linear(
            decoder_rnn_dim + embedding_dim,  # decoder RNN output + context
            n_mels
        )
        
        # Stop token prediction head
        self.stop_projection = nn.Linear(
            decoder_rnn_dim + embedding_dim,  # decoder RNN output + context
            1
        )
        
        # Postnet
        self.postnet = Postnet(n_mels, postnet_dim)
        
        # Dropout layers
        self.attention_dropout = nn.Dropout(p_attention_dropout)
        self.decoder_dropout = nn.Dropout(p_decoder_dropout)
    
    def forward(self, encoder_outputs, mels, attention_mechanism, memory=None):
        """
        Forward pass with teacher forcing
        
        Args:
            encoder_outputs: (B, T, embedding_dim) - Encoder outputs
            mels: (B, n_mels, T) - Ground truth mel-spectrograms (for teacher forcing)
            attention_mechanism: LocationSensitiveAttention instance
            memory: Optional decoder state from previous step
        
        Returns:
            mel_outputs: (B, n_mels, T) - Predicted mel-spectrograms
            mel_outputs_postnet: (B, n_mels, T) - Post-processed mel-spectrograms
            stop_outputs: (B, T) - Stop token predictions
            alignments: (B, T, T_encoder) - Attention alignments
        """
        batch_size = encoder_outputs.size(0)
        max_len = mels.size(2)  # T (time steps)
        
        # Initialize decoder states
        if memory is None:
            attention_hidden = torch.zeros(batch_size, self.attention_rnn_dim, 
                                          device=encoder_outputs.device)
            attention_cell = torch.zeros(batch_size, self.attention_rnn_dim,
                                        device=encoder_outputs.device)
            decoder_hidden = torch.zeros(batch_size, self.decoder_rnn_dim,
                                       device=encoder_outputs.device)
            decoder_cell = torch.zeros(batch_size, self.decoder_rnn_dim,
                                     device=encoder_outputs.device)
        else:
            attention_hidden, attention_cell, decoder_hidden, decoder_cell = memory
        
        # Initialize attention weights
        attention_weights_cum = torch.zeros(batch_size, encoder_outputs.size(1),
                                           device=encoder_outputs.device)
        attention_weights_prev = torch.zeros(batch_size, encoder_outputs.size(1),
                                            device=encoder_outputs.device)
        
        # Initialize outputs
        mel_outputs = []
        mel_outputs_postnet = []
        stop_outputs = []
        alignments = []
        
        # Get first input (all zeros or start token)
        decoder_input = torch.zeros(batch_size, self.n_mels, device=encoder_outputs.device)
        
        # Initialize context (will be updated in first iteration)
        context = torch.zeros(batch_size, self.embedding_dim, device=encoder_outputs.device)
        
        # Process each time step
        for t in range(max_len):
            # Prenet
            prenet_output = self.prenet(decoder_input)  # (B, prenet_dim)
            
            # Attention RNN
            attention_rnn_input = torch.cat([prenet_output, context], dim=1)
            attention_hidden, attention_cell = self.attention_rnn(
                attention_rnn_input, (attention_hidden, attention_cell)
            )
            attention_hidden = self.attention_dropout(attention_hidden)
            
            # Attention mechanism
            context, attention_weights = attention_mechanism(
                attention_hidden, encoder_outputs, encoder_outputs,
                attention_weights_cum, attention_weights_prev
            )
            alignments.append(attention_weights)
            
            # Update cumulative attention weights
            attention_weights_cum = attention_weights_cum + attention_weights
            attention_weights_prev = attention_weights
            
            # Decoder RNN
            decoder_rnn_input = torch.cat([attention_hidden, context], dim=1)
            decoder_hidden, decoder_cell = self.decoder_rnn(
                decoder_rnn_input, (decoder_hidden, decoder_cell)
            )
            decoder_hidden = self.decoder_dropout(decoder_hidden)
            
            # Project to mel bins
            mel_input = torch.cat([decoder_hidden, context], dim=1)
            mel_output = self.mel_projection(mel_input)  # (B, n_mels)
            mel_outputs.append(mel_output)
            
            # Stop token prediction
            stop_input = torch.cat([decoder_hidden, context], dim=1)
            stop_output = self.stop_projection(stop_input)  # (B, 1)
            stop_outputs.append(stop_output.squeeze(-1))
            
            # Postnet (apply to mel output)
            mel_output_expanded = mel_output.unsqueeze(2)  # (B, n_mels, 1)
            mel_postnet = self.postnet(mel_output_expanded)  # (B, n_mels, 1)
            mel_outputs_postnet.append(mel_postnet.squeeze(2))
            
            # Teacher forcing: use ground truth mel for next step
            decoder_input = mels[:, :, t]  # (B, n_mels)
        
        # Stack outputs
        mel_outputs = torch.stack(mel_outputs, dim=2)  # (B, n_mels, T)
        mel_outputs_postnet = torch.stack(mel_outputs_postnet, dim=2)  # (B, n_mels, T)
        stop_outputs = torch.stack(stop_outputs, dim=1)  # (B, T)
        alignments = torch.stack(alignments, dim=1)  # (B, T, T_encoder)
        
        # Residual connection for postnet
        mel_outputs_postnet = mel_outputs + mel_outputs_postnet
        
        return mel_outputs, mel_outputs_postnet, stop_outputs, alignments

