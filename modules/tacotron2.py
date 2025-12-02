"""
Full Tacotron2 Model Integration
Combines encoder, attention, and decoder
"""

import torch
import torch.nn as nn
from .emotion_encoder import EmotionEncoder
from .attention import LocationSensitiveAttention
from .decoder import Decoder


class Tacotron2(nn.Module):
    """
    Full Tacotron2 model with emotion conditioning
    """
    
    def __init__(self, n_symbols=256, embedding_dim=512, n_emotions=5,
                 encoder_lstm_hidden=256, decoder_lstm_hidden=1024,
                 n_mels=80, attention_dim=128, attention_rnn_dim=1024,
                 prenet_dim=256, postnet_dim=512, max_decoder_steps=1000,
                 gate_threshold=0.5):
        """
        Args:
            n_symbols: Number of input symbols
            embedding_dim: Embedding dimension
            n_emotions: Number of emotion classes
            encoder_lstm_hidden: Encoder LSTM hidden size
            decoder_lstm_hidden: Decoder LSTM hidden size
            n_mels: Number of mel bins
            attention_dim: Attention dimension
            attention_rnn_dim: Attention RNN dimension
            prenet_dim: Prenet dimension
            postnet_dim: Postnet dimension
            max_decoder_steps: Maximum decoder steps during inference
            gate_threshold: Threshold for stop token
        """
        super(Tacotron2, self).__init__()
        
        self.n_mels = n_mels
        self.max_decoder_steps = max_decoder_steps
        self.gate_threshold = gate_threshold
        
        # Encoder
        self.encoder = EmotionEncoder(
            n_symbols=n_symbols,
            embedding_dim=embedding_dim,
            encoder_lstm_hidden=encoder_lstm_hidden,
            n_emotions=n_emotions
        )
        
        # Attention mechanism
        self.attention = LocationSensitiveAttention(
            attention_dim=attention_dim,
            attention_rnn_dim=attention_rnn_dim,
            embedding_dim=embedding_dim
        )
        
        # Decoder
        self.decoder = Decoder(
            n_mels=n_mels,
            embedding_dim=embedding_dim,
            attention_rnn_dim=attention_rnn_dim,
            decoder_rnn_dim=decoder_lstm_hidden,
            prenet_dim=prenet_dim,
            postnet_dim=postnet_dim,
            attention_dim=attention_dim,
            max_decoder_steps=max_decoder_steps,
            gate_threshold=gate_threshold
        )
    
    def forward(self, texts, text_lengths, emotions, mels=None, mel_lengths=None):
        """
        Forward pass
        
        Args:
            texts: (B, T_text) - Input text sequences
            text_lengths: (B,) - Text sequence lengths
            emotions: (B,) - Emotion indices
            mels: (B, n_mels, T_mel) - Ground truth mel-spectrograms (for training)
            mel_lengths: (B,) - Mel sequence lengths (for training)
        
        Returns:
            If training (mels provided):
                mel_outputs: (B, n_mels, T) - Predicted mel-spectrograms
                mel_outputs_postnet: (B, n_mels, T) - Post-processed mel-spectrograms
                stop_outputs: (B, T) - Stop token predictions
                alignments: (B, T, T_text) - Attention alignments
            
            If inference (mels not provided):
                mel_outputs_postnet: (B, n_mels, T) - Generated mel-spectrograms
                alignments: (B, T, T_text) - Attention alignments
        """
        # Encoder
        encoder_outputs = self.encoder(texts, text_lengths, emotions)  # (B, T_text, embedding_dim)
        
        if self.training and mels is not None:
            # Training mode: teacher forcing
            mel_outputs, mel_outputs_postnet, stop_outputs, alignments = self.decoder(
                encoder_outputs, mels, self.attention
            )
            return mel_outputs, mel_outputs_postnet, stop_outputs, alignments
        else:
            # Inference mode: autoregressive generation
            return self._inference(encoder_outputs, text_lengths)
    
    def _inference(self, encoder_outputs, text_lengths):
        """
        Autoregressive inference
        
        Args:
            encoder_outputs: (B, T_text, embedding_dim) - Encoder outputs
            text_lengths: (B,) - Text sequence lengths
        
        Returns:
            mel_outputs_postnet: (B, n_mels, T) - Generated mel-spectrograms
            alignments: (B, T, T_text) - Attention alignments
        """
        batch_size = encoder_outputs.size(0)
        device = encoder_outputs.device
        
        # Initialize decoder states
        attention_hidden = torch.zeros(batch_size, self.decoder.attention_rnn_dim, device=device)
        attention_cell = torch.zeros(batch_size, self.decoder.attention_rnn_dim, device=device)
        decoder_hidden = torch.zeros(batch_size, self.decoder.decoder_rnn_dim, device=device)
        decoder_cell = torch.zeros(batch_size, self.decoder.decoder_rnn_dim, device=device)
        
        # Initialize attention weights
        attention_weights_cum = torch.zeros(batch_size, encoder_outputs.size(1), device=device)
        attention_weights_prev = torch.zeros(batch_size, encoder_outputs.size(1), device=device)
        
        # Initialize context
        context = torch.zeros(batch_size, encoder_outputs.size(-1), device=device)
        
        # Initialize outputs
        mel_outputs = []
        mel_outputs_postnet = []
        alignments = []
        
        # Get first input (zeros)
        decoder_input = torch.zeros(batch_size, self.n_mels, device=device)
        
        # Autoregressive generation
        for t in range(self.max_decoder_steps):
            # Prenet
            prenet_output = self.decoder.prenet(decoder_input)  # (B, prenet_dim)
            
            # Attention RNN
            attention_rnn_input = torch.cat([prenet_output, context], dim=1)
            attention_hidden, attention_cell = self.decoder.attention_rnn(
                attention_rnn_input, (attention_hidden, attention_cell)
            )
            attention_hidden = self.decoder.attention_dropout(attention_hidden)
            
            # Attention mechanism
            context, attention_weights = self.attention(
                attention_hidden, encoder_outputs, encoder_outputs,
                attention_weights_cum, attention_weights_prev
            )
            alignments.append(attention_weights)
            
            # Update cumulative attention weights
            attention_weights_cum = attention_weights_cum + attention_weights
            attention_weights_prev = attention_weights
            
            # Decoder RNN
            decoder_rnn_input = torch.cat([attention_hidden, context], dim=1)
            decoder_hidden, decoder_cell = self.decoder.decoder_rnn(
                decoder_rnn_input, (decoder_hidden, decoder_cell)
            )
            decoder_hidden = self.decoder.decoder_dropout(decoder_hidden)
            
            # Project to mel bins
            mel_input = torch.cat([decoder_hidden, context], dim=1)
            mel_output = self.decoder.mel_projection(mel_input)  # (B, n_mels)
            mel_outputs.append(mel_output)
            
            # Stop token prediction
            stop_input = torch.cat([decoder_hidden, context], dim=1)
            stop_output = self.decoder.stop_projection(stop_input)  # (B, 1)
            
            # Check if we should stop (all sequences have stop token)
            stop_prob = torch.sigmoid(stop_output).squeeze(-1)  # (B,)
            if torch.all(stop_prob > self.gate_threshold):
                break
            
            # Postnet
            mel_output_expanded = mel_output.unsqueeze(2)  # (B, n_mels, 1)
            mel_postnet = self.decoder.postnet(mel_output_expanded)  # (B, n_mels, 1)
            mel_outputs_postnet.append(mel_postnet.squeeze(2))
            
            # Use predicted mel for next step (autoregressive)
            decoder_input = mel_output
        
        # Stack outputs
        if len(mel_outputs) > 0:
            mel_outputs = torch.stack(mel_outputs, dim=2)  # (B, n_mels, T)
            mel_outputs_postnet = torch.stack(mel_outputs_postnet, dim=2)  # (B, n_mels, T)
            alignments = torch.stack(alignments, dim=1)  # (B, T, T_text)
            
            # Residual connection for postnet
            mel_outputs_postnet = mel_outputs + mel_outputs_postnet
        else:
            # Fallback if no outputs generated
            mel_outputs = torch.zeros(batch_size, self.n_mels, 1, device=device)
            mel_outputs_postnet = torch.zeros(batch_size, self.n_mels, 1, device=device)
            alignments = torch.zeros(batch_size, 1, encoder_outputs.size(1), device=device)
        
        return mel_outputs_postnet, alignments

