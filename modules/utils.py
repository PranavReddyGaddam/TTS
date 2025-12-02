"""
Audio processing utilities for Tacotron2 TTS
"""

import numpy as np
import librosa


def mel_spectrogram(audio, sampling_rate=22050, n_fft=1024, hop_length=256, n_mels=80):
    """
    Extract mel-spectrogram from audio
    
    Args:
        audio: Audio signal (numpy array)
        sampling_rate: Sample rate
        n_fft: FFT window size
        hop_length: Hop length for STFT
        n_mels: Number of mel filterbanks
    
    Returns:
        mel: Mel-spectrogram (n_mels, time)
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sampling_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    
    # Convert to dB
    mel = librosa.power_to_db(mel, ref=np.max)
    
    # Normalize to roughly [0, 1]
    mel = (mel + 100) / 100
    
    return mel.astype(np.float32)


def audio_normalize(audio):
    """
    Normalize audio to [-1, 1] range
    
    Args:
        audio: Audio signal
    
    Returns:
        normalized_audio: Normalized audio
    """
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    return audio

