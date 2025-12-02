"""
Data loader for Emotion-Conditioned Tacotron2 TTS
Supports LJSpeech (neutral) and EmoV-DB (emotional) datasets
"""

import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import soundfile as sf
from pathlib import Path


class TTSDataset(Dataset):
    """
    Dataset class for loading LJSpeech and EmoV-DB data
    """
    
    def __init__(self, ljspeech_root=None, emovdb_root=None, sampling_rate=22050, 
                 n_fft=1024, hop_length=256, n_mels=80):
        """
        Args:
            ljspeech_root: Path to LJSpeech dataset root
            emovdb_root: Path to EmoV-DB dataset root
            sampling_rate: Audio sampling rate
            n_fft: FFT window size
            hop_length: Hop length for STFT
            n_mels: Number of mel filterbanks
        """
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        
        # Emotion mapping
        self.emotion_map = {
            'neutral': 0,
            'amused': 1,
            'angry': 2,
            'disgusted': 3,
            'sleepy': 4
        }
        
        # Character to index mapping (ASCII 32-126)
        self.char_to_idx = {chr(i): i - 32 for i in range(32, 127)}
        self.char_to_idx['<pad>'] = 0
        self.char_to_idx['<unk>'] = 0
        
        self.samples = []
        
        # Load LJSpeech dataset
        if ljspeech_root and os.path.exists(ljspeech_root):
            self._load_ljspeech(ljspeech_root)
        
        # Load EmoV-DB dataset
        if emovdb_root and os.path.exists(emovdb_root):
            self._load_emovdb(emovdb_root)
        
        if len(self.samples) == 0:
            raise ValueError("No samples found! Please check dataset paths.")
    
    def _load_ljspeech(self, root):
        """Load LJSpeech dataset (all neutral emotion)"""
        metadata_path = os.path.join(root, 'metadata.csv')
        wavs_dir = os.path.join(root, 'wavs')
        
        if not os.path.exists(metadata_path):
            print(f"Warning: metadata.csv not found at {metadata_path}")
            return
        
        if not os.path.exists(wavs_dir):
            print(f"Warning: wavs directory not found at {wavs_dir}")
            return
        
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter='|')
                for row in reader:
                    if len(row) < 2:
                        continue
                    
                    wav_filename = row[0]
                    text = row[1].strip()
                    
                    wav_path = os.path.join(wavs_dir, f"{wav_filename}.wav")
                    
                    if os.path.exists(wav_path) and text:
                        self.samples.append({
                            'audio_path': wav_path,
                            'text': text,
                            'emotion': 0  # neutral
                        })
        except Exception as e:
            print(f"Error loading LJSpeech: {e}")
    
    def _load_emovdb(self, root):
        """Load EmoV-DB dataset (multiple emotions)"""
        # EmoV-DB structure can be:
        # Option 1: root/speaker_emotion/*.wav (e.g., bea_Amused/, bea_Angry/)
        # Option 2: root/speaker/emotion/*.wav (reorganized structure)
        # Emotions: neutral, amused, angry, disgusted, sleepy
        
        for item in os.listdir(root):
            item_path = os.path.join(root, item)
            if not os.path.isdir(item_path):
                continue
            
            # Check if it's speaker_emotion format (e.g., bea_Amused)
            if '_' in item:
                parts = item.split('_', 1)  # Split on first underscore only
                if len(parts) == 2:
                    speaker, emotion_name = parts
                    emotion_name = emotion_name.lower()
                    
                    # Map emotion name to emotion ID
                    if emotion_name not in self.emotion_map:
                        continue
                    
                    emotion_id = self.emotion_map[emotion_name]
                    
                    # Load all WAV files in this folder
                    for wav_file in os.listdir(item_path):
                        if not wav_file.endswith('.wav'):
                            continue
                        
                        wav_path = os.path.join(item_path, wav_file)
                        
                        # Try to extract text from filename or use placeholder
                        # EmoV-DB may not have text transcriptions, so we'll use filename
                        text = wav_file.replace('.wav', '').replace('_', ' ')
                        
                        self.samples.append({
                            'audio_path': wav_path,
                            'text': text,
                            'emotion': emotion_id
                        })
            else:
                # Try nested structure: root/speaker/emotion/
                speaker_path = item_path
                for emotion_dir in os.listdir(speaker_path):
                    emotion_path = os.path.join(speaker_path, emotion_dir)
                    if not os.path.isdir(emotion_path):
                        continue
                    
                    # Map emotion folder name to emotion ID (handle both cases)
                    emotion_name_lower = emotion_dir.lower()
                    
                    # Handle capitalized emotion names
                    emotion_mapping = {
                        'amused': 'amused',
                        'angry': 'angry',
                        'disgusted': 'disgusted',
                        'disgust': 'disgusted',
                        'neutral': 'neutral',
                        'sleepy': 'sleepy'
                    }
                    
                    emotion_name_normalized = emotion_mapping.get(emotion_name_lower)
                    if emotion_name_normalized is None:
                        continue
                    
                    if emotion_name_normalized not in self.emotion_map:
                        continue
                    
                    emotion_id = self.emotion_map[emotion_name_normalized]
                    
                    # Load all WAV files in this emotion folder
                    for wav_file in os.listdir(emotion_path):
                        if not wav_file.endswith('.wav'):
                            continue
                        
                        wav_path = os.path.join(emotion_path, wav_file)
                        
                        # Try to extract text from filename or use placeholder
                        text = wav_file.replace('.wav', '').replace('_', ' ')
                        
                        self.samples.append({
                            'audio_path': wav_path,
                            'text': text,
                            'emotion': emotion_id
                        })
    
    def _text_to_sequence(self, text):
        """Convert text to integer sequence"""
        text = text.lower()
        sequence = []
        for char in text:
            idx = self.char_to_idx.get(char, 0)  # 0 for unknown
            sequence.append(idx)
        return sequence
    
    def _load_audio(self, audio_path):
        """Load and preprocess audio file"""
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=self.sampling_rate)
            
            # Check for invalid audio
            if len(audio) == 0:
                raise ValueError("Empty audio file")
            
            if np.isnan(audio).any() or np.isinf(audio).any():
                raise ValueError("Invalid audio values (NaN/Inf)")
            
            return audio
        except Exception as e:
            raise ValueError(f"Error loading audio {audio_path}: {e}")
    
    def _mel_spectrogram(self, audio):
        """Extract mel-spectrogram from audio"""
        try:
            # Compute mel-spectrogram
            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sampling_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels
            )
            
            # Convert to dB
            mel = librosa.power_to_db(mel, ref=np.max)
            
            # Normalize to roughly [0, 1]
            mel = (mel + 100) / 100
            
            # Check for NaN values
            if np.isnan(mel).any():
                raise ValueError("NaN values in mel-spectrogram")
            
            return mel.astype(np.float32)
        except Exception as e:
            raise ValueError(f"Error computing mel-spectrogram: {e}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get a single sample"""
        sample = self.samples[idx]
        
        try:
            # Load audio
            audio = self._load_audio(sample['audio_path'])
            
            # Extract mel-spectrogram
            mel = self._mel_spectrogram(audio)
            
            # Convert text to sequence
            text_seq = self._text_to_sequence(sample['text'])
            
            if len(text_seq) == 0:
                raise ValueError("Empty text sequence")
            
            return {
                'text': text_seq,
                'text_length': len(text_seq),
                'mel': mel,
                'mel_length': mel.shape[1],
                'emotion': sample['emotion']
            }
        except Exception as e:
            # Return a fallback sample on error
            print(f"Error processing sample {idx}: {e}")
            # Return a minimal valid sample
            return {
                'text': [0],
                'text_length': 1,
                'mel': np.zeros((self.n_mels, 100), dtype=np.float32),
                'mel_length': 100,
                'emotion': 0
            }


def collate_fn(batch):
    """
    Custom collate function for variable-length sequences
    Pads sequences to the maximum length in the batch
    """
    # Separate batch components
    texts = [item['text'] for item in batch]
    text_lengths = torch.tensor([item['text_length'] for item in batch], dtype=torch.long)
    mels = [item['mel'] for item in batch]
    mel_lengths = torch.tensor([item['mel_length'] for item in batch], dtype=torch.long)
    emotions = torch.tensor([item['emotion'] for item in batch], dtype=torch.long)
    
    # Find maximum lengths
    max_text_len = max(text_lengths).item()
    max_mel_len = max(mel_lengths).item()
    
    # Pad texts
    padded_texts = []
    for text in texts:
        padded = text + [0] * (max_text_len - len(text))
        padded_texts.append(padded)
    
    # Pad mels (shape: n_mels x time)
    padded_mels = []
    for mel in mels:
        # mel shape is (n_mels, time)
        pad_width = max_mel_len - mel.shape[1]
        if pad_width > 0:
            mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
        padded_mels.append(mel)
    
    # Convert to tensors
    texts_tensor = torch.tensor(padded_texts, dtype=torch.long)
    mels_tensor = torch.tensor(np.stack(padded_mels), dtype=torch.float32)
    
    return {
        'texts': texts_tensor,           # (B, max_text_len)
        'text_lengths': text_lengths,     # (B,)
        'mels': mels_tensor,              # (B, n_mels, max_mel_len)
        'mel_lengths': mel_lengths,       # (B,)
        'emotions': emotions              # (B,)
    }


if __name__ == "__main__":
    # Test the dataset and dataloader
    from torch.utils.data import DataLoader
    
    # Create dataset (update paths as needed)
    dataset = TTSDataset(
        ljspeech_root="data/LJSpeech",
        emovdb_root="data/EmoV-DB"
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Create dataloader
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn, shuffle=True)
    
    # Get a batch
    batch = next(iter(loader))
    
    # Print shapes
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"{k}: {v.shape}")
        else:
            print(f"{k}: {v}")
    
    print("\nDataset test completed successfully!")

