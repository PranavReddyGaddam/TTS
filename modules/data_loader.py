"""
Data loader for Emotion-Conditioned Tacotron2 TTS
Supports LJSpeech (neutral) and EmoV-DB (emotional) datasets
"""

import os
import csv
import re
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
                 n_fft=1024, hop_length=256, n_mels=80, mel_cache_dir=None):
        """
        Args:
            ljspeech_root: Path to LJSpeech dataset root
            emovdb_root: Path to EmoV-DB dataset root
            sampling_rate: Audio sampling rate
            n_fft: FFT window size
            hop_length: Hop length for STFT
            n_mels: Number of mel filterbanks
            mel_cache_dir: Path to directory containing pre-computed mel-spectrograms (optional)
                          If provided, will load from cache instead of computing on-the-fly
        """
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.mel_cache_dir = mel_cache_dir
        
        # Check if cache directory exists and has files
        if self.mel_cache_dir:
            if os.path.exists(self.mel_cache_dir):
                cache_files = [f for f in os.listdir(self.mel_cache_dir) if f.endswith('.npy')]
                if cache_files:
                    print(f"✓ Mel-spectrogram cache found: {len(cache_files)} files in {self.mel_cache_dir}")
                else:
                    print(f"⚠ Cache directory exists but is empty: {self.mel_cache_dir}")
                    print("  Will compute mel-spectrograms on-the-fly")
            else:
                print(f"⚠ Cache directory not found: {self.mel_cache_dir}")
                print("  Will compute mel-spectrograms on-the-fly")
        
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
        
        # Load CMU Arctic transcripts if EmoV-DB is provided
        self.cmu_transcripts = {}
        if emovdb_root and os.path.exists(emovdb_root):
            transcript_path = os.path.join(emovdb_root, 'cmuarctic.data')
            if os.path.exists(transcript_path):
                self._load_cmu_transcripts(transcript_path)
        
        # Load LJSpeech dataset
        if ljspeech_root and os.path.exists(ljspeech_root):
            self._load_ljspeech(ljspeech_root)
        
        # Load EmoV-DB dataset
        if emovdb_root and os.path.exists(emovdb_root):
            self._load_emovdb(emovdb_root)
        
        if len(self.samples) == 0:
            raise ValueError("No samples found! Please check dataset paths.")
    
    def _load_cmu_transcripts(self, transcript_path):
        """
        Load CMU Arctic transcript file and create mapping from sentence IDs to text.
        
        Format: ( arctic_a0001 "Text here." )
        """
        print(f"Loading CMU Arctic transcripts from {transcript_path}...")
        
        pattern = r'\(\s*([^\s"]+)\s+"([^"]+)"\s*\)'
        parsed_count = 0
        
        try:
            with open(transcript_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith(';') or line.startswith('#'):
                        continue
                    
                    match = re.match(pattern, line)
                    if match:
                        sentence_id = match.group(1).strip()
                        text = match.group(2).strip()
                        if sentence_id and text:
                            self.cmu_transcripts[sentence_id] = text
                            parsed_count += 1
            
            print(f"Loaded {parsed_count} CMU Arctic transcripts")
        except Exception as e:
            print(f"Warning: Could not load CMU Arctic transcripts: {e}")
            print("EmoV-DB will use filename-based text instead")
    
    def _get_emovdb_transcript(self, wav_filename):
        """
        Extract sentence ID from EmoV-DB filename and map to CMU Arctic transcript.
        
        EmoV-DB filename format: {emotion}_{range}_{sentence_id}.wav
        Example: amused_1-15_0001.wav -> arctic_a0001
        
        Returns transcript text or None if not found
        """
        if not self.cmu_transcripts:
            return None
        
        # Extract sentence ID from filename (e.g., "amused_1-15_0001.wav" -> "0001")
        # Pattern: emotion_range_sentenceID.wav
        parts = wav_filename.replace('.wav', '').split('_')
        if len(parts) < 3:
            return None
        
        sentence_num = parts[-1]  # Last part is the sentence number
        
        # Try different CMU Arctic prefixes (a, b, c, d, etc.)
        # Most EmoV-DB files seem to use 'arctic_a' prefix
        prefixes = ['a', 'b', 'c', 'd', 'e']
        
        for prefix in prefixes:
            arctic_id = f"arctic_{prefix}{sentence_num}"
            if arctic_id in self.cmu_transcripts:
                return self.cmu_transcripts[arctic_id]
        
        # If not found, return None (will fall back to filename-based text)
        return None
    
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
                        
                        # Try to get transcript from CMU Arctic data
                        text = self._get_emovdb_transcript(wav_file)
                        
                        # Fall back to filename-based text if transcript not found
                        if text is None:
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
                        
                        # Try to get transcript from CMU Arctic data
                        text = self._get_emovdb_transcript(wav_file)
                        
                        # Fall back to filename-based text if transcript not found
                        if text is None:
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
        # Try to load from cache first if cache directory is provided
        if self.mel_cache_dir:
            mel_path = os.path.join(self.mel_cache_dir, f"mel_{idx:06d}.npy")
            meta_path = os.path.join(self.mel_cache_dir, f"meta_{idx:06d}.npy")
            
            if os.path.exists(mel_path) and os.path.exists(meta_path):
                try:
                    # Load cached mel-spectrogram
                    mel = np.load(mel_path)
                    
                    # Load cached metadata
                    metadata = np.load(meta_path, allow_pickle=True).item()
                    
                    # Check if text is already a sequence (list) or a string
                    if isinstance(metadata['text'], list):
                        # Already converted to sequence in cache
                        text_seq = metadata['text']
                        text_length = len(text_seq)
                    elif isinstance(metadata['text'], str):
                        # It's a string, convert it
                        text_seq = self._text_to_sequence(metadata['text'])
                        text_length = len(text_seq)
                    else:
                        raise ValueError(f"Unexpected text type in cache: {type(metadata['text'])}")
                    
                    if len(text_seq) == 0:
                        raise ValueError("Empty text sequence")
                    
                    return {
                        'text': text_seq,
                        'text_length': text_length,
                        'mel': mel,
                        'mel_length': metadata['mel_length'],
                        'emotion': metadata['emotion']
                    }
                except Exception as e:
                    # Cache file corrupted or incompatible, fall through to compute on-the-fly
                    print(f"Warning: Failed to load cached sample {idx}: {e}. Computing on-the-fly...")
        
        # Compute on-the-fly (original behavior)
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

