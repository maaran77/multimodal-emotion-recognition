import librosa
import numpy as np

# Path to one sample audio file
audio_path = r"C:\Multimodal-emotion-recognition\Data\Audio_RAVDESS_dataset\Actor_01\03-01-01-01-01-01-01.wav"

# Load audio
signal, sr = librosa.load(audio_path, sr=22050)

print("Signal shape:", signal.shape)
print("Sample rate:", sr)

# Extract 40 MFCC features
mfcc = librosa.feature.mfcc(
    y=signal,
    sr=sr,
    n_mfcc=40
)

print("MFCC shape:", mfcc.shape)

# Convert variable-length MFCCs to a fixed-size feature vector
mfcc_mean = np.mean(mfcc.T, axis=0)

print("MFCC mean shape:", mfcc_mean.shape)
print("First 5 coefficients:")
print(mfcc_mean[:5])