import os
import librosa
import numpy as np

DATA_PATH = r"C:\Multimodal-emotion-recognition\Data\Audio_RAVDESS_dataset"

emotion_map = {
    "01": 0,  # neutral
    "02": 1,  # calm
    "03": 2,  # happy
    "04": 3,  # sad
    "05": 4,  # angry
    "06": 5,  # fearful
    "07": 6,  # disgust
    "08": 7   # surprised
}

X = []
y = []

for actor in os.listdir(DATA_PATH):

    actor_path = os.path.join(DATA_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if not file.endswith(".wav"):
            continue

        file_path = os.path.join(actor_path, file)

        # Get emotion label
        emotion_id = file.split("-")[2]
        label = emotion_map[emotion_id]

        # Load audio
        signal, sr = librosa.load(file_path, sr=22050)

        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=sr,
            n_mfcc=40
        )

        # Fixed-length vector
        mfcc_mean = np.mean(mfcc.T, axis=0)

        X.append(mfcc_mean)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Number of classes:", len(np.unique(y)))