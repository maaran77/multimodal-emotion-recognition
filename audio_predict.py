import torch
import torch.nn as nn
import librosa
import numpy as np


emotion_labels = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised"
]


class AudioNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(40, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 8)
        )

    def forward(self, x):
        return self.net(x)


# Load model
model = AudioNet()
model.load_state_dict(
    torch.load(
        r"C:\Multimodal-emotion-recognition\Source Code\audio_model.pth",
        map_location="cpu"
    )
)

model.eval()


def predict_audio(audio_path):

    signal, sr = librosa.load(audio_path, sr=22050)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    mfcc_mean = np.mean(mfcc.T, axis=0)

    x = torch.tensor(
        mfcc_mean,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        output = model(x)
        pred = torch.argmax(output, dim=1).item()

    return emotion_labels[pred]


if __name__ == "__main__":

    path = input("Enter WAV file path: ")

    emotion = predict_audio(path)

    print("Predicted emotion:", emotion)