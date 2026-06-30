import os

DATA_PATH = r"C:\Multimodal-emotion-recognition\Data\Audio_RAVDESS_dataset"

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

count = 0

for actor in os.listdir(DATA_PATH):

    actor_path = os.path.join(DATA_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if file.endswith(".wav"):

            emotion_id = file.split("-")[2]
            emotion = emotion_map[emotion_id]

            if count < 10:
                print(file, "->", emotion)

            count += 1

print("\nTotal audio files:", count)