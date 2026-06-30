import os

train_path = r"C:\Multimodal-emotion-recognition\Data\FER2013_image_dataset\train"

for emotion in os.listdir(train_path):
    emotion_path = os.path.join(train_path, emotion)

    if os.path.isdir(emotion_path):
        count = len(os.listdir(emotion_path))
        print(f"{emotion}: {count} images")