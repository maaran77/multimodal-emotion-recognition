import os

data_path = r"C:\Multimodal-emotion-recognition\Data\Audio_RAVDESS_dataset"

actors = sorted(os.listdir(data_path))

print("Number of actor folders:", len(actors))
print("First 5 folders:", actors[:5])

first_actor = os.path.join(data_path, actors[0])
files = os.listdir(first_actor)

print("Number of files in first actor:", len(files))
print("Sample files:")
for f in files[:5]:
    print(f)