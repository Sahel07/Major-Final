import os

label_dir = "dataset/yolo_dataset/labels"

for folder in ["train", "val"]:
    path = os.path.join(label_dir, folder)

    for file in os.listdir(path):
        if file.endswith(".txt"):
            filepath = os.path.join(path, file)

            with open(filepath, "r") as f:
                lines = f.readlines()

            new_lines = []

            for line in lines:
                parts = line.strip().split()

                cls = int(parts[0])

                # shift class IDs (remove first 5 classes)
                new_cls = cls - 5

                if new_cls >= 0:
                    parts[0] = str(new_cls)
                    new_lines.append(" ".join(parts))

            with open(filepath, "w") as f:
                f.write("\n".join(new_lines))

print("Labels fixed successfully.")