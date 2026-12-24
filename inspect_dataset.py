
from pathlib import Path
from collections import Counter

ROOT = Path(r"C:\Users\dell\Desktop\EcoTrack-Dataset\dataset")

CLASS_NAMES = {
    0: "Plastic",
    1: "Paper",
    2: "Metal",
    3: "Organic",
    4: "E-waste",
    5: "Glass",
    6: "Trash"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("=" * 60)
print("ECOTRACK DATASET INSPECTION")
print("=" * 60)

if not ROOT.exists():
    print("ERROR: Dataset folder not found:", ROOT)
    raise SystemExit

total_counts = Counter()
image_counts = Counter()
missing_labels = []
empty_labels = []
invalid_lines = []
invalid_ids = []
total_images = 0
total_label_files = 0

for split in ["train", "val", "test"]:

    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    if not image_dir.exists():
        image_dir = ROOT / split / "images"
        label_dir = ROOT / split / "labels"

    print("\n" + "-" * 50)
    print("SPLIT:", split.upper())

    if not image_dir.exists():
        print("Image folder not found.")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    total_images += len(images)
    print("Images:", len(images))

    if not label_dir.exists():
        print("Label folder not found:", label_dir)
        missing_labels.extend(str(p) for p in images)
        continue

    for img in images:

        label_file = label_dir / (img.stem + ".txt")

        if not label_file.exists():
            missing_labels.append(str(img))
            continue

        total_label_files += 1
        content = label_file.read_text(encoding="utf-8").strip()

        if not content:
            empty_labels.append(str(label_file))
            continue

        classes_in_image = set()

        for line_number, line in enumerate(content.splitlines(), 1):
            parts = line.split()

            if len(parts) != 5:
                invalid_lines.append((str(label_file), line_number, line))
                continue

            try:
                class_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                invalid_lines.append((str(label_file), line_number, line))
                continue

            if class_id not in CLASS_NAMES:
                invalid_ids.append((str(label_file), line_number, class_id))
                continue

            if not all(0 <= x <= 1 for x in coords):
                invalid_lines.append((str(label_file), line_number, line))
                continue

            total_counts[class_id] += 1
            classes_in_image.add(class_id)

        for class_id in classes_in_image:
            image_counts[class_id] += 1

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

print(f"{'Class':<15} {'ID':<5} {'Objects':<12} {'Images':<10}")
print("-" * 45)

for class_id, name in CLASS_NAMES.items():
    print(
        f"{name:<15} {class_id:<5} "
        f"{total_counts[class_id]:<12} "
        f"{image_counts[class_id]:<10}"
    )

print("\n" + "=" * 60)
print("METAL VS GLASS")
print("=" * 60)

metal = total_counts[2]
glass = total_counts[5]

print("Metal objects:", metal)
print("Glass objects:", glass)

if metal + glass:
    print("Metal percentage:", round(metal / (metal + glass) * 100, 2), "%")
    print("Glass percentage:", round(glass / (metal + glass) * 100, 2), "%")

print("\n" + "=" * 60)
print("DATASET QUALITY")
print("=" * 60)

print("Total images:", total_images)
print("Label files found:", total_label_files)
print("Images missing labels:", len(missing_labels))
print("Empty label files:", len(empty_labels))
print("Invalid annotation lines:", len(invalid_lines))
print("Invalid class IDs:", len(invalid_ids))

if missing_labels:
    print("\nFirst 10 missing labels:")
    for item in missing_labels[:10]:
        print(item)

if invalid_ids:
    print("\nFirst 10 invalid class IDs:")
    for item in invalid_ids[:10]:
        print(item)

if invalid_lines:
    print("\nFirst 10 invalid annotation lines:")
    for item in invalid_lines[:10]:
        print(item)

print("\nINSPECTION COMPLETED")
