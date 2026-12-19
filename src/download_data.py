"""Tải 2 bộ dữ liệu Kaggle vào data/raw/ (roadmap mục 2.1).
Cần: pip install kaggle và file kaggle.json trong ~/.kaggle/ (Windows: C:\\Users\\<tên>\\.kaggle\\).
Chạy: python -m src.download_data"""
import subprocess

from src.config import BOOKING_CSV, RAW_DIR, REVIEW_CSV

DATASETS = {"jessemostipak/hotel-booking-demand": BOOKING_CSV,
            "andrewmvd/trip-advisor-hotel-reviews": REVIEW_CSV}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ref, path in DATASETS.items():
        if path.exists():
            print(f"Đã có {path.name}, bỏ qua")
            continue
        subprocess.run(["kaggle", "datasets", "download", "-d", ref, "-p", str(RAW_DIR), "--unzip"], check=True)


if __name__ == "__main__":
    main()
