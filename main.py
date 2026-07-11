import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# TOPIC 8 - PHÁT HIỆN HÀNH ĐỘNG TRONG VIDEO
# DỮ LIỆU & TIỀN XỬ LÝ - CHẠY TRÊN VS CODE
# ============================================================

VIDEO_DIR = Path("data/videos")
OUTPUT_DIR = Path("output")
PROCESSED_DIR = OUTPUT_DIR / "processed_frames"

OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)


# ============================================================
# 1. TÌM VIDEO
# ============================================================

def find_videos(video_dir):
    video_extensions = ["*.avi", "*.mp4", "*.mov", "*.mkv"]
    video_paths = []

    for ext in video_extensions:
        video_paths.extend(video_dir.rglob(ext))

    return sorted(video_paths)


# ============================================================
# 2. PARSE TÊN FILE
# ============================================================

def parse_video_name(video_path):
    filename = Path(video_path).stem.lower()
    parts = filename.replace("-", "_").split("_")

    person = parts[0] if len(parts) > 0 else "unknown"
    action = "_".join(parts[1:]) if len(parts) >= 2 else "unknown"

    return person, action


# ============================================================
# 3. LẤY THÔNG TIN VIDEO
# ============================================================

def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return 0, 0, 0, 0

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    return frame_count, fps, width, height


# ============================================================
# 4. TẠO MANIFEST.CSV
# ============================================================

def create_manifest(video_paths):
    records = []

    for video_path in video_paths:
        person, action = parse_video_name(video_path)
        frame_count, fps, width, height = get_video_info(video_path)

        records.append({
            "person": person,
            "action": action,
            "video_path": str(video_path),
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height
        })

    df = pd.DataFrame(records)

    manifest_path = OUTPUT_DIR / "manifest.csv"
    df.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    print("Đã tạo manifest.csv:", manifest_path)
    print(df.head())

    return df


# ============================================================
# 5. EDA - BẢNG THỐNG KÊ
# ============================================================

def run_eda(df):
    print("\n==============================")
    print("EDA - THỐNG KÊ DỮ LIỆU")
    print("==============================")

    print("\nTổng số video:", len(df))

    print("\nSố video theo hành động:")
    action_count = df["action"].value_counts().reset_index()
    action_count.columns = ["action", "count"]
    print(action_count)

    print("\nSố video theo người:")
    person_count = df["person"].value_counts().reset_index()
    person_count.columns = ["person", "count"]
    print(person_count)

    print("\nThống kê frame, FPS, kích thước video:")
    print(df[["frame_count", "fps", "width", "height"]].describe())

    return action_count, person_count


# ============================================================
# 6. VẼ BIỂU ĐỒ EDA
# ============================================================

def save_bar_chart(data, x_col, y_col, title, xlabel, ylabel, save_path):
    plt.figure(figsize=(10, 5))
    plt.bar(data[x_col], data[y_col])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print("Đã lưu biểu đồ:", save_path)


def save_eda_charts(action_count, person_count):
    save_bar_chart(
        action_count,
        "action",
        "count",
        "So luong video theo hanh dong",
        "Hanh dong",
        "So clip",
        OUTPUT_DIR / "eda_action_count.png"
    )

    save_bar_chart(
        person_count,
        "person",
        "count",
        "So luong video theo nguoi thuc hien",
        "Nguoi",
        "So clip",
        OUTPUT_DIR / "eda_person_count.png"
    )


# ============================================================
# 7. ĐỌC FRAME ĐẦU TIÊN TỪ VIDEO
# ============================================================

def read_first_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Không mở được video:", video_path)
        return None

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print("Không đọc được frame:", video_path)
        return None

    return frame


# ============================================================
# 8. TIỀN XỬ LÝ FRAME
# grayscale → khử nhiễu → cân bằng histogram
# ============================================================

def preprocess_frame(frame_bgr):
    frame_bgr = cv2.resize(frame_bgr, (320, 240))

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    denoised = cv2.medianBlur(gray, 5)

    equalized = cv2.equalizeHist(denoised)

    return frame_bgr, gray, denoised, equalized


# ============================================================
# 9. LƯU ẢNH TRƯỚC / SAU TIỀN XỬ LÝ
# ============================================================

def save_before_after_image(df):
    frame = None
    sample_video = None

    for _, row in df.iterrows():
        video_path = row["video_path"]
        frame = read_first_frame(video_path)

        if frame is not None:
            sample_video = video_path
            break

    if frame is None:
        raise ValueError("Không đọc được frame từ bất kỳ video nào.")

    print("\nVideo mẫu đang dùng:")
    print(sample_video)

    frame_bgr, gray, denoised, equalized = preprocess_frame(frame)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 4, 1)
    plt.imshow(frame_rgb)
    plt.title("Frame goc")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(denoised, cmap="gray")
    plt.title("Khu nhieu Median")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(equalized, cmap="gray")
    plt.title("Can bang histogram")
    plt.axis("off")

    plt.tight_layout()

    save_path = OUTPUT_DIR / "sample_before_after.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

    print("Đã lưu ảnh trước/sau tiền xử lý:", save_path)


# ============================================================
# 10. LƯU FRAME ĐÃ TIỀN XỬ LÝ
# ============================================================

def save_processed_frames(df, max_save=10):
    saved_count = 0

    for i, row in df.head(max_save).iterrows():
        video_path = row["video_path"]
        action = row["action"]

        frame = read_first_frame(video_path)

        if frame is None:
            continue

        _, _, _, equalized = preprocess_frame(frame)

        save_name = f"{i:03d}_{action}.png"
        save_path = PROCESSED_DIR / save_name

        cv2.imwrite(str(save_path), equalized)

        saved_count += 1

    print("Đã lưu", saved_count, "frame đã tiền xử lý vào:", PROCESSED_DIR)


# ============================================================
# 11. LƯU FRAME MẪU THEO HÀNH ĐỘNG
# ============================================================

def save_sample_frames_by_action(df, max_actions=5):
    actions = df["action"].dropna().unique()[:max_actions]

    if len(actions) == 0:
        print("Không có hành động để hiển thị.")
        return

    plt.figure(figsize=(3 * len(actions), 4))

    plot_index = 1

    for action in actions:
        rows = df[df["action"] == action]

        frame = None

        for _, row in rows.iterrows():
            video_path = row["video_path"]
            frame = read_first_frame(video_path)

            if frame is not None:
                break

        if frame is None:
            continue

        _, _, _, equalized = preprocess_frame(frame)

        plt.subplot(1, len(actions), plot_index)
        plt.imshow(equalized, cmap="gray")
        plt.title(action)
        plt.axis("off")

        plot_index += 1

    plt.tight_layout()

    save_path = OUTPUT_DIR / "sample_frames_by_action.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

    print("Đã lưu frame mẫu theo hành động:", save_path)


# ============================================================
# 12. MAIN
# ============================================================

def main():
    print("============================================")
    print("TOPIC 8 - DU LIEU & TIEN XU LY VIDEO")
    print("============================================")

    video_paths = find_videos(VIDEO_DIR)

    print("Thư mục video:", VIDEO_DIR)
    print("Tổng số video tìm được:", len(video_paths))

    if len(video_paths) == 0:
        raise ValueError(
            "Không tìm thấy video. "
            "Bạn hãy bỏ file .avi vào thư mục data/videos."
        )

    print("\n5 video đầu tiên:")
    for video_path in video_paths[:5]:
        print(video_path)

    df_manifest = create_manifest(video_paths)

    action_count, person_count = run_eda(df_manifest)

    save_eda_charts(action_count, person_count)

    save_before_after_image(df_manifest)

    save_sample_frames_by_action(df_manifest, max_actions=5)

    save_processed_frames(df_manifest, max_save=10)

    print("\n============================================")
    print("HOAN THANH")
    print("============================================")
    print("Kết quả nằm trong thư mục:", OUTPUT_DIR)


if __name__ == "__main__":
    main()