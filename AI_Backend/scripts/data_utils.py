import numpy as np

def apply_window(img, window_center, window_width):
    """
    Giúp làm nổi bật bộ phận cần thiết (ví dụ xương thì center cao, width rộng)
    """
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    windowed_img = np.clip(img, img_min, img_max)
    return windowed_img

def normalize(img):
    """Đưa giá trị ảnh về khoảng [0, 1]"""
    return (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)