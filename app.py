import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import cv2
import math
from io import BytesIO

st.set_page_config(page_title="Puffy More Photo Converter", layout="wide")
STITCH_PER_BALL = 700

st.title("Puffy More Photo Converter")
st.write("V0.4 - Düşük Piksel / Yüksek Benzerlik Optimizer")

uploaded_file = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png"])

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def puffy_smart_optimizer(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = ImageOps.fit(image, (300, 500), method=Image.Resampling.LANCZOS)
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.convertScaleAbs(enhanced, alpha=1.45, beta=30)
    blur = cv2.GaussianBlur(enhanced, (3, 3), 0)

    bg_bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    face_bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
    )

    result = bg_bw.copy()
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        pad_x = int(w * 0.15)
        pad_y_top = int(h * 0.35)
        pad_y_bottom = int(h * 0.15)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y_top)
        x1 = min(gray.shape[1], x + w + pad_x)
        y1 = min(gray.shape[0], y + h + pad_y_bottom)
        result[y0:y1, x0:x1] = face_bw[y0:y1, x0:x1]

    edges = cv2.Canny(blur, 60, 150)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    result[edges > 0] = 0

    return Image.fromarray(result), faces, enhanced


def floyd_steinberg_pattern(gray_arr, grid_w, grid_h):
    """Önce gri seviyeyi grid boyutuna ortalama ile indir, sonra Floyd-Steinberg dithering uygula.
    Bu, düz threshold'dan çok daha fazla görsel bilgiyi az pikselde korur."""
    resized = cv2.resize(gray_arr.astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    h, w = resized.shape
    out = resized.copy()

    for y in range(h):
        for x in range(w):
            old = out[y, x]
            new = 0.0 if old < 128 else 255.0
            err = old - new
            out[y, x] = new
            if x + 1 < w:
                out[y, x + 1] += err * 7 / 16
            if y + 1 < h:
                if x > 0:
                    out[y + 1, x - 1] += err * 3 / 16
                out[y + 1, x] += err * 5 / 16
                if x + 1 < w:
                    out[y + 1, x + 1] += err * 1 / 16

    binary = np.where(out < 128, 0, 255).astype(np.uint8)
    return Image.fromarray(binary)


def average_pattern(bw_image, grid_w, grid_h):
    """Binary (siyah/beyaz) görüntüden, hücre ortalamasına göre az pikselli net şablon üretir."""
    arr = np.array(bw_image.convert("L")).astype(np.float32) / 255.0
    resized = cv2.resize(arr, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    binary = np.where(resized < 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(binary)


def make_grid_preview(pattern, cell_size=8):
    arr = np.array(pattern)
    h, w = arr.shape
    enlarged = pattern.resize((w * cell_size, h * cell_size), Image.Resampling.NEAREST)
    rgb = enlarged.convert("RGB")
    img_np = np.array(rgb)
    for x in range(0, w * cell_size, cell_size):
        img_np[:, x:x+1] = [180, 180, 180]
    for y in range(0, h * cell_size, cell_size):
        img_np[y:y+1, :] = [180, 180, 180]
    return Image.fromarray(img_np)


if uploaded_file is not None:
    original = Image.open(uploaded_file)
    optimized, faces, enhanced_gray = puffy_smart_optimizer(original)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Orijinal Fotoğraf")
        st.image(original, use_container_width=True)
    with col2:
        st.subheader("Optimizer Sonucu (referans)")
        st.image(optimized, use_container_width=True)
        if len(faces) == 0:
            st.warning("Yüz tespit edilemedi - sonuç daha az isabetli olabilir, net ve önden çekilmiş fotoğraf önerilir.")

    st.divider()
    st.subheader("Yumak Bütçesi")
    max_balls = st.slider("Kaç yumak kullanmayı planlıyorsun?", 5, 60, 20)
    max_stitches = max_balls * STITCH_PER_BALL

    st.write(f"Bu bütçeyle toplam **{max_stitches}** kareye kadar şablon yapabilirsin.")

    # En/boy oranını 300x500 = 3:5 olarak koru, bütçeye göre en büyük grid'i otomatik hesapla
    ratio_w, ratio_h = 3, 5
    # total = (k*ratio_w) * (k*ratio_h) = k^2 * ratio_w*ratio_h <= max_stitches
    k = math.floor(math.sqrt(max_stitches / (ratio_w * ratio_h)))
    grid_w = max(15, k * ratio_w)
    grid_h = max(25, k * ratio_h)
    total_stitches = grid_w * grid_h
    needed_balls = math.ceil(total_stitches / STITCH_PER_BALL)

    st.subheader("Önerilen Şablon Boyutu (otomatik, bütçeye en yakın maksimum)")
    st.write(f"Şablon ölçüsü: **{grid_w} × {grid_h} kare / ilmek**")
    st.write(f"Toplam kare / ilmek: **{total_stitches}**")
    st.write(f"Gerçek yumak ihtiyacı: **{needed_balls} yumak**")

    if len(faces) > 0:
        fx, fy, fw, fh = faces[0]
        face_grid_w = round(fw / 300 * grid_w)
        if face_grid_w < 18:
            st.error(f"⚠️ Yüz genişliği yaklaşık {face_grid_w} kare oluyor. 18 karenin altında yüz tanınırlığı ciddi düşer. "
                     f"Daha fazla yumak ayırmayı veya fotoğrafta yüzü daha büyük çekmeyi öneririz.")
        elif face_grid_w < 25:
            st.warning(f"Yüz genişliği ~{face_grid_w} kare. Kabul edilebilir ama 25+ kare daha iyi benzerlik verir.")
        else:
            st.success(f"Yüz genişliği ~{face_grid_w} kare. Bu boyutta benzerlik yüksek olmalı.")

    st.divider()
    st.subheader("Şablon Yöntemi")
    method = st.radio(
        "Hangi yöntemi kullanmak istersin?",
        ["Dithering (önerilen - daha fazla detay)", "Net Siyah/Beyaz (basit dokular için)"]
    )

    if method.startswith("Dithering"):
        pattern = floyd_steinberg_pattern(enhanced_gray, grid_w, grid_h)
    else:
        pattern = average_pattern(optimized, grid_w, grid_h)

    grid_preview = make_grid_preview(pattern, cell_size=8)

    st.subheader("Pixel Grid Önizleme")
    st.image(grid_preview, use_container_width=True)

    png_buffer = BytesIO()
    grid_preview.save(png_buffer, format="PNG")
    st.download_button("Grid PNG indir", data=png_buffer.getvalue(),
                        file_name="puffy_more_grid.png", mime="image/png")
else:
    st.info("Başlamak için bir fotoğraf yükleyin.")
