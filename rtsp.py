import cv2
from ultralytics import YOLO
import threading
import queue

# --- Konfigurasi ---
RTSP_URL = 'rtsp://indosat:B4ndu6$2025@atcs-dishub.bandung.go.id:9103/Streaming/Channels/1401'  # Ganti dengan URL RTSP stream Anda
MODEL_NAME = 'yolov8n.pt'          # Model YOLO yang akan digunakan (n=nano, s=small, m=medium, l=large)
CONFIDENCE_THRESHOLD = 0.5         # Ambang batas kepercayaan untuk deteksi
TARGET_CLASSES = [2, 3, 5, 7]      # Kelas yang ingin dideteksi (2: mobil, 3: motor, 5: bus, 7: truk)

# Buat sebuah queue untuk komunikasi antar thread
frame_queue = queue.Queue(maxsize=1)

def video_capture_thread(rtsp_url, q):
    """
    Thread untuk menangkap frame dari stream RTSP dan memasukkannya ke dalam queue.
    """
    print("Mencoba menghubungkan ke stream RTSP...")
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka stream RTSP di {rtsp_url}")
        return

    print("Berhasil terhubung ke stream RTSP.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream berakhir atau terjadi error.")
            break
        
        # Jika queue penuh, buang frame lama dan masukkan yang baru
        if not q.full():
            q.put(frame)
    
    cap.release()

def main():
    """
    Fungsi utama untuk memproses video dan menampilkan deteksi.
    """
    # Muat model YOLO
    print(f"Memuat model YOLO: {MODEL_NAME}...")
    try:
        model = YOLO(MODEL_NAME)
        print("Model berhasil dimuat.")
    except Exception as e:
        print(f"Error saat memuat model: {e}")
        return

    # Mulai thread untuk menangkap video
    capture_thread = threading.Thread(target=video_capture_thread, args=(RTSP_URL, frame_queue))
    capture_thread.daemon = True
    capture_thread.start()

    print("Mulai memproses frame...")

    while True:
        try:
            # Ambil frame dari queue
            frame = frame_queue.get(timeout=5) # Timeout 5 detik jika tidak ada frame
        except queue.Empty:
            print("Tidak ada frame yang diterima dari stream. Menunggu...")
            continue
            
        # Lakukan deteksi dengan YOLO
        results = model(frame, stream=True)

        # Proses hasil deteksi
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Periksa apakah kelas objek termasuk dalam target dan confidence di atas ambang batas
                if box.cls[0].item() in TARGET_CLASSES and box.conf[0].item() > CONFIDENCE_THRESHOLD:
                    # Ambil koordinat bounding box
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Dapatkan nama kelas dan confidence score
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    class_name = model.names[cls_id]

                    # Teks yang akan ditampilkan
                    label = f'{class_name}: {confidence:.2f}'

                    # Gambar bounding box pada frame
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Tampilkan label di atas bounding box
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        # Tampilkan frame hasil deteksi di jendela UI
        cv2.imshow('Deteksi Kendaraan YOLOv8 - RTSP', frame)

        # Hentikan program jika tombol 'q' ditekan
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Menghentikan program...")
            break

    # Tutup semua jendela
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()