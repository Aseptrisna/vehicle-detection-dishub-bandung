# Sistem Deteksi dan Analisis Kendaraan

Sistem ini adalah aplikasi desktop untuk mendeteksi, melacak, dan menganalisis kendaraan dalam video lalu lintas. Aplikasi ini dikembangkan untuk Dinas Perhubungan Kota Bandung tahun 2025.

## Fitur Utama

- **Deteksi Kendaraan**: Menggunakan model YOLOv8 untuk mendeteksi berbagai jenis kendaraan (mobil, motor, bus, truk)
- **Pelacakan Objek**: Melacak pergerakan kendaraan antar frame
- **Penghitungan Kendaraan**: Menghitung jumlah kendaraan berdasarkan arah (kiri dan kanan)
- **Analisis Kecepatan**: Mengestimasi kecepatan kendaraan dalam km/jam
- **Deteksi Kemacetan**: Menghitung tingkat kemacetan berdasarkan kendaraan lambat
- **Penyimpanan Data**: Menyimpan hasil analisis ke database MongoDB
- **Antarmuka Grafis**: Tampilan user-friendly dengan statistik real-time

## Teknologi yang Digunakan

- **Python 3.x**
- **OpenCV** - Pengolahan video dan gambar
- **YOLOv8** - Model deteksi objek
- **Tkinter** - Antarmuka pengguna grafis
- **MongoDB** - Penyimpanan data hasil analisis
- **PIL (Pillow)** - Penanganan gambar
- **Threading** - Pemrosesan paralel

## Instalasi

1. **Clone repository** atau download source code
2. **Install dependencies**:
   ```bash
   pip install opencv-python tkinter numpy ultralytics pymongo matplotlib pillow
   ```
3. **Pastikan MongoDB terinstall** dan berjalan pada port default (27017)
4. **Jalankan aplikasi**:
   ```bash
   python main.py
   ```

## Cara Penggunaan

1. **Pilih Video**: Klik tombol "Pilih Video" untuk memilih file video lalu lintas
2. **Mulai Analisis**: Klik tombol "Mulai Analisis" untuk memproses video
3. **Monitor Progress**: Progress bar akan menunjukkan status pemrosesan
4. **Lihat Statistik**: Panel statistik akan menampilkan hasil analisis secara real-time
5. **Hentikan Analisis**: Gunakan tombol "Stop Analisis" untuk menghentikan pemrosesan

## Format Output

Aplikasi akan menghasilkan:

1. **Statistik Real-time**:
   - Jumlah kendaraan per arah
   - Rata-rata kecepatan
   - Tingkat kemacetan
   - Breakdown per jenis kendaraan

2. **Data Tersimpan** di MongoDB:
   - Timestamp
   - ID kendaraan
   - Arah pergerakan
   - Kecepatan
   - Jenis kendaraan
   - Lokasi (Bandung)

## Konfigurasi

### Koneksi Database
Ubah koneksi MongoDB pada baris berikut sesuai dengan setup Anda:
```python
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["traffic_data"]
collection = db["vehicle_stats"]
```

### Model YOLO
Aplikasi menggunakan model YOLOv8n (nano) secara default. Anda dapat mengganti model dengan versi lain:
```python
self.model = YOLO('yolov8n.pt')  # Ganti dengan 'yolov8s.pt', 'yolov8m.pt', dll.
```

### Parameter Analisis
- **Posisi Garis Virtual**: `self.line_position = 0.5` (50% dari tinggi frame)
- **Threshold Kemacetan**: `speed_kmh < 10` (10 km/jam)
- **Konversi Pixel ke Meter**: `pixel_to_meter = 0.1`

## Struktur Kode

- **VehicleDetectionApp**: Kelas utama aplikasi
- **setup_ui()**: Mengatur antarmuka pengguna
- **choose_video()**: Memilih file video
- **start_processing()**: Memulai analisis video
- **process_video()**: Proses deteksi dan analisis (berjalan di thread terpisah)
- **update_ui()**: Memperbarui tampilan dengan hasil analisis
- **save_to_db()**: Menyimpan data ke MongoDB

## Catatan Penting

1. Pastikan model YOLO ('yolov8n.pt') sudah tersedia atau akan didownload otomatis
2. Aplikasi membutuhkan resource yang cukup untuk pemrosesan video real-time
3. Untuk video beresolusi tinggi, pertimbangkan menggunakan model YOLO yang lebih kecil
4. Konversi kecepatan (pixel ke meter) perlu dikalibrasi sesuai kondisi aktual

## Pengembangan Selanjutnya

- [ ] Ekspor hasil analisis ke format file (CSV, Excel)
- [ ] Grafik historical data
- [ ] Deteksi pelanggaran lalu lintas
- [ ] Integrasi dengan kamera langsung (RTSP)
- [ ] Optimasi performa untuk hardware terbatas

## Lisensi

Proyek ini dikembangkan untuk Dinas Perhubungan Kota Bandung © 2025