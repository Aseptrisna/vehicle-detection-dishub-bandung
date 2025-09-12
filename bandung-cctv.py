import cv2
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import math
from datetime import datetime
import pymongo
from threading import Thread
from PIL import Image, ImageTk
import os

# Koneksi MongoDB (ganti dengan koneksi Anda)
# Pastikan server MongoDB Anda berjalan
try:
    client = pymongo.MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
    # Periksa koneksi
    client.server_info() 
    db = client["traffic_data"]
    collection = db["vehicle_stats"]
    print("Koneksi MongoDB berhasil.")
except pymongo.errors.ServerSelectionTimeoutError as err:
    print(f"Koneksi MongoDB gagal: {err}")
    # Set collection ke None agar aplikasi tidak error saat mencoba menyimpan data
    collection = None

# Kelas utama untuk aplikasi
class VehicleDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Deteksi Kendaraan - Dishub Kota Bandung 2025")
        self.root.geometry("1200x800")
        self.root.configure(bg="#f0f0f0")
        
        # Variabel untuk pemrosesan video/stream
        self.stream_url = None # MODIFIKASI: Mengganti video_path
        self.cap = None
        self.is_processing = False
        self.model = YOLO('yolov8n.pt')
        
        # Data tracking
        self.track_history = defaultdict(lambda: [])
        self.vehicle_count = {"kiri": 0, "kanan": 0}
        self.vehicle_count_by_type = {"kiri": defaultdict(int), "kanan": defaultdict(int)}
        self.vehicle_speeds = defaultdict(lambda: 0)
        self.congestion_level = 0
        self.average_speed = 0
        
        # Garis virtual untuk counting
        self.line_position = 0.5  # Posisi garis (50% dari tinggi frame)
        
        # Mapping class ID ke nama kendaraan
        self.class_names = {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"
        }
        
        # Warna untuk setiap jenis kendaraan
        self.type_colors = {
            "car": "#3498db",
            "motorcycle": "#e74c3c", 
            "bus": "#f39c12",
            "truck": "#9b59b6",
            "other": "#95a5a6"
        }
        
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        # Frame utama
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header dengan logo dan identitas
        header_frame = tk.Frame(main_frame, bg="#2c3e50", height=80)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        header_frame.pack_propagate(False)
        
        # Logo (placeholder jika tidak ada file logo.png)
        try:
            logo_img = Image.open("logo.png")
            logo_img = logo_img.resize((200, 60), Image.LANCZOS)
            self.logo = ImageTk.PhotoImage(logo_img)
            logo_label = tk.Label(header_frame, image=self.logo, bg="#2c3e50")
            logo_label.pack(side=tk.LEFT, padx=20)
        except FileNotFoundError:
            logo_placeholder = tk.Label(header_frame, text="LOGO DISHUB", font=("Arial", 16, "bold"), 
                                        bg="#2c3e50", fg="white", width=15, height=3)
            logo_placeholder.pack(side=tk.LEFT, padx=20)
        
        # Judul dan identitas
        title_frame = tk.Frame(header_frame, bg="#2c3e50")
        title_frame.pack(side=tk.LEFT, fill=tk.Y, expand=True, padx=(0, 20))
        
        title_label = tk.Label(title_frame, text="SISTEM DETEKSI DAN ANALISIS KENDARAAN", 
                               font=("Arial", 18, "bold"), fg="white", bg="#2c3e50")
        title_label.pack(anchor="center", pady=(10, 0))
        
        identity_label = tk.Label(title_frame, text="DINAS PERHUBUNGAN KOTA BANDUNG - 2025", 
                                  font=("Arial", 12), fg="white", bg="#2c3e50")
        identity_label.pack(anchor="center", pady=(0, 10))
        
        content_frame = tk.Frame(main_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        left_frame = tk.Frame(content_frame, bg="#f0f0f0")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        control_frame = tk.Frame(left_frame, bg="white", height=70, relief=tk.RAISED, bd=1)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        control_frame.pack_propagate(False)
        
        # MODIFIKASI: Input untuk URL RTSP menggantikan tombol "Pilih Video"
        tk.Label(control_frame, text="RTSP URL:", font=("Arial", 10, "bold"), bg="white").pack(side=tk.LEFT, padx=(10, 5), pady=10)
        self.rtsp_entry = tk.Entry(control_frame, font=("Arial", 10), width=30)
        self.rtsp_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=10)
        # Contoh URL untuk placeholder
        self.rtsp_entry.insert(0, "rtsp://your_stream_url_here")

        self.btn_connect = tk.Button(control_frame, text="Hubungkan", command=self.connect_stream,
                                     font=("Arial", 10, "bold"), bg="#3498db", fg="white",
                                     width=12, height=1, relief=tk.FLAT)
        self.btn_connect.pack(side=tk.LEFT, padx=(5, 10), pady=10)
        
        # Tombol untuk memulai pemrosesan
        self.btn_process = tk.Button(control_frame, text="Mulai Analisis", command=self.start_processing, 
                                     font=("Arial", 10, "bold"), bg="#2ecc71", fg="white",
                                     width=12, height=1, relief=tk.FLAT, state=tk.DISABLED)
        self.btn_process.pack(side=tk.LEFT, padx=5, pady=10)
        
        # Tombol untuk menghentikan pemrosesan
        self.btn_stop = tk.Button(control_frame, text="Stop Analisis", command=self.stop_processing,
                                  font=("Arial", 10, "bold"), bg="#e74c3c", fg="white",
                                  width=12, height=1, relief=tk.FLAT, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5, pady=10)
        
        # MODIFIKASI: Progress bar dihapus karena tidak relevan untuk live stream
        
        video_container = tk.Frame(left_frame, bg="#34495e", padx=2, pady=2)
        video_container.pack(fill=tk.BOTH, expand=True)
        
        self.video_canvas = tk.Canvas(video_container, bg="black", highlightthickness=0)
        self.video_canvas.pack(expand=True, fill=tk.BOTH)
        
        # Frame untuk statistik (kanan)
        right_frame = tk.Frame(content_frame, bg="#f0f0f0", width=480)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # Statistik Total
        total_stats_frame = self.create_stats_frame(right_frame, "STATISTIK TOTAL")
        self.lbl_count_left = self.create_stat_label(total_stats_frame, "Kiri: 0", "#3498db")
        self.lbl_count_right = self.create_stat_label(total_stats_frame, "Kanan: 0", "#e74c3c")
        self.lbl_count_total = self.create_stat_label(total_stats_frame, "Total: 0", "#2c3e50", bold=True)
        self.lbl_avg_speed = self.create_stat_label(total_stats_frame, "Rata-rata Kecepatan: 0 km/h", "#2c3e50")
        # self.lbl_congestion = self.create_stat_label(total_stats_frame, "Tingkat Kemacetan: 0%", "#2c3e50")

        # Statistik per Jenis Kendaraan
        type_stats_frame = tk.LabelFrame(right_frame, text="STATISTIK PER JENIS KENDARAAN", 
                                         font=("Arial", 12, "bold"), bg="white", fg="#2c3e50")
        type_stats_frame.pack(fill=tk.BOTH, expand=True)
        self.setup_type_stats(type_stats_frame)

        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Siap - Masukkan URL RTSP dan klik 'Hubungkan'")
        status_bar = tk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, 
                              anchor=tk.W, bg="#2c3e50", fg="white", font=("Arial", 10))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))

    def create_stats_frame(self, parent, title):
        frame = tk.LabelFrame(parent, text=title, font=("Arial", 12, "bold"), bg="white", fg="#2c3e50")
        frame.pack(fill=tk.X, pady=(0, 10))
        return frame

    def create_stat_label(self, parent, text, color, bold=False):
        font_style = ("Arial", 12, "bold" if bold else "normal")
        label = tk.Label(parent, text=text, font=font_style, bg="white", fg=color, anchor="w")
        label.pack(fill=tk.X, padx=10, pady=2)
        return label

    def setup_type_stats(self, parent):
        self.type_labels = {}
        for type_id in [2, 3, 5, 7]: # Hanya mobil, motor, bus, truk
            type_name = self.class_names.get(type_id)
            color = self.type_colors.get(type_name, self.type_colors["other"])
            
            row_frame = tk.Frame(parent, bg="white")
            row_frame.pack(fill=tk.X, padx=10, pady=5)
            
            tk.Label(row_frame, text=f"{type_name.upper()}:", font=("Arial", 10, "bold"), bg="white", fg=color, anchor="w", width=10).pack(side=tk.LEFT)
            
            self.type_labels[(type_id, "kiri")] = tk.Label(row_frame, text="Kiri: 0", font=("Arial", 10), bg="white", fg="#3498db")
            self.type_labels[(type_id, "kiri")].pack(side=tk.LEFT, padx=5, expand=True)
            
            self.type_labels[(type_id, "kanan")] = tk.Label(row_frame, text="Kanan: 0", font=("Arial", 10), bg="white", fg="#e74c3c")
            self.type_labels[(type_id, "kanan")].pack(side=tk.LEFT, padx=5, expand=True)

            self.type_labels[(type_id, "total")] = tk.Label(row_frame, text="Total: 0", font=("Arial", 10, "bold"), bg="white", fg="#2c3e50")
            self.type_labels[(type_id, "total")].pack(side=tk.LEFT, padx=5, expand=True)
    
    # MODIFIKASI: Fungsi ini menggantikan choose_video
    def connect_stream(self):
        url = self.rtsp_entry.get()
        if not url:
            messagebox.showerror("Error", "URL RTSP tidak boleh kosong.")
            return

        self.stream_url = url
        self.status_var.set(f"Mencoba terhubung ke stream...")
        self.root.update_idletasks()

        cap = cv2.VideoCapture(self.stream_url)
        if not cap.isOpened():
            messagebox.showerror("Koneksi Gagal", f"Tidak dapat terhubung ke stream RTSP.\nPeriksa kembali URL Anda.")
            self.status_var.set("Koneksi gagal.")
            return

        ret, frame = cap.read()
        if ret:
            self.status_var.set("Berhasil terhubung. Siap untuk memulai analisis.")
            self.btn_process.config(state=tk.NORMAL)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.display_frame(self.resize_frame(frame_rgb))
        else:
            messagebox.showerror("Koneksi Gagal", "Terhubung ke stream, tetapi gagal mengambil frame.")
            self.status_var.set("Gagal mengambil frame.")
        cap.release()
    
    def resize_frame(self, frame, max_width=1100, max_height=700):
        height, width = frame.shape[:2]
        scale = min(max_width / width, max_height / height)
        if scale < 1:
            new_width = int(width * scale)
            new_height = int(height * scale)
            return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return frame
    
    def display_frame(self, frame):
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        x = (canvas_width - self.photo.width()) // 2
        y = (canvas_height - self.photo.height()) // 2
        self.video_canvas.create_image(x, y, image=self.photo, anchor=tk.NW)
    
    def start_processing(self):
        if not self.stream_url:
            messagebox.showwarning("Peringatan", "Harap hubungkan ke stream RTSP terlebih dahulu.")
            return
            
        self.is_processing = True
        self.btn_connect.config(state=tk.DISABLED)
        self.btn_process.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        
        # Reset data
        self.track_history.clear()
        self.vehicle_count = {"kiri": 0, "kanan": 0}
        self.vehicle_count_by_type = {"kiri": defaultdict(int), "kanan": defaultdict(int)}
        self.vehicle_speeds.clear()
        self.congestion_level = 0
        self.average_speed = 0
        
        self._update_stats()
        self.status_var.set("Memulai analisis stream...")
        
        self.process_thread = Thread(target=self.process_video)
        self.process_thread.daemon = True
        self.process_thread.start()
    
    def stop_processing(self):
        self.is_processing = False
        self.btn_connect.config(state=tk.NORMAL)
        self.btn_process.config(state=tk.NORMAL if self.stream_url else tk.DISABLED)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_var.set("Analisis dihentikan.")
    
    # MODIFIKASI: Disesuaikan untuk stream tanpa akhir
    def process_video(self):
        self.cap = cv2.VideoCapture(self.stream_url)
        if not self.cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Error", "Gagal membuka stream saat analisis."))
            self.root.after(0, self.stop_processing)
            return
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        line_y = int(height * self.line_position)
        
        all_speeds = []
        
        self.status_var.set("Menganalisis stream langsung...")

        while self.is_processing:
            ret, frame = self.cap.read()
            if not ret:
                self.root.after(0, lambda: messagebox.showinfo("Info", "Stream video terputus atau berakhir."))
                break
            
            # Lakukan tracking dengan YOLOv8
            results = self.model.track(frame, persist=True, classes=[2, 3, 5, 7])
            
            # Gambar garis virtual
            cv2.line(frame, (0, line_y), (width // 2, line_y), (255, 0, 0), 4)
            cv2.line(frame, (width // 2, line_y), (width, line_y), (0, 0, 255), 4)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xywh.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                classes = results[0].boxes.cls.int().cpu().tolist()
                
                total_vehicles = len(track_ids)
                slow_vehicles = 0
                
                for box, track_id, cls in zip(boxes, track_ids, classes):
                    x, y, w, h = box
                    center = (int(x), int(y))
                    
                    track = self.track_history[track_id]
                    track.append(center)
                    if len(track) > 30:
                        track.pop(0)
                    
                    class_name = self.class_names.get(cls, "other")
                    color = (0, 255, 0) # Warna default untuk bounding box
                    
                    if len(track) > 1:
                        pixel_to_meter = 0.1
                        distance_pixels = math.sqrt((track[-1][0] - track[-2][0])**2 + (track[-1][1] - track[-2][1])**2)
                        speed_kmh = (distance_pixels * pixel_to_meter * fps) * 3.6
                        
                        self.vehicle_speeds[track_id] = speed_kmh
                        all_speeds.append(speed_kmh)
                        if speed_kmh < 10:
                            slow_vehicles += 1
                        
                        # Deteksi persilangan garis
                        prev_y = track[-2][1]
                        curr_y = track[-1][1]
                        
                        if prev_y < line_y and curr_y >= line_y:
                            self.vehicle_count["kanan"] += 1
                            self.vehicle_count_by_type["kanan"][cls] += 1
                            self.save_to_db(track_id, "kanan", speed_kmh, cls)
                        
                        elif prev_y > line_y and curr_y <= line_y:
                            self.vehicle_count["kiri"] += 1
                            self.vehicle_count_by_type["kiri"][cls] += 1
                            self.save_to_db(track_id, "kiri", speed_kmh, cls)
                    
                    cv2.rectangle(frame, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), color, 2)
                    label = f"{class_name} {self.vehicle_speeds.get(track_id, 0):.1f}km/h"
                    cv2.putText(frame, label, (int(x - w / 2), int(y - h / 2 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                self.congestion_level = (slow_vehicles / total_vehicles) * 100 if total_vehicles > 0 else 0
                if all_speeds:
                    self.average_speed = sum(all_speeds) / len(all_speeds)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.root.after(0, self.update_ui, self.resize_frame(frame_rgb))
        
        self.cap.release()
        self.root.after(0, self.stop_processing)
    
    def update_ui(self, frame):
        self.display_frame(frame)
        self._update_stats()
    
    def _update_stats(self):
        # Update statistik total
        self.lbl_count_left.config(text=f"Kiri: {self.vehicle_count['kiri']}")
        self.lbl_count_right.config(text=f"Kanan: {self.vehicle_count['kanan']}")
        self.lbl_count_total.config(text=f"Total: {self.vehicle_count['kiri'] + self.vehicle_count['kanan']}")
        self.lbl_avg_speed.config(text=f"Rata-rata Kecepatan: {self.average_speed:.1f} km/h")
        self.lbl_congestion.config(text=f"Tingkat Kemacetan: {self.congestion_level:.1f}%")
        
        # Update statistik per jenis
        for type_id in [2, 3, 5, 7]:
            count_left = self.vehicle_count_by_type["kiri"].get(type_id, 0)
            count_right = self.vehicle_count_by_type["kanan"].get(type_id, 0)
            
            if (type_id, "kiri") in self.type_labels:
                self.type_labels[(type_id, "kiri")].config(text=f"Kiri: {count_left}")
                self.type_labels[(type_id, "kanan")].config(text=f"Kanan: {count_right}")
                self.type_labels[(type_id, "total")].config(text=f"Total: {count_left + count_right}")
    
    def save_to_db(self, vehicle_id, direction, speed, vehicle_class):
        if collection is None:
            return # Jangan lakukan apa-apa jika koneksi DB gagal
        try:
            class_name = self.class_names.get(vehicle_class, "other")
            data = {
                "timestamp": datetime.now(),
                "vehicle_id": vehicle_id,
                "direction": direction,
                "speed": speed,
                "vehicle_class": class_name,
                "location": "Simpang Dago, Bandung"
            }
            collection.insert_one(data)
        except Exception as e:
            print(f"Error saving to database: {e}")

# Jalankan aplikasi
if __name__ == "__main__":
    root = tk.Tk()
    app = VehicleDetectionApp(root)
    root.mainloop()

