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
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk
import os

# Koneksi MongoDB (ganti dengan koneksi Anda)
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["traffic_data"]
collection = db["vehicle_stats"]

# Kelas utama untuk aplikasi
class VehicleDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Deteksi Kendaraan - Dishub Kota Bandung 2025")
        self.root.geometry("1200x800")
        # self.root.geometry("1600x1000")
        self.root.configure(bg="#f0f0f0")
        
        # Variabel untuk pemrosesan video
        self.video_path = None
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
        
        # Data progress
        self.total_frames = 0
        self.current_frame = 0
        self.progress_value = tk.DoubleVar()
        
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
        
        # Logo (gunakan placeholder jika tidak ada)
        try:
            logo_img = Image.open("logo.png")
            logo_img = logo_img.resize((200, 60), Image.LANCZOS)
            self.logo = ImageTk.PhotoImage(logo_img)
            logo_label = tk.Label(header_frame, image=self.logo, bg="#2c3e50")
            logo_label.pack(side=tk.LEFT, padx=20)
        except:
            # Placeholder jika logo tidak ditemukan
            logo_placeholder = tk.Label(header_frame, text="LOGO", font=("Arial", 16, "bold"), 
                                       bg="#2c3e50", fg="white", width=10, height=3)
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
        
        # Frame untuk konten utama dengan pembagian 70:30
        content_frame = tk.Frame(main_frame, bg="#f0f0f0")
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Frame untuk video (70% lebar)
        left_frame = tk.Frame(content_frame, bg="#f0f0f0", width=1120)  # 70% dari 1600
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_frame.pack_propagate(False)
        
        # Frame untuk kontrol
        control_frame = tk.Frame(left_frame, bg="white", height=70, relief=tk.RAISED, bd=1)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        control_frame.pack_propagate(False)
        
        # Tombol untuk memilih video
        self.btn_choose = tk.Button(control_frame, text="Pilih Video", command=self.choose_video,
                                   font=("Arial", 10, "bold"), bg="#3498db", fg="white", 
                                   width=12, height=1, relief=tk.FLAT)
        self.btn_choose.pack(side=tk.LEFT, padx=10, pady=10)
        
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
        
        # Tombol untuk mode fullscreen video
        # self.btn_fullscreen = tk.Button(control_frame, text="Fullscreen", command=self.toggle_fullscreen,
        #                               font=("Arial", 10, "bold"), bg="#9b59b6", fg="white",
        #                               width=12, height=1, relief=tk.FLAT)
        # self.btn_fullscreen.pack(side=tk.LEFT, padx=5, pady=10)
        
        # Progress bar
        self.progress_bar = ttk.Progressbar(control_frame, variable=self.progress_value, maximum=100)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=10)
        
        self.lbl_progress = tk.Label(control_frame, text="0%", font=("Arial", 10), 
                                    bg="white", fg="#2c3e50")
        self.lbl_progress.pack(side=tk.LEFT, padx=(0, 10))
        
        # Container untuk video dengan border yang lebih besar
        video_container = tk.Frame(left_frame, bg="#34495e", padx=2, pady=2)
        video_container.pack(fill=tk.BOTH, expand=True)
        
        # Canvas untuk video dengan scrollbars jika diperlukan
        self.video_frame = tk.Frame(video_container, bg="black")
        self.video_frame.pack(expand=True, fill=tk.BOTH)
        
        # Tambahkan canvas untuk video dengan ukuran yang lebih besar
        self.video_canvas = tk.Canvas(self.video_frame, bg="black", highlightthickness=0)
        self.video_canvas.pack(expand=True, fill=tk.BOTH)
        
        # Frame untuk statistik (kanan) - 30% lebar
        right_frame = tk.Frame(content_frame, bg="#f0f0f0", width=480)  # 30% dari 1600
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # Frame untuk statistik total
        total_stats_frame = tk.LabelFrame(right_frame, text="STATISTIK TOTAL", 
                                         font=("Arial", 12, "bold"), bg="white", fg="#2c3e50")
        total_stats_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Grid untuk statistik total
        total_stats_grid = tk.Frame(total_stats_frame, bg="white")
        total_stats_grid.pack(fill=tk.X, padx=10, pady=10)
        
        self.lbl_count_left = tk.Label(total_stats_grid, text="Kiri: 0", font=("Arial", 12), 
                                      bg="white", fg="#3498db", anchor="w")
        self.lbl_count_left.grid(row=0, column=0, sticky="w", padx=(0, 20), pady=5)
        
        self.lbl_count_right = tk.Label(total_stats_grid, text="Kanan: 0", font=("Arial", 12), 
                                       bg="white", fg="#e74c3c", anchor="w")
        self.lbl_count_right.grid(row=0, column=1, sticky="w", pady=5)
        
        self.lbl_count_total = tk.Label(total_stats_grid, text="Total: 0", font=("Arial", 12, "bold"), 
                                       bg="white", fg="#2c3e50", anchor="w")
        self.lbl_count_total.grid(row=1, column=0, columnspan=2, sticky="w", pady=5)
        
        self.lbl_avg_speed = tk.Label(total_stats_grid, text="Rata-rata Kecepatan: 0 km/h", font=("Arial", 12), 
                                     bg="white", fg="#2c3e50", anchor="w")
        self.lbl_avg_speed.grid(row=2, column=0, columnspan=2, sticky="w", pady=5)
        
        self.lbl_congestion = tk.Label(total_stats_grid, text="Tingkat Kemacetan: 0%", font=("Arial", 12), 
                                      bg="white", fg="#2c3e50", anchor="w")
        self.lbl_congestion.grid(row=3, column=0, columnspan=2, sticky="w", pady=5)
        
        # Frame untuk statistik per jenis kendaraan
        type_stats_frame = tk.LabelFrame(right_frame, text="STATISTIK PER JENIS KENDARAAN", 
                                        font=("Arial", 12, "bold"), bg="white", fg="#2c3e50")
        type_stats_frame.pack(fill=tk.BOTH, expand=True)
        
        # Canvas dengan scrollbar untuk statistik jenis kendaraan
        stats_canvas_container = tk.Frame(type_stats_frame, bg="white")
        stats_canvas_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Canvas dan scrollbar
        self.stats_canvas = tk.Canvas(stats_canvas_container, bg="white", highlightthickness=0)
        scrollbar = tk.Scrollbar(stats_canvas_container, orient="vertical", command=self.stats_canvas.yview)
        self.scrollable_frame = tk.Frame(self.stats_canvas, bg="white")
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.stats_canvas.configure(scrollregion=self.stats_canvas.bbox("all"))
        )
        
        self.stats_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.stats_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.stats_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Inisialisasi label untuk statistik jenis kendaraan
        self.type_labels = {}
        for i, (type_id, type_name) in enumerate(self.class_names.items()):
            if type_id not in [2, 3, 5, 7]:  # Hanya tampilkan kendaraan yang relevan
                continue
                
            color = self.type_colors.get(type_name, self.type_colors["other"])
            
            # Frame untuk setiap jenis kendaraan
            type_frame = tk.Frame(self.scrollable_frame, bg="white", relief=tk.RAISED, bd=1, pady=5)
            type_frame.pack(fill=tk.X, pady=5)
            
            # Label nama jenis
            name_label = tk.Label(type_frame, text=type_name.upper(), font=("Arial", 10, "bold"), 
                                 bg="white", fg=color, anchor="w")
            name_label.pack(fill=tk.X, padx=10, pady=(0, 5))
            
            # Frame untuk statistik kiri dan kanan
            stats_frame = tk.Frame(type_frame, bg="white")
            stats_frame.pack(fill=tk.X, padx=10)
            
            # Kiri
            left_count_frame = tk.Frame(stats_frame, bg="white")
            left_count_frame.pack(side=tk.LEFT, expand=True)
            
            tk.Label(left_count_frame, text="Kiri:", font=("Arial", 9), 
                    bg="white", fg="#3498db").pack(anchor="w")
            self.type_labels[(type_id, "kiri")] = tk.Label(left_count_frame, text="0", 
                                                          font=("Arial", 10, "bold"), 
                                                          bg="white", fg="#3498db")
            self.type_labels[(type_id, "kiri")].pack(anchor="w")
            
            # Kanan
            right_count_frame = tk.Frame(stats_frame, bg="white")
            right_count_frame.pack(side=tk.RIGHT, expand=True)
            
            tk.Label(right_count_frame, text="Kanan:", font=("Arial", 9), 
                    bg="white", fg="#e74c3c").pack(anchor="e")
            self.type_labels[(type_id, "kanan")] = tk.Label(right_count_frame, text="0", 
                                                           font=("Arial", 10, "bold"), 
                                                           bg="white", fg="#e74c3c")
            self.type_labels[(type_id, "kanan")].pack(anchor="e")
            
            # Total
            total_count_frame = tk.Frame(stats_frame, bg="white")
            total_count_frame.pack(side=tk.RIGHT, expand=True, padx=(0, 20))
            
            tk.Label(total_count_frame, text="Total:", font=("Arial", 9), 
                    bg="white", fg="#2c3e50").pack(anchor="e")
            self.type_labels[(type_id, "total")] = tk.Label(total_count_frame, text="0", 
                                                           font=("Arial", 10, "bold"), 
                                                           bg="white", fg="#2c3e50")
            self.type_labels[(type_id, "total")].pack(anchor="e")
        
        # Status bar di bagian bawah
        self.status_var = tk.StringVar()
        self.status_var.set("Siap - Pilih video untuk memulai analisis")
        status_bar = tk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, 
                             anchor=tk.W, bg="#2c3e50", fg="white", font=("Arial", 10))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        
        # Variabel untuk mode fullscreen
        self.is_fullscreen = False
        
    def toggle_fullscreen(self):
        if not self.is_fullscreen:
            # Simpan window sebelumnya
            self.prev_geometry = self.root.geometry()
            
            # Masuk ke mode fullscreen
            self.root.attributes('-fullscreen', True)
            self.is_fullscreen = True
            self.btn_fullscreen.config(text="Keluar Fullscreen")
            
            # Sembunyikan panel statistik
            for widget in self.root.winfo_children():
                if isinstance(widget, tk.Frame) and widget != self.video_frame:
                    widget.pack_forget()
            
            # Tampilkan video di seluruh layar
            self.video_frame.pack(fill=tk.BOTH, expand=True)
        else:
            # Keluar dari mode fullscreen
            self.root.attributes('-fullscreen', False)
            self.root.geometry(self.prev_geometry)
            self.is_fullscreen = False
            self.btn_fullscreen.config(text="Fullscreen")
            
            # Kembalikan tampilan normal
            self.setup_ui()
    
    def choose_video(self):
        self.video_path = filedialog.askopenfilename(
            title="Pilih File Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        
        if self.video_path:
            self.status_var.set(f"Video dipilih: {os.path.basename(self.video_path)}")
            self.btn_process.config(state=tk.NORMAL)
            
            # Tampilkan frame pertama
            self.cap = cv2.VideoCapture(self.video_path)
            ret, frame = self.cap.read()
            if ret:
                # Dapatkan total frames untuk progress
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = self.resize_frame(frame)
                self.display_frame(frame)
            self.cap.release()
    
    def resize_frame(self, frame, max_width=1100, max_height=700):  # Diperbesar dari sebelumnya
        height, width = frame.shape[:2]
        if width > max_width or height > max_height:
            scale = min(max_width/width, max_height/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        return frame
    
    def display_frame(self, frame):
        # Convert to PhotoImage
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
        
        # Update canvas
        self.video_canvas.delete("all")
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        
        # Center the image
        x = (canvas_width - self.photo.width()) // 2
        y = (canvas_height - self.photo.height()) // 2
        self.video_canvas.create_image(x, y, image=self.photo, anchor=tk.NW)
    
    def start_processing(self):
        if not self.video_path:
            return
            
        self.is_processing = True
        self.btn_process.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        
        # Reset data
        self.track_history = defaultdict(lambda: [])
        self.vehicle_count = {"kiri": 0, "kanan": 0}
        self.vehicle_count_by_type = {"kiri": defaultdict(int), "kanan": defaultdict(int)}
        self.vehicle_speeds = defaultdict(lambda: 0)
        self.congestion_level = 0
        self.average_speed = 0
        self.current_frame = 0
        
        # Reset UI labels
        self._update_stats()
        self.status_var.set("Memulai analisis video...")
        
        # Mulai pemrosesan di thread terpisah
        self.process_thread = Thread(target=self.process_video)
        self.process_thread.daemon = True
        self.process_thread.start()
    
    def stop_processing(self):
        self.is_processing = False
        self.btn_process.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_var.set("Analisis dihentikan")
    
    def process_video(self):
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print("Error: Tidak dapat membuka video")
            return
        
        # Dapatkan properti video
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Tentukan posisi garis virtual
        line_y = int(height * self.line_position)
        
        # Data untuk statistik
        all_speeds = []
        frame_count = 0
        
        while self.is_processing:
            ret, frame = self.cap.read()
            if not ret:
                break
                
            self.current_frame += 1
            frame_count += 1
            
            # Update progress
            progress = (self.current_frame / self.total_frames) * 100
            self.progress_value.set(progress)
            self.lbl_progress.config(text=f"{progress:.1f}%")
            self.status_var.set(f"Memproses: {progress:.1f}% selesai")
            
            # Lakukan tracking dengan YOLOv8
            results = self.model.track(frame, persist=True, classes=[2, 3, 5, 7])  # Mobil, motor, bus, truk
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xywh.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                classes = results[0].boxes.cls.int().cpu().tolist()
                
                # Gambar garis virtual yang lebih besar dengan warna berbeda
                cv2.line(frame, (0, line_y), (width//2, line_y), (255, 0, 0), 8)  # Biru untuk kiri
                cv2.line(frame, (width//2, line_y), (width, line_y), (0, 0, 255), 8)  # Merah untuk kanan
                
                # Tambahkan teks label untuk garis
                cv2.putText(frame, "ARAH KIRI", (10, line_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(frame, "ARAH KANAN", (width - 150, line_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Proses setiap kendaraan yang terdeteksi
                current_speeds = []
                slow_vehicles = 0
                total_vehicles = len(track_ids)
                
                for box, track_id, cls in zip(boxes, track_ids, classes):
                    x, y, w, h = box
                    center = (int(x), int(y))
                    
                    # Track history untuk menghitung kecepatan
                    track = self.track_history[track_id]
                    track.append(center)
                    if len(track) > 30:  # Batasi history
                        track.pop(0)
                    
                    # Dapatkan nama kelas
                    class_name = self.class_names.get(cls, "other")
                    
                    # Tentukan warna berdasarkan jenis kendaraan
                    color_map = {
                        "car": (0, 255, 0),       # Hijau untuk mobil
                        "motorcycle": (0, 165, 255),  # Jingga untuk motor
                        "bus": (255, 255, 0),     # Cyan untuk bus
                        "truck": (128, 0, 128)    # Ungu untuk truk
                    }
                    color = color_map.get(class_name, (255, 255, 255))  # Putih untuk lainnya
                    
                    # Hitung kecepatan jika ada data history yang cukup
                    if len(track) > 1:
                        # Rumus kecepatan: jarak / waktu
                        pixel_to_meter = 0.1
                        dx = track[-1][0] - track[-2][0]
                        dy = track[-1][1] - track[-2][1]
                        distance_pixels = math.sqrt(dx**2 + dy**2)
                        distance_meters = distance_pixels * pixel_to_meter
                        speed_mps = distance_meters * fps  # meter per detik
                        speed_kmh = speed_mps * 3.6  # km per jam
                        
                        self.vehicle_speeds[track_id] = speed_kmh
                        current_speeds.append(speed_kmh)
                        all_speeds.append(speed_kmh)
                        
                        # Deteksi kemacetan (kendaraan lambat)
                        if speed_kmh < 10:  # Threshold 10 km/jam
                            slow_vehicles += 1
                    
                    # Deteksi persilangan garis virtual
                    if len(track) > 1:
                        prev_y = track[-2][1]
                        curr_y = track[-1][1]
                        
                        # Jika melewati garis dari atas ke bawah
                        if prev_y < line_y and curr_y >= line_y:
                            self.vehicle_count["kanan"] += 1
                            self.vehicle_count_by_type["kanan"][cls] += 1
                            # Simpan ke database
                            self.save_to_db(track_id, "kanan", self.vehicle_speeds.get(track_id, 0), cls)
                        
                        # Jika melewati garis dari bawah ke atas
                        elif prev_y > line_y and curr_y <= line_y:
                            self.vehicle_count["kiri"] += 1
                            self.vehicle_count_by_type["kiri"][cls] += 1
                            # Simpan ke database
                            self.save_to_db(track_id, "kiri", self.vehicle_speeds.get(track_id, 0), cls)
                    
                    # Gambar bounding box dan ID dengan warna sesuai jenis
                    cv2.rectangle(frame, 
                                 (int(x - w/2), int(y - h/2)), 
                                 (int(x + w/2), int(y + h/2)), 
                                 color, 2)
                    
                    # Tampilkan ID, jenis, dan kecepatan
                    label = f"ID:{track_id} {class_name}"
                    if track_id in self.vehicle_speeds:
                        label += f" {self.vehicle_speeds[track_id]:.1f}km/h"
                    
                    cv2.putText(frame, label, 
                               (int(x - w/2), int(y - h/2 - 10)), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Hitung tingkat kemacetan
                if total_vehicles > 0:
                    self.congestion_level = (slow_vehicles / total_vehicles) * 100
                else:
                    self.congestion_level = 0
                
                # Hitung rata-rata kecepatan
                if all_speeds:
                    self.average_speed = sum(all_speeds) / len(all_speeds)
            
            # Update UI di thread utama
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = self.resize_frame(frame_rgb)
            self.root.after(0, self.update_ui, frame_rgb)
            
            # Keluar jika tombol stop ditekan
            if not self.is_processing:
                break
        
        self.cap.release()
        self.is_processing = False
        
        # Tampilkan pesan selesai
        if self.current_frame >= self.total_frames - 1:
            self.status_var.set("Analisis selesai!")
            messagebox.showinfo("Selesai", "Analisis video telah selesai diproses!")
        
        self.btn_process.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
    
    def update_ui(self, frame):
        # Tampilkan frame
        self.display_frame(frame)
        
        # Update labels statistik
        self._update_stats()
    
    def _update_stats(self):
        # Update statistik total
        self.lbl_count_left.config(text=f"Kiri: {self.vehicle_count['kiri']}")
        self.lbl_count_right.config(text=f"Kanan: {self.vehicle_count['kanan']}")
        self.lbl_count_total.config(text=f"Total: {self.vehicle_count['kiri'] + self.vehicle_count['kanan']}")
        self.lbl_avg_speed.config(text=f"Rata-rata Kecepatan: {self.average_speed:.1f} km/h")
        self.lbl_congestion.config(text=f"Tingkat Kemacetan: {self.congestion_level:.1f}%")
        
        # Update statistik per jenis kendaraan
        for type_id in [2, 3, 5, 7]:  # Hanya kendaraan yang relevan
            type_name = self.class_names.get(type_id, "other")
            
            # Hitung jumlah per arah
            count_left = self.vehicle_count_by_type["kiri"].get(type_id, 0)
            count_right = self.vehicle_count_by_type["kanan"].get(type_id, 0)
            count_total = count_left + count_right
            
            # Update label jika ada
            if (type_id, "kiri") in self.type_labels:
                self.type_labels[(type_id, "kiri")].config(text=str(count_left))
                self.type_labels[(type_id, "kanan")].config(text=str(count_right))
                self.type_labels[(type_id, "total")].config(text=str(count_total))
    
    def save_to_db(self, vehicle_id, direction, speed, vehicle_class):
        # Simpan data ke MongoDB
        try:
            class_name = self.class_names.get(vehicle_class, "other")
            data = {
                "timestamp": datetime.now(),
                "vehicle_id": vehicle_id,
                "direction": direction,
                "speed": speed,
                "vehicle_class": class_name,
                "location": "Bandung"
            }
            collection.insert_one(data)
        except Exception as e:
            print(f"Error saving to database: {e}")

# Jalankan aplikasi
if __name__ == "__main__":
    root = tk.Tk()
    app = VehicleDetectionApp(root)
    root.mainloop()