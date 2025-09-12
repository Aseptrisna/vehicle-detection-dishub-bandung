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
        self.root.geometry("1400x900")
        self.root.configure(bg="#f0f0f0")
        
        # Variabel untuk pemrosesan video
        self.video_path = None
        self.cap = None
        self.is_processing = False
        self.model = YOLO('yolov8n.pt')
        
        # Data tracking
        self.track_history = defaultdict(lambda: [])
        self.vehicle_count = {"atas": 0, "bawah": 0, "kiri": 0, "kanan": 0}
        self.vehicle_count_by_type = {
            "atas": defaultdict(int), 
            "bawah": defaultdict(int), 
            "kiri": defaultdict(int), 
            "kanan": defaultdict(int)
        }
        self.vehicle_speeds = defaultdict(lambda: 0)
        self.congestion_level = 0
        self.average_speed = 0
        
        # Tipe jalan (2 jalur, 3 jalur, 4 jalur)
        self.road_type = tk.StringVar(value="2_jalur")
        
        # Data progress
        self.total_frames = 0
        self.current_frame = 0
        self.progress_value = tk.DoubleVar()
        
        # Garis virtual untuk counting (persentase dari tinggi/lebar frame)
        self.line_positions = {
            "2_jalur": {"horizontal": 0.5},
            "3_jalur": {"horizontal": 0.33, "vertical": 0.5},
            "4_jalur": {"horizontal": 0.5, "vertical": 0.5}
        }
        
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
        
        # Warna untuk setiap arah
        self.direction_colors = {
            "atas": (255, 0, 0),      # Merah
            "bawah": (0, 255, 0),     # Hijau
            "kiri": (0, 0, 255),      # Biru
            "kanan": (255, 255, 0)    # Cyan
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
        left_frame = tk.Frame(content_frame, bg="#f0f0f0", width=1120)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_frame.pack_propagate(False)
        
        # Frame untuk kontrol
        control_frame = tk.Frame(left_frame, bg="white", height=100, relief=tk.RAISED, bd=1)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        control_frame.pack_propagate(False)
        
        # Frame atas untuk tombol
        top_control_frame = tk.Frame(control_frame, bg="white")
        top_control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Frame bawah untuk progress bar
        bottom_control_frame = tk.Frame(control_frame, bg="white")
        bottom_control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Tombol untuk memilih video
        self.btn_choose = tk.Button(top_control_frame, text="Pilih Video", command=self.choose_video,
                                   font=("Arial", 10, "bold"), bg="#3498db", fg="white", 
                                   width=12, height=1, relief=tk.FLAT)
        self.btn_choose.pack(side=tk.LEFT, padx=5, pady=5)
        
        # Tombol untuk memulai pemrosesan
        self.btn_process = tk.Button(top_control_frame, text="Mulai Analisis", command=self.start_processing, 
                                    font=("Arial", 10, "bold"), bg="#2ecc71", fg="white",
                                    width=12, height=1, relief=tk.FLAT, state=tk.DISABLED)
        self.btn_process.pack(side=tk.LEFT, padx=5, pady=5)
        
        # Tombol untuk menghentikan pemrosesan
        self.btn_stop = tk.Button(top_control_frame, text="Stop Analisis", command=self.stop_processing,
                                 font=("Arial", 10, "bold"), bg="#e74c3c", fg="white",
                                 width=12, height=1, relief=tk.FLAT, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5, pady=5)
        
        # Dropdown untuk memilih tipe jalan
        tk.Label(top_control_frame, text="Tipe Jalan:", font=("Arial", 10), 
                bg="white").pack(side=tk.LEFT, padx=(20, 5), pady=5)
        
        road_types = [("2 Jalur (Atas-Bawah)", "2_jalur"),
                     ("3 Jalur (Atas-Bawah-Kanan)", "3_jalur"),
                     ("4 Jalur (Perempatan)", "4_jalur")]
        
        self.road_combo = ttk.Combobox(top_control_frame, textvariable=self.road_type, 
                                      values=[rt[0] for rt in road_types], state="readonly", width=20)
        self.road_combo.pack(side=tk.LEFT, padx=5, pady=5)
        self.road_combo.current(0)
        
        # Progress bar
        self.progress_bar = ttk.Progressbar(bottom_control_frame, variable=self.progress_value, maximum=100)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10), pady=5)
        
        self.lbl_progress = tk.Label(bottom_control_frame, text="0%", font=("Arial", 10), 
                                    bg="white", fg="#2c3e50")
        self.lbl_progress.pack(side=tk.LEFT, padx=(0, 10), pady=5)
        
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
        right_frame = tk.Frame(content_frame, bg="#f0f0f0", width=480)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # Frame untuk statistik total
        total_stats_frame = tk.LabelFrame(right_frame, text="STATISTIK TOTAL", 
                                         font=("Arial", 12, "bold"), bg="white", fg="#2c3e50")
        total_stats_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Grid untuk statistik total
        total_stats_grid = tk.Frame(total_stats_frame, bg="white")
        total_stats_grid.pack(fill=tk.X, padx=10, pady=10)
        
        # Label untuk statistik akan dibuat dinamis berdasarkan tipe jalan
        self.stats_labels = {}
        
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
        
        # Status bar di bagian bawah
        self.status_var = tk.StringVar()
        self.status_var.set("Siap - Pilih video untuk memulai analisis")
        status_bar = tk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, 
                             anchor=tk.W, bg="#2c3e50", fg="white", font=("Arial", 10))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        
        # Inisialisasi UI berdasarkan tipe jalan
        self.update_road_type_ui()
        
        # Bind event untuk perubahan tipe jalan
        self.road_type.trace('w', self.on_road_type_changed)
    
    def on_road_type_changed(self, *args):
        self.update_road_type_ui()
    
    def update_road_type_ui(self):
        # Reset data counting
        self.vehicle_count = {"atas": 0, "bawah": 0, "kiri": 0, "kanan": 0}
        self.vehicle_count_by_type = {
            "atas": defaultdict(int), 
            "bawah": defaultdict(int), 
            "kiri": defaultdict(int), 
            "kanan": defaultdict(int)
        }
        
        # Update UI statistik total
        road_type = self.road_type.get()
        
        # Hapus widget lama jika ada
        for widget in total_stats_grid.winfo_children(): # type: ignore
            widget.destroy()
        
        # Hapus widget lama di scrollable frame
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        # Buat UI berdasarkan tipe jalan
        if road_type == "2_jalur":
            # Statistik untuk 2 jalur (atas-bawah)
            self.stats_labels["atas"] = tk.Label(total_stats_grid, text="Atas: 0", font=("Arial", 12),  # type: ignore
                                                bg="white", fg="#e74c3c", anchor="w")
            self.stats_labels["atas"].grid(row=0, column=0, sticky="w", padx=(0, 20), pady=5)
            
            self.stats_labels["bawah"] = tk.Label(total_stats_grid, text="Bawah: 0", font=("Arial", 12),  # type: ignore
                                                 bg="white", fg="#3498db", anchor="w")
            self.stats_labels["bawah"].grid(row=0, column=1, sticky="w", pady=5)
            
            self.stats_labels["total"] = tk.Label(total_stats_grid, text="Total: 0", font=("Arial", 12, "bold"),  # type: ignore
                                                 bg="white", fg="#2c3e50", anchor="w")
            self.stats_labels["total"].grid(row=1, column=0, columnspan=2, sticky="w", pady=5)
            
            # Statistik per jenis untuk 2 jalur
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
                
                # Frame untuk statistik atas dan bawah
                stats_frame = tk.Frame(type_frame, bg="white")
                stats_frame.pack(fill=tk.X, padx=10)
                
                # Atas
                atas_count_frame = tk.Frame(stats_frame, bg="white")
                atas_count_frame.pack(side=tk.LEFT, expand=True)
                
                tk.Label(atas_count_frame, text="Atas:", font=("Arial", 9), 
                        bg="white", fg="#e74c3c").pack(anchor="w")
                self.type_labels[(type_id, "atas")] = tk.Label(atas_count_frame, text="0", 
                                                              font=("Arial", 10, "bold"), 
                                                              bg="white", fg="#e74c3c")
                self.type_labels[(type_id, "atas")].pack(anchor="w")
                
                # Bawah
                bawah_count_frame = tk.Frame(stats_frame, bg="white")
                bawah_count_frame.pack(side=tk.RIGHT, expand=True)
                
                tk.Label(bawah_count_frame, text="Bawah:", font=("Arial", 9), 
                        bg="white", fg="#3498db").pack(anchor="e")
                self.type_labels[(type_id, "bawah")] = tk.Label(bawah_count_frame, text="0", 
                                                               font=("Arial", 10, "bold"), 
                                                               bg="white", fg="#3498db")
                self.type_labels[(type_id, "bawah")].pack(anchor="e")
                
                # Total
                total_count_frame = tk.Frame(stats_frame, bg="white")
                total_count_frame.pack(side=tk.RIGHT, expand=True, padx=(0, 20))
                
                tk.Label(total_count_frame, text="Total:", font=("Arial", 9), 
                        bg="white", fg="#2c3e50").pack(anchor="e")
                self.type_labels[(type_id, "total")] = tk.Label(total_count_frame, text="0", 
                                                               font=("Arial", 10, "bold"), 
                                                               bg="white", fg="#2c3e50")
                self.type_labels[(type_id, "total")].pack(anchor="e")
                
        elif road_type == "3_jalur":
            # Statistik untuk 3 jalur (atas-bawah-kanan)
            self.stats_labels["atas"] = tk.Label(total_stats_grid, text="Atas: 0", font=("Arial", 12), 
                                                bg="white", fg="#e74c3c", anchor="w")
            self.stats_labels["atas"].grid(row=0, column=0, sticky="w", padx=(0, 10), pady=5)
            
            self.stats_labels["bawah"] = tk.Label(total_stats_grid, text="Bawah: 0", font=("Arial", 12), 
                                                 bg="white", fg="#3498db", anchor="w")
            self.stats_labels["bawah"].grid(row=0, column=1, sticky="w", padx=(0, 10), pady=5)
            
            self.stats_labels["kanan"] = tk.Label(total_stats_grid, text="Kanan: 0", font=("Arial", 12), 
                                                 bg="white", fg="#f39c12", anchor="w")
            self.stats_labels["kanan"].grid(row=0, column=2, sticky="w", pady=5)
            
            self.stats_labels["total"] = tk.Label(total_stats_grid, text="Total: 0", font=("Arial", 12, "bold"), 
                                                 bg="white", fg="#2c3e50", anchor="w")
            self.stats_labels["total"].grid(row=1, column=0, columnspan=3, sticky="w", pady=5)
            
            # Statistik per jenis untuk 3 jalur
            for i, (type_id, type_name) in enumerate(self.class_names.items()):
                if type_id not in [2, 3, 5, 7]:
                    continue
                    
                color = self.type_colors.get(type_name, self.type_colors["other"])
                
                type_frame = tk.Frame(self.scrollable_frame, bg="white", relief=tk.RAISED, bd=1, pady=5)
                type_frame.pack(fill=tk.X, pady=5)
                
                name_label = tk.Label(type_frame, text=type_name.upper(), font=("Arial", 10, "bold"), 
                                     bg="white", fg=color, anchor="w")
                name_label.pack(fill=tk.X, padx=10, pady=(0, 5))
                
                stats_frame = tk.Frame(type_frame, bg="white")
                stats_frame.pack(fill=tk.X, padx=10)
                
                # Atas
                atas_count_frame = tk.Frame(stats_frame, bg="white")
                atas_count_frame.pack(side=tk.LEFT, expand=True)
                
                tk.Label(atas_count_frame, text="Atas:", font=("Arial", 9), 
                        bg="white", fg="#e74c3c").pack(anchor="w")
                self.type_labels[(type_id, "atas")] = tk.Label(atas_count_frame, text="0", 
                                                              font=("Arial", 10, "bold"), 
                                                              bg="white", fg="#e74c3c")
                self.type_labels[(type_id, "atas")].pack(anchor="w")
                
                # Bawah
                bawah_count_frame = tk.Frame(stats_frame, bg="white")
                bawah_count_frame.pack(side=tk.LEFT, expand=True, padx=(20, 0))
                
                tk.Label(bawah_count_frame, text="Bawah:", font=("Arial", 9), 
                        bg="white", fg="#3498db").pack(anchor="w")
                self.type_labels[(type_id, "bawah")] = tk.Label(bawah_count_frame, text="0", 
                                                               font=("Arial", 10, "bold"), 
                                                               bg="white", fg="#3498db")
                self.type_labels[(type_id, "bawah")].pack(anchor="w")
                
                # Kanan
                kanan_count_frame = tk.Frame(stats_frame, bg="white")
                kanan_count_frame.pack(side=tk.LEFT, expand=True, padx=(20, 0))
                
                tk.Label(kanan_count_frame, text="Kanan:", font=("Arial", 9), 
                        bg="white", fg="#f39c12").pack(anchor="w")
                self.type_labels[(type_id, "kanan")] = tk.Label(kanan_count_frame, text="0", 
                                                               font=("Arial", 10, "bold"), 
                                                               bg="white", fg="#f39c12")
                self.type_labels[(type_id, "kanan")].pack(anchor="w")
                
                # Total
                total_count_frame = tk.Frame(stats_frame, bg="white")
                total_count_frame.pack(side=tk.RIGHT, expand=True)
                
                tk.Label(total_count_frame, text="Total:", font=("Arial", 9), 
                        bg="white", fg="#2c3e50").pack(anchor="e")
                self.type_labels[(type_id, "total")] = tk.Label(total_count_frame, text="0", 
                                                               font=("Arial", 10, "bold"), 
                                                               bg="white", fg="#2c3e50")
                self.type_labels[(type_id, "total")].pack(anchor="e")
                
        elif road_type == "4_jalur":
            # Statistik untuk 4 jalur (perempatan)
            self.stats_labels["atas"] = tk.Label(total_stats_grid, text="Atas: 0", font=("Arial", 10), 
                                                bg="white", fg="#e74c3c", anchor="w")
            self.stats_labels["atas"].grid(row=0, column=0, sticky="w", padx=(0, 5), pady=2)
            
            self.stats_labels["bawah"] = tk.Label(total_stats_grid, text="Bawah: 0", font=("Arial", 10), 
                                                 bg="white", fg="#3498db", anchor="w")
            self.stats_labels["bawah"].grid(row=0, column=1, sticky="w", padx=(0, 5), pady=2)
            
            self.stats_labels["kiri"] = tk.Label(total_stats_grid, text="Kiri: 0", font=("Arial", 10), 
                                                bg="white", fg="#2ecc71", anchor="w")
            self.stats_labels["kiri"].grid(row=1, column=0, sticky="w", padx=(0, 5), pady=2)
            
            self.stats_labels["kanan"] = tk.Label(total_stats_grid, text="Kanan: 0", font=("Arial", 10), 
                                                 bg="white", fg="#f39c12", anchor="w")
            self.stats_labels["kanan"].grid(row=1, column=1, sticky="w", padx=(0, 5), pady=2)
            
            self.stats_labels["total"] = tk.Label(total_stats_grid, text="Total: 0", font=("Arial", 12, "bold"), 
                                                 bg="white", fg="#2c3e50", anchor="w")
            self.stats_labels["total"].grid(row=2, column=0, columnspan=2, sticky="w", pady=5)
            
            # Statistik per jenis untuk 4 jalur
            for i, (type_id, type_name) in enumerate(self.class_names.items()):
                if type_id not in [2, 3, 5, 7]:
                    continue
                    
                color = self.type_colors.get(type_name, self.type_colors["other"])
                
                type_frame = tk.Frame(self.scrollable_frame, bg="white", relief=tk.RAISED, bd=1, pady=5)
                type_frame.pack(fill=tk.X, pady=5)
                
                name_label = tk.Label(type_frame, text=type_name.upper(), font=("Arial", 10, "bold"), 
                                     bg="white", fg=color, anchor="w")
                name_label.pack(fill=tk.X, padx=10, pady=(0, 5))
                
                # Frame untuk grid 2x2
                stats_grid = tk.Frame(type_frame, bg="white")
                stats_grid.pack(fill=tk.X, padx=10, pady=5)
                
                # Atas
                atas_frame = tk.Frame(stats_grid, bg="white")
                atas_frame.grid(row=0, column=0, padx=5, pady=2)
                
                tk.Label(atas_frame, text="Atas:", font=("Arial", 8), 
                        bg="white", fg="#e74c3c").pack(anchor="w")
                self.type_labels[(type_id, "atas")] = tk.Label(atas_frame, text="0", 
                                                              font=("Arial", 9, "bold"), 
                                                              bg="white", fg="#e74c3c")
                self.type_labels[(type_id, "atas")].pack(anchor="w")
                
                # Bawah
                bawah_frame = tk.Frame(stats_grid, bg="white")
                bawah_frame.grid(row=0, column=1, padx=5, pady=2)
                
                tk.Label(bawah_frame, text="Bawah:", font=("Arial", 8), 
                        bg="white", fg="#3498db").pack(anchor="w")
                self.type_labels[(type_id, "bawah")] = tk.Label(bawah_frame, text="0", 
                                                               font=("Arial", 9, "bold"), 
                                                               bg="white", fg="#3498db")
                self.type_labels[(type_id, "bawah")].pack(anchor="w")
                
                # Kiri
                kiri_frame = tk.Frame(stats_grid, bg="white")
                kiri_frame.grid(row=1, column=0, padx=5, pady=2)
                
                tk.Label(kiri_frame, text="Kiri:", font=("Arial", 8), 
                        bg="white", fg="#2ecc71").pack(anchor="w")
                self.type_labels[(type_id, "kiri")] = tk.Label(kiri_frame, text="0", 
                                                              font=("Arial", 9, "bold"), 
                                                              bg="white", fg="#2ecc71")
                self.type_labels[(type_id, "kiri")].pack(anchor="w")
                
                # Kanan
                kanan_frame = tk.Frame(stats_grid, bg="white")
                kanan_frame.grid(row=1, column=1, padx=5, pady=2)
                
                tk.Label(kanan_frame, text="Kanan:", font=("Arial", 8), 
                        bg="white", fg="#f39c12").pack(anchor="w")
                self.type_labels[(type_id, "kanan")] = tk.Label(kanan_frame, text="0", 
                                                               font=("Arial", 9, "bold"), 
                                                               bg="white", fg="#f39c12")
                self.type_labels[(type_id, "kanan")].pack(anchor="w")
                
                # Total
                total_frame = tk.Frame(stats_grid, bg="white")
                total_frame.grid(row=0, column=2, rowspan=2, padx=10)
                
                tk.Label(total_frame, text="Total:", font=("Arial", 9), 
                        bg="white", fg="#2c3e50").pack(anchor="center")
                self.type_labels[(type_id, "total")] = tk.Label(total_frame, text="0", 
                                                               font=("Arial", 10, "bold"), 
                                                               bg="white", fg="#2c3e50")
                self.type_labels[(type_id, "total")].pack(anchor="center")
        
        # Tambahkan label untuk kecepatan dan kemacetan
        self.lbl_avg_speed = tk.Label(total_stats_grid, text="Rata-rata Kecepatan: 0 km/h", font=("Arial", 10), 
                                     bg="white", fg="#2c3e50", anchor="w")
        self.lbl_avg_speed.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 5))
        
        self.lbl_congestion = tk.Label(total_stats_grid, text="Tingkat Kemacetan: 0%", font=("Arial", 10), 
                                      bg="white", fg="#2c3e50", anchor="w")
        self.lbl_congestion.grid(row=4, column=0, columnspan=2, sticky="w", pady=5)
    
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
    
    def resize_frame(self, frame, max_width=1100, max_height=700):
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
        
        road_type = self.road_type.get()
        if road_type == "2_jalur":
            self.vehicle_count = {"atas": 0, "bawah": 0}
            self.vehicle_count_by_type = {"atas": defaultdict(int), "bawah": defaultdict(int)}
        elif road_type == "3_jalur":
            self.vehicle_count = {"atas": 0, "bawah": 0, "kanan": 0}
            self.vehicle_count_by_type = {"atas": defaultdict(int), "bawah": defaultdict(int), "kanan": defaultdict(int)}
        elif road_type == "4_jalur":
            self.vehicle_count = {"atas": 0, "bawah": 0, "kiri": 0, "kanan": 0}
            self.vehicle_count_by_type = {"atas": defaultdict(int), "bawah": defaultdict(int), "kiri": defaultdict(int), "kanan": defaultdict(int)}
            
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
        
        # Tentukan posisi garis virtual berdasarkan tipe jalan
        road_type = self.road_type.get()
        line_positions = self.line_positions[road_type]
        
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
                
                # Gambar garis virtual berdasarkan tipe jalan
                if road_type == "2_jalur":
                    # Garis horizontal untuk 2 jalur (atas-bawah)
                    line_y = int(height * line_positions["horizontal"])
                    cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 4)  # Kuning
                    
                    # Tambahkan teks label
                    cv2.putText(frame, "ARAH ATAS", (10, line_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "ARAH BAWAH", (width - 150, line_y + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    
                elif road_type == "3_jalur":
                    # Garis horizontal dan vertikal untuk 3 jalur
                    line_y = int(height * line_positions["horizontal"])
                    line_x = int(width * line_positions["vertical"])
                    
                    cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 4)  # Kuning
                    cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 255), 4)  # Kuning
                    
                    # Tambahkan teks label
                    cv2.putText(frame, "ATAS", (10, line_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "BAWAH", (10, line_y + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    cv2.putText(frame, "KANAN", (line_x + 10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                elif road_type == "4_jalur":
                    # Garis horizontal dan vertikal untuk perempatan
                    line_y = int(height * line_positions["horizontal"])
                    line_x = int(width * line_positions["vertical"])
                    
                    cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 4)  # Kuning
                    cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 255), 4)  # Kuning
                    
                    # Tambahkan teks label
                    cv2.putText(frame, "ATAS", (line_x - 40, line_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "BAWAH", (line_x - 40, line_y + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    cv2.putText(frame, "KIRI", (10, line_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, "KANAN", (width - 80, line_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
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
                    
                    # Deteksi persilangan garis virtual berdasarkan tipe jalan
                    if len(track) > 1:
                        if road_type == "2_jalur":
                            # Untuk 2 jalur: deteksi garis horizontal
                            prev_y = track[-2][1]
                            curr_y = track[-1][1]
                            
                            # Jika melewati garis dari atas ke bawah
                            if prev_y < line_y and curr_y >= line_y:
                                self.vehicle_count["bawah"] += 1
                                self.vehicle_count_by_type["bawah"][cls] += 1
                                self.save_to_db(track_id, "bawah", self.vehicle_speeds.get(track_id, 0), cls)
                            
                            # Jika melewati garis dari bawah ke atas
                            elif prev_y > line_y and curr_y <= line_y:
                                self.vehicle_count["atas"] += 1
                                self.vehicle_count_by_type["atas"][cls] += 1
                                self.save_to_db(track_id, "atas", self.vehicle_speeds.get(track_id, 0), cls)
                                
                        elif road_type == "3_jalur":
                            # Untuk 3 jalur: deteksi garis horizontal dan vertikal
                            prev_x, prev_y = track[-2]
                            curr_x, curr_y = track[-1]
                            
                            # Deteksi persilangan garis horizontal (atas-bawah)
                            if prev_y < line_y and curr_y >= line_y:
                                self.vehicle_count["bawah"] += 1
                                self.vehicle_count_by_type["bawah"][cls] += 1
                                self.save_to_db(track_id, "bawah", self.vehicle_speeds.get(track_id, 0), cls)
                            
                            elif prev_y > line_y and curr_y <= line_y:
                                self.vehicle_count["atas"] += 1
                                self.vehicle_count_by_type["atas"][cls] += 1
                                self.save_to_db(track_id, "atas", self.vehicle_speeds.get(track_id, 0), cls)
                            
                            # Deteksi persilangan garis vertikal (kanan)
                            if prev_x < line_x and curr_x >= line_x:
                                self.vehicle_count["kanan"] += 1
                                self.vehicle_count_by_type["kanan"][cls] += 1
                                self.save_to_db(track_id, "kanan", self.vehicle_speeds.get(track_id, 0), cls)
                                
                        elif road_type == "4_jalur":
                            # Untuk 4 jalur: deteksi garis horizontal dan vertikal
                            prev_x, prev_y = track[-2]
                            curr_x, curr_y = track[-1]
                            
                            # Deteksi persilangan garis horizontal (atas-bawah)
                            if prev_y < line_y and curr_y >= line_y:
                                # Tentukan kiri atau kanan berdasarkan posisi x
                                if curr_x < line_x:
                                    self.vehicle_count["bawah_kiri"] = self.vehicle_count.get("bawah_kiri", 0) + 1
                                    self.vehicle_count_by_type["bawah"][cls] += 1
                                    self.save_to_db(track_id, "bawah", self.vehicle_speeds.get(track_id, 0), cls)
                                else:
                                    self.vehicle_count["bawah_kanan"] = self.vehicle_count.get("bawah_kanan", 0) + 1
                                    self.vehicle_count_by_type["bawah"][cls] += 1
                                    self.save_to_db(track_id, "bawah", self.vehicle_speeds.get(track_id, 0), cls)
                            
                            elif prev_y > line_y and curr_y <= line_y:
                                # Tentukan kiri atau kanan berdasarkan posisi x
                                if curr_x < line_x:
                                    self.vehicle_count["atas_kiri"] = self.vehicle_count.get("atas_kiri", 0) + 1
                                    self.vehicle_count_by_type["atas"][cls] += 1
                                    self.save_to_db(track_id, "atas", self.vehicle_speeds.get(track_id, 0), cls)
                                else:
                                    self.vehicle_count["atas_kanan"] = self.vehicle_count.get("atas_kanan", 0) + 1
                                    self.vehicle_count_by_type["atas"][cls] += 1
                                    self.save_to_db(track_id, "atas", self.vehicle_speeds.get(track_id, 0), cls)
                            
                            # Deteksi persilangan garis vertikal (kiri-kanan)
                            if prev_x < line_x and curr_x >= line_x:
                                # Tentukan atas atau bawah berdasarkan posisi y
                                if curr_y < line_y:
                                    self.vehicle_count["kanan_atas"] = self.vehicle_count.get("kanan_atas", 0) + 1
                                    self.vehicle_count_by_type["kanan"][cls] += 1
                                    self.save_to_db(track_id, "kanan", self.vehicle_speeds.get(track_id, 0), cls)
                                else:
                                    self.vehicle_count["kanan_bawah"] = self.vehicle_count.get("kanan_bawah", 0) + 1
                                    self.vehicle_count_by_type["kanan"][cls] += 1
                                    self.save_to_db(track_id, "kanan", self.vehicle_speeds.get(track_id, 0), cls)
                            
                            elif prev_x > line_x and curr_x <= line_x:
                                # Tentukan atas atau bawah berdasarkan posisi y
                                if curr_y < line_y:
                                    self.vehicle_count["kiri_atas"] = self.vehicle_count.get("kiri_atas", 0) + 1
                                    self.vehicle_count_by_type["kiri"][cls] += 1
                                    self.save_to_db(track_id, "kiri", self.vehicle_speeds.get(track_id, 0), cls)
                                else:
                                    self.vehicle_count["kiri_bawah"] = self.vehicle_count.get("kiri_bawah", 0) + 1
                                    self.vehicle_count_by_type["kiri"][cls] += 1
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
        road_type = self.road_type.get()
        
        # Update statistik total
        if road_type == "2_jalur":
            total = self.vehicle_count["atas"] + self.vehicle_count["bawah"]
            if "atas" in self.stats_labels:
                self.stats_labels["atas"].config(text=f"Atas: {self.vehicle_count['atas']}")
                self.stats_labels["bawah"].config(text=f"Bawah: {self.vehicle_count['bawah']}")
                self.stats_labels["total"].config(text=f"Total: {total}")
                
            # Update statistik per jenis
            for type_id in [2, 3, 5, 7]:
                count_atas = self.vehicle_count_by_type["atas"].get(type_id, 0)
                count_bawah = self.vehicle_count_by_type["bawah"].get(type_id, 0)
                count_total = count_atas + count_bawah
                
                if (type_id, "atas") in self.type_labels:
                    self.type_labels[(type_id, "atas")].config(text=str(count_atas))
                    self.type_labels[(type_id, "bawah")].config(text=str(count_bawah))
                    self.type_labels[(type_id, "total")].config(text=str(count_total))
                    
        elif road_type == "3_jalur":
            total = self.vehicle_count["atas"] + self.vehicle_count["bawah"] + self.vehicle_count["kanan"]
            if "atas" in self.stats_labels:
                self.stats_labels["atas"].config(text=f"Atas: {self.vehicle_count['atas']}")
                self.stats_labels["bawah"].config(text=f"Bawah: {self.vehicle_count['bawah']}")
                self.stats_labels["kanan"].config(text=f"Kanan: {self.vehicle_count['kanan']}")
                self.stats_labels["total"].config(text=f"Total: {total}")
                
            # Update statistik per jenis
            for type_id in [2, 3, 5, 7]:
                count_atas = self.vehicle_count_by_type["atas"].get(type_id, 0)
                count_bawah = self.vehicle_count_by_type["bawah"].get(type_id, 0)
                count_kanan = self.vehicle_count_by_type["kanan"].get(type_id, 0)
                count_total = count_atas + count_bawah + count_kanan
                
                if (type_id, "atas") in self.type_labels:
                    self.type_labels[(type_id, "atas")].config(text=str(count_atas))
                    self.type_labels[(type_id, "bawah")].config(text=str(count_bawah))
                    self.type_labels[(type_id, "kanan")].config(text=str(count_kanan))
                    self.type_labels[(type_id, "total")].config(text=str(count_total))
                    
        elif road_type == "4_jalur":
            total = (self.vehicle_count.get("atas", 0) + self.vehicle_count.get("bawah", 0) + 
                     self.vehicle_count.get("kiri", 0) + self.vehicle_count.get("kanan", 0))
            
            if "atas" in self.stats_labels:
                self.stats_labels["atas"].config(text=f"Atas: {self.vehicle_count.get('atas', 0)}")
                self.stats_labels["bawah"].config(text=f"Bawah: {self.vehicle_count.get('bawah', 0)}")
                self.stats_labels["kiri"].config(text=f"Kiri: {self.vehicle_count.get('kiri', 0)}")
                self.stats_labels["kanan"].config(text=f"Kanan: {self.vehicle_count.get('kanan', 0)}")
                self.stats_labels["total"].config(text=f"Total: {total}")
                
            # Update statistik per jenis
            for type_id in [2, 3, 5, 7]:
                count_atas = self.vehicle_count_by_type["atas"].get(type_id, 0)
                count_bawah = self.vehicle_count_by_type["bawah"].get(type_id, 0)
                count_kiri = self.vehicle_count_by_type["kiri"].get(type_id, 0)
                count_kanan = self.vehicle_count_by_type["kanan"].get(type_id, 0)
                count_total = count_atas + count_bawah + count_kiri + count_kanan
                
                if (type_id, "atas") in self.type_labels:
                    self.type_labels[(type_id, "atas")].config(text=str(count_atas))
                    self.type_labels[(type_id, "bawah")].config(text=str(count_bawah))
                    self.type_labels[(type_id, "kiri")].config(text=str(count_kiri))
                    self.type_labels[(type_id, "kanan")].config(text=str(count_kanan))
                    self.type_labels[(type_id, "total")].config(text=str(count_total))
        
        # Update kecepatan dan kemacetan
        self.lbl_avg_speed.config(text=f"Rata-rata Kecepatan: {self.average_speed:.1f} km/h")
        self.lbl_congestion.config(text=f"Tingkat Kemacetan: {self.congestion_level:.1f}%")
    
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
                "location": "Bandung",
                "road_type": self.road_type.get()
            }
            collection.insert_one(data)
        except Exception as e:
            print(f"Error saving to database: {e}")

# Jalankan aplikasi
if __name__ == "__main__":
    root = tk.Tk()
    app = VehicleDetectionApp(root)
    root.mainloop()