import torchvision.transforms.functional as F
import sys
import os
import threading
import cv2
import numpy as np
import torch
from PIL import Image, ImageTk, ImageEnhance

# ==========================================
# Fix for torchvision compatibility
# ==========================================
sys.modules['torchvision.transforms.functional_tensor'] = F

import customtkinter as ctk
from tkinter import filedialog, messagebox, Canvas
from tkinterdnd2 import TkinterDnD, DND_FILES

try:
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet
except ImportError:
    pass

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")
CANVAS_BG = "#202020"  # More professional dark gray


class RealESRGANApp(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        self.title("Real-ESRGAN Advanced GUI")  # Professional Title
        self.geometry("1600x950")

        # === Core State ===
        self.input_image_path = None
        self.img_pil_left = None
        self.img_pil_right = None
        self.raw_ai_output_cv2 = None
        self.final_cv2_output = None

        # Debounce Timer
        self._debounce_timer = None
        self.controls = {}

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.upscaler = None

        # Viewport State
        self.zoom_level = 1.0
        self.pan_x, self.pan_y = 0, 0
        self.last_mouse_x, self.last_mouse_y = 0, 0

        # Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.create_sidebar()
        self.create_main_area()
        self.bind_events()
        self.check_models_exist()

    def create_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=340, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(self.sidebar, text="Configuration", font=("Arial", 20, "bold")).pack(pady=(20, 10))

        self.tabs = ctk.CTkTabview(self.sidebar, width=320)
        self.tabs.pack(padx=10, pady=10, expand=True, fill="both")

        self.tab_ai = self.tabs.add("Inference")
        self.tab_light = self.tabs.add("Lighting")
        self.tab_texture = self.tabs.add("Texture")

        # --- Tab 1: Inference Settings ---
        ctk.CTkLabel(self.tab_ai, text="Model Checkpoint:", anchor="w").pack(fill="x", pady=(5, 0))
        self.model_var = ctk.StringVar(value="RealESRGAN_x4plus_anime_6B.pth")
        ctk.CTkComboBox(self.tab_ai, values=["RealESRGAN_x4plus_anime_6B.pth", "RealESRGAN_x4plus.pth"],
                        variable=self.model_var, command=self.on_model_change).pack(fill="x", pady=5)

        self.var_tta = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(self.tab_ai, text="TTA Mode (High Quality)", variable=self.var_tta).pack(pady=10, anchor="w")

        self.create_compact_entry(self.tab_ai, "Scale:", "4", "entry_scale")
        self.create_compact_entry(self.tab_ai, "Tile Size:", "1000", "entry_tile")
        self.create_compact_entry(self.tab_ai, "Tile Pad:", "10", "entry_pad")

        # --- Tab 2: Lighting & Environment (Updated) ---
        # Gamma: For shadows
        self.create_sync_control(self.tab_light, "Gamma (Shadows)", 0.6, 1.4, 1.0, "val_gamma", step=0.01)
        # Brightness: New! For overall exposure
        self.create_sync_control(self.tab_light, "Brightness", 0.8, 1.2, 1.0, "val_brightness", step=0.01)
        # Contrast
        self.create_sync_control(self.tab_light, "Contrast", 0.8, 1.3, 1.0, "val_contrast", step=0.01)
        # Saturation
        self.create_sync_control(self.tab_light, "Saturation", 0.5, 1.5, 1.0, "val_saturation", step=0.01)
        # Temperature: New! For ambient color (Cool <-> Warm)
        self.create_sync_control(self.tab_light, "Temp (Cool/Warm)", -20, 20, 0, "val_temp", step=1,
                                 hint="-20 Blue, +20 Orange")

        # --- Tab 3: Texture & Details ---
        self.create_sync_control(self.tab_texture, "Bloom Intensity", 0, 100, 0, "val_bloom", step=1)
        self.create_sync_control(self.tab_texture, "Denoise Strength", 0, 20, 0, "val_smooth", step=1)
        self.create_sync_control(self.tab_texture, "Sharpness", 0, 1.0, 0, "val_sharpen", step=0.05)

        # === Action Buttons ===
        btn_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        btn_frame.pack(side="bottom", fill="x", padx=10, pady=20)

        self.btn_load = ctk.CTkButton(btn_frame, text="Load Image", command=self.select_image, height=35)
        self.btn_load.pack(fill="x", pady=5)

        self.btn_process = ctk.CTkButton(btn_frame, text="Start Processing", state="disabled",
                                         command=self.start_processing_thread, height=45, fg_color="#1F6AA5",
                                         hover_color="#144870")
        self.btn_process.pack(fill="x", pady=5)

        self.btn_save = ctk.CTkButton(btn_frame, text="Export Image", state="disabled", command=self.save_image,
                                      height=35, fg_color="green", hover_color="darkgreen")
        self.btn_save.pack(fill="x", pady=5)

        self.status_label = ctk.CTkLabel(btn_frame, text="Ready", text_color="gray", wraplength=300)
        self.status_label.pack(pady=5)

    def create_compact_entry(self, parent, label, default, attr):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="x", pady=2)
        ctk.CTkLabel(f, text=label, width=80, anchor="w").pack(side="left")
        e = ctk.CTkEntry(f, height=25)
        e.insert(0, default)
        e.pack(side="right", expand=True, fill="x")
        setattr(self, attr, e)

    def create_sync_control(self, parent, label_text, vmin, vmax, vdef, key, step=0.1, hint=""):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", pady=(8, 0))

        ctk.CTkLabel(frame, text=label_text, font=("Arial", 11, "bold"), anchor="w").pack(fill="x")

        ctrl_frame = ctk.CTkFrame(frame, fg_color="transparent")
        ctrl_frame.pack(fill="x", pady=0)

        entry = ctk.CTkEntry(ctrl_frame, width=60, height=22, font=("Arial", 11))
        entry.insert(0, str(vdef))
        entry.pack(side="right", padx=(5, 0))

        slider = ctk.CTkSlider(ctrl_frame, from_=vmin, to=vmax, number_of_steps=(vmax - vmin) / step, height=18)
        slider.set(vdef)
        slider.pack(side="right", fill="x", expand=True)

        if hint:
            ctk.CTkLabel(frame, text=hint, font=("Arial", 9), text_color="gray", anchor="w").pack(fill="x")

        def on_slider(val):
            txt_val = f"{int(val)}" if step >= 1 else f"{val:.2f}"
            if entry.get() != txt_val:
                entry.delete(0, "end")
                entry.insert(0, txt_val)
            self.trigger_debounce()

        def on_entry(event=None):
            try:
                val = float(entry.get())
                val = max(vmin, min(vmax, val))
                slider.set(val)
                self.trigger_debounce()
            except ValueError:
                pass

        slider.configure(command=on_slider)
        entry.bind("<Return>", on_entry)
        entry.bind("<FocusOut>", on_entry)

        self.controls[key] = {"slider": slider, "entry": entry}

    def trigger_debounce(self):
        if self.raw_ai_output_cv2 is None: return
        if self._debounce_timer:
            self.after_cancel(self._debounce_timer)
        self._debounce_timer = self.after(300, self.trigger_post_processing_task)

    def create_main_area(self):
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.canvas_container = ctk.CTkFrame(self.main_frame)
        self.canvas_container.pack(expand=True, fill="both")

        self.left_frame = ctk.CTkFrame(self.canvas_container)
        self.left_frame.pack(side="left", expand=True, fill="both", padx=2)
        ctk.CTkLabel(self.left_frame, text="Original", font=("Arial", 12, "bold")).pack()
        self.canvas_left = Canvas(self.left_frame, bg=CANVAS_BG, highlightthickness=0)
        self.canvas_left.pack(expand=True, fill="both")

        self.right_frame = ctk.CTkFrame(self.canvas_container)
        self.right_frame.pack(side="right", expand=True, fill="both", padx=2)
        ctk.CTkLabel(self.right_frame, text="Result", font=("Arial", 12, "bold"), text_color="#55FF55").pack()
        self.canvas_right = Canvas(self.right_frame, bg=CANVAS_BG, highlightthickness=0)
        self.canvas_right.pack(expand=True, fill="both")

    def bind_events(self):
        self.drop_target_register(DND_FILES)
        self.dnd_bind('<<Drop>>', self.on_drop)
        for c in [self.canvas_left, self.canvas_right]:
            c.bind("<ButtonPress-1>", self.on_mouse_down)
            c.bind("<B1-Motion>", self.on_mouse_drag)
            c.bind("<MouseWheel>", self.on_mouse_wheel)
            c.bind("<Button-4>", self.on_mouse_wheel)
            c.bind("<Button-5>", self.on_mouse_wheel)
        self.canvas_left.bind("<Configure>", lambda e: self.update_view())

    # ================= View Logic =================
    def on_mouse_down(self, event):
        self.last_mouse_x, self.last_mouse_y = event.x, event.y

    def on_mouse_drag(self, event):
        if not self.img_pil_left: return
        self.pan_x += event.x - self.last_mouse_x
        self.pan_y += event.y - self.last_mouse_y
        self.last_mouse_x, self.last_mouse_y = event.x, event.y
        self.update_view()

    def on_mouse_wheel(self, event):
        if not self.img_pil_left: return
        factor = 1.1 if (event.num == 4 or event.delta > 0) else 0.9
        self.zoom_level *= factor
        self.update_view()

    def update_view(self):
        if not self.img_pil_left: return
        cw, ch = self.canvas_left.winfo_width(), self.canvas_left.winfo_height()
        if cw < 10: return

        img_w, img_h = self.img_pil_left.size
        base_scale = min(cw / img_w, ch / img_h)
        final_scale = base_scale * self.zoom_level

        disp_w, disp_h = max(1, int(img_w * final_scale)), max(1, int(img_h * final_scale))
        cx, cy = cw / 2 + self.pan_x, ch / 2 + self.pan_y
        px, py = int(cx - disp_w / 2), int(cy - disp_h / 2)

        resample = Image.NEAREST if self.zoom_level > 3.0 else Image.BILINEAR

        bg_l = Image.new('RGB', (cw, ch), CANVAS_BG)
        bg_l.paste(self.img_pil_left.resize((disp_w, disp_h), resample), (px, py))
        self.tk_l = ImageTk.PhotoImage(bg_l)
        self.canvas_left.delete("all")
        self.canvas_left.create_image(0, 0, image=self.tk_l, anchor="nw")

        self.canvas_right.delete("all")
        if self.img_pil_right:
            bg_r = Image.new('RGB', (cw, ch), CANVAS_BG)
            bg_r.paste(self.img_pil_right.resize((disp_w, disp_h), resample), (px, py))
            self.tk_r = ImageTk.PhotoImage(bg_r)
            self.canvas_right.create_image(0, 0, image=self.tk_r, anchor="nw")

    # ================= Core Processing =================
    def start_processing_thread(self):
        if not self.input_image_path or not self.upscaler: return
        try:
            scale = float(self.entry_scale.get())
            tile = int(self.entry_tile.get())
            pad = int(self.entry_pad.get())
        except:
            return

        self.btn_process.configure(state="disabled")
        self.status_label.configure(text="Processing...")
        threading.Thread(target=self.run_ai_inference, args=(scale, tile, pad)).start()

    def run_ai_inference(self, scale, tile, pad):
        try:
            img = cv2.imread(self.input_image_path, cv2.IMREAD_UNCHANGED)
            self.upscaler.tile_size = tile
            self.upscaler.tile_pad = pad
            output, _ = self.upscaler.enhance(img, outscale=scale)
            self.raw_ai_output_cv2 = output
            self.trigger_debounce()
        except Exception as e:
            self.after(0, lambda: self.status_label.configure(text=f"Error: {e}", text_color="red"))
            self.after(0, lambda: self.btn_process.configure(state="normal"))

    def trigger_post_processing_task(self):
        self.status_label.configure(text="Rendering...")
        threading.Thread(target=self.do_post_processing).start()

    def do_post_processing(self):
        if self.raw_ai_output_cv2 is None: return

        try:
            gamma = float(self.controls["val_gamma"]["entry"].get())
            contrast = float(self.controls["val_contrast"]["entry"].get())
            saturation = float(self.controls["val_saturation"]["entry"].get())
            brightness = float(self.controls["val_brightness"]["entry"].get())
            temp = float(self.controls["val_temp"]["entry"].get())

            smooth = float(self.controls["val_smooth"]["entry"].get())
            bloom_val = float(self.controls["val_bloom"]["entry"].get())
            sharpen = float(self.controls["val_sharpen"]["entry"].get())
        except ValueError:
            return

        img_bgr = self.raw_ai_output_cv2.copy()

        # 1. Denoise
        if smooth > 0:
            sigma = int(smooth * 3)
            if sigma > 0: img_bgr = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=sigma, sigmaSpace=5)

        # 2. Bloom
        if bloom_val > 0:
            blur_img = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=5, sigmaY=5)
            alpha = (bloom_val / 100.0) * 0.35
            img_bgr = cv2.addWeighted(img_bgr, 1.0, blur_img, alpha, 0)

        # 3. Sharpen
        if sharpen > 0:
            kernel = np.array([[0, -1, 0], [-1, 5 + sharpen, -1], [0, -1, 0]], dtype=np.float32)
            kernel[1, 1] = 5 + sharpen - (sharpen * 0.5)
            img_bgr = cv2.filter2D(img_bgr, -1, kernel)

        # 4. Color Temperature (New!)
        # -20 (Blue/Cool) to +20 (Orange/Warm)
        if temp != 0:
            # Create a solid color overlay
            overlay = np.zeros_like(img_bgr)
            if temp > 0:  # Warm (Orange: 0, 165, 255 in BGR)
                overlay[:] = [0, 165, 255]
            else:  # Cool (Blue: 255, 165, 0 in BGR)
                overlay[:] = [255, 165, 0]

            # Strength mapping: 20 -> 0.15 opacity
            opacity = (abs(temp) / 100.0) * 0.5
            img_bgr = cv2.addWeighted(img_bgr, 1.0, overlay, opacity, 0)

        # Convert to PIL
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # 5. Brightness (New!)
        if abs(brightness - 1.0) > 0.01:
            pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness)

        # 6. Color
        if abs(saturation - 1.0) > 0.01:
            pil_img = ImageEnhance.Color(pil_img).enhance(saturation)

        # 7. Contrast
        if abs(contrast - 1.0) > 0.01:
            pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast)

        # 8. Gamma
        if abs(gamma - 1.0) > 0.01:
            np_img = np.array(pil_img).astype(np.float32) / 255.0
            np_img = np.power(np_img, 1.0 / gamma)
            np_img = (np_img * 255.0).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(np_img)

        self.img_pil_right = pil_img
        self.final_cv2_output = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        self.after(0, self.update_view)
        self.after(0, lambda: self.btn_process.configure(state="normal"))
        self.after(0, lambda: self.btn_save.configure(state="normal"))
        self.after(0, lambda: self.status_label.configure(text="Done"))

    # ================= Utils =================
    def check_models_exist(self):
        if not os.path.exists("models"): os.makedirs("models")
        threading.Thread(target=self.load_model).start()

    def on_model_change(self, choice):
        self.btn_process.configure(state="disabled")
        threading.Thread(target=self.load_model).start()

    def load_model(self):
        try:
            name = self.model_var.get()
            path = os.path.join("models", name)
            blocks = 6 if "anime_6B" in name else 23
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=blocks, num_grow_ch=32, scale=4)
            self.upscaler = RealESRGANer(scale=4, model_path=path, model=model, tile=1000, pre_pad=0, half=True,
                                         device=self.device)
            self.after(0, lambda: self.status_label.configure(text=f"Model Ready ({self.device})"))
            self.after(0, lambda: self.btn_process.configure(state="normal"))
        except:
            pass

    def on_drop(self, event):
        self.select_image(event.data.strip('{}'))

    def select_image(self, path=None):
        if not path: path = filedialog.askopenfilename()
        if path:
            self.input_image_path = path
            self.img_pil_left = Image.open(path).convert("RGB")
            self.img_pil_right = None
            self.raw_ai_output_cv2 = None
            self.update_view()

    def save_image(self):
        if self.img_pil_right:
            path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
            if path:
                cv2.imwrite(path, self.final_cv2_output)
                self.status_label.configure(text="Saved")


if __name__ == "__main__":
    app = RealESRGANApp()
    app.mainloop()