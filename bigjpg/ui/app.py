from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import customtkinter as ctk
import numpy as np
import torch
from tkinter import filedialog, messagebox
from tkinterdnd2 import DND_FILES, TkinterDnD

from bigjpg.core.image_io import cv_to_pil, read_image, write_image
from bigjpg.core.inference import ModelInfo, UpscaleEngine
from bigjpg.core.model_profiles import discover_models, display_name_for_model, filename_from_display_name
from bigjpg.core.processing import PostProcessParams, apply_post_processing, blend_restoration
from bigjpg.ui.viewer import CompareViewer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


_TEXT = {
    "en": {
        "tab_inference": "Inference",
        "tab_lighting": "Lighting",
        "tab_texture": "Texture",
        "model": "Model",
        "no_model": "No model files found",
        "refresh": "Refresh",
        "open_models": "Open models",
        "place_models": "Place model weights in ./models",
        "no_model_hint": "No model found. Put .pth/.pt/.ckpt/.safetensors files in ./models",
        "look": "Look",
        "preset_natural": "Natural",
        "preset_balanced": "Balanced",
        "preset_detailed": "Detailed",
        "ai_strength": "AI Restoration Strength",
        "ai_strength_hint": "Lower values preserve more of the conventional resize.",
        "scale": "Scale",
        "tile_size": "Tile Size",
        "tile_pad": "Tile Pad",
        "tta": "TTA x8 (much slower)",
        "tta_hint": "Runs eight geometric variants and averages them.",
        "gamma": "Gamma (Shadows)",
        "brightness": "Brightness",
        "contrast": "Contrast",
        "saturation": "Saturation",
        "temperature": "Temperature",
        "temperature_hint": "Channel-balanced cool/warm adjustment; no color overlay.",
        "bloom": "Bloom Intensity",
        "bloom_hint": "Bloom is applied only to extracted highlights.",
        "denoise": "Denoise Strength",
        "sharpen": "Sharpness",
        "sharpen_hint": "Normalized unsharp mask; it no longer raises global brightness.",
        "ready": "Ready",
        "load_image": "Load Image",
        "start_processing": "Start Processing",
        "export_image": "Export Image",
        "select_model_first": "Select a model file first.",
        "loading_model": "Loading {name} …",
        "model_ready": "Model ready · {architecture}",
        "model_load_failed": "Model load failed: {message}",
        "native": "native",
        "loaded": "Loaded {name} · {width}×{height}",
        "saved": "Saved {name}",
        "processing": "Processing …",
        "rendering": "Rendering preview …",
        "done": "Done · {width}×{height}",
        "inference_failed": "Inference failed: {message}",
        "render_failed": "Render failed: {message}",
        "invalid_value": "Invalid value for {key}",
        "scale_positive": "Scale must be greater than zero",
        "tile_nonnegative": "Tile Size cannot be negative",
        "pad_nonnegative": "Tile Pad cannot be negative",
        "dialog_inference": "Inference settings",
        "dialog_load": "Load image",
        "dialog_export": "Export image",
        "dialog_models": "Open model folder",
        "dialog_cuda": "CUDA unavailable",
        "cuda_unavailable_status": "CUDA unavailable · model loading is blocked to prevent accidental CPU inference.",
        "cuda_unavailable_body": (
            "bigjpg detected a CPU-only/unavailable CUDA PyTorch environment.\n\n"
            "torch: {torch_version}\n"
            "PyTorch CUDA runtime: {cuda_runtime}\n"
            "torch.cuda.is_available(): False\n\n"
            "The app will not silently run the SR model on CPU. Repair the bigjpg Conda environment, then restart."
        ),
    },
    "zh": {
        "tab_inference": "推理",
        "tab_lighting": "光照",
        "tab_texture": "纹理",
        "model": "模型",
        "no_model": "未找到模型文件",
        "refresh": "刷新",
        "open_models": "打开模型目录",
        "place_models": "请将模型权重放入 ./models",
        "no_model_hint": "未找到模型。请把 .pth/.pt/.ckpt/.safetensors 文件放入 ./models",
        "look": "效果预设",
        "preset_natural": "自然",
        "preset_balanced": "均衡",
        "preset_detailed": "细节",
        "ai_strength": "AI 修复强度",
        "ai_strength_hint": "数值越低，越多保留常规插值结果，可减轻 AI 过度修复感。",
        "scale": "放大倍率",
        "tile_size": "分块尺寸",
        "tile_pad": "分块边缘",
        "tta": "TTA x8（速度明显变慢）",
        "tta_hint": "执行 8 种几何变换并对结果取平均。",
        "gamma": "Gamma（暗部）",
        "brightness": "亮度",
        "contrast": "对比度",
        "saturation": "饱和度",
        "temperature": "色温",
        "temperature_hint": "使用通道平衡进行冷暖调整，不再叠加纯色蒙版。",
        "bloom": "泛光强度",
        "bloom_hint": "只对提取出的高亮区域应用 Bloom。",
        "denoise": "降噪强度",
        "sharpen": "锐化",
        "sharpen_hint": "使用归一化反遮罩锐化，不会再整体抬高亮度。",
        "ready": "就绪",
        "load_image": "载入图片",
        "start_processing": "开始处理",
        "export_image": "导出图片",
        "select_model_first": "请先选择模型文件。",
        "loading_model": "正在加载 {name} …",
        "model_ready": "模型已就绪 · {architecture}",
        "model_load_failed": "模型加载失败：{message}",
        "native": "原生倍率",
        "loaded": "已载入 {name} · {width}×{height}",
        "saved": "已保存 {name}",
        "processing": "正在处理 …",
        "rendering": "正在生成预览 …",
        "done": "完成 · {width}×{height}",
        "inference_failed": "推理失败：{message}",
        "render_failed": "预览生成失败：{message}",
        "invalid_value": "{key} 的数值无效",
        "scale_positive": "放大倍率必须大于 0",
        "tile_nonnegative": "分块尺寸不能为负数",
        "pad_nonnegative": "分块边缘不能为负数",
        "dialog_inference": "推理设置",
        "dialog_load": "载入图片",
        "dialog_export": "导出图片",
        "dialog_models": "打开模型目录",
        "dialog_cuda": "CUDA 不可用",
        "cuda_unavailable_status": "CUDA 不可用 · 已阻止模型自动回退到 CPU 推理。",
        "cuda_unavailable_body": (
            "bigjpg 检测到当前 PyTorch 无法使用 CUDA。\n\n"
            "torch：{torch_version}\n"
            "PyTorch CUDA runtime：{cuda_runtime}\n"
            "torch.cuda.is_available()：False\n\n"
            "程序不会静默使用 CPU 跑超分模型。请修复 bigjpg Conda 环境后重新启动。"
        ),
    },
}


class BigJPGApp(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        self.language = "zh"
        self.title("bigjpg")
        self.geometry("1560x940")
        self.minsize(1180, 760)

        self.cuda_available = bool(torch.cuda.is_available())
        self.device = torch.device("cuda:0" if self.cuda_available else "cpu")
        if self.cuda_available:
            torch.backends.cudnn.benchmark = True

        self.worker_events: queue.Queue = queue.Queue()
        self.engine: UpscaleEngine | None = None
        self.model_info: ModelInfo | None = None
        self.model_paths: list[Path] = []
        self.model_load_generation = 0
        self.inference_generation = 0
        self.post_generation = 0
        self._post_after_id = None

        self.input_path: Path | None = None
        self.input_cv2: np.ndarray | None = None
        self.model_output_cv2: np.ndarray | None = None
        self.final_cv2_output: np.ndarray | None = None
        self.controls: dict[str, dict] = {}
        self.compact_labels: dict[str, ctk.CTkLabel] = {}
        self.preset_key = "balanced"
        self._tab_names: dict[str, str] = {}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main_area()
        self._bind_events()
        self.after(50, self._poll_worker_events)
        self.refresh_models(load_selected=self.cuda_available)
        if not self.cuda_available:
            self.after(250, self._show_cuda_warning)

    def _t(self, key: str, **kwargs) -> str:
        text = _TEXT[self.language][key]
        return text.format(**kwargs) if kwargs else text

    # ------------------------------ UI construction ------------------------------
    def _build_sidebar(self) -> None:
        self.sidebar = ctk.CTkFrame(self, width=360, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        header = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        header.pack(fill="x", padx=16, pady=(18, 8))
        title_row = ctk.CTkFrame(header, fg_color="transparent")
        title_row.pack(fill="x")
        ctk.CTkLabel(title_row, text="bigjpg", font=("Arial", 24, "bold")).pack(side="left", anchor="w")
        self.language_switch = ctk.CTkSegmentedButton(
            title_row,
            values=["中文", "English"],
            command=self._on_language_change,
            width=142,
        )
        self.language_switch.set("中文")
        self.language_switch.pack(side="right")

        self.device_label = ctk.CTkLabel(header, text=self._device_text(), text_color="#8D96A0", font=("Arial", 11))
        self.device_label.pack(anchor="w", pady=(2, 0))

        self.tabs = ctk.CTkTabview(self.sidebar, width=332)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(4, 8))
        self._tab_names = {
            "ai": self._t("tab_inference"),
            "light": self._t("tab_lighting"),
            "texture": self._t("tab_texture"),
        }
        self.tab_ai = self.tabs.add(self._tab_names["ai"])
        self.tab_light = self.tabs.add(self._tab_names["light"])
        self.tab_texture = self.tabs.add(self._tab_names["texture"])

        self._build_inference_tab()
        self._build_lighting_tab()
        self._build_texture_tab()

        actions = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        actions.pack(side="bottom", fill="x", padx=12, pady=(4, 14))

        self.progress = ctk.CTkProgressBar(actions)
        self.progress.set(0.0)
        self.progress.pack(fill="x", pady=(0, 7))

        self.status_label = ctk.CTkLabel(actions, text=self._t("ready"), text_color="#A8AFB7", wraplength=320, justify="left")
        self.status_label.pack(fill="x", pady=(0, 8))

        self.btn_load = ctk.CTkButton(actions, text=self._t("load_image"), command=self.select_image, height=36)
        self.btn_load.pack(fill="x", pady=4)
        self.btn_process = ctk.CTkButton(actions, text=self._t("start_processing"), command=self.start_processing, height=44, state="disabled")
        self.btn_process.pack(fill="x", pady=4)
        self.btn_save = ctk.CTkButton(actions, text=self._t("export_image"), command=self.save_image, height=36, state="disabled")
        self.btn_save.pack(fill="x", pady=4)

    def _build_inference_tab(self) -> None:
        self.model_title_label = ctk.CTkLabel(self.tab_ai, text=self._t("model"), font=("Arial", 12, "bold"), anchor="w")
        self.model_title_label.pack(fill="x", pady=(8, 2))
        self.model_var = ctk.StringVar(value=self._t("no_model"))
        self.model_combo = ctk.CTkComboBox(self.tab_ai, values=[self._t("no_model")], variable=self.model_var, command=self.on_model_change)
        self.model_combo.pack(fill="x", pady=(0, 5))

        model_buttons = ctk.CTkFrame(self.tab_ai, fg_color="transparent")
        model_buttons.pack(fill="x", pady=(0, 10))
        self.btn_refresh_models = ctk.CTkButton(model_buttons, text=self._t("refresh"), width=90, command=lambda: self.refresh_models(load_selected=False))
        self.btn_refresh_models.pack(side="left")
        self.btn_open_models = ctk.CTkButton(model_buttons, text=self._t("open_models"), width=120, command=self.open_model_folder)
        self.btn_open_models.pack(side="right")

        self.model_meta_label = ctk.CTkLabel(self.tab_ai, text=self._t("place_models"), text_color="#89919A", wraplength=300, justify="left", anchor="w")
        self.model_meta_label.pack(fill="x", pady=(0, 8))

        self.look_label = ctk.CTkLabel(self.tab_ai, text=self._t("look"), font=("Arial", 12, "bold"), anchor="w")
        self.look_label.pack(fill="x", pady=(4, 2))
        self.preset_var = ctk.StringVar(value=self._t("preset_balanced"))
        self.preset_button = ctk.CTkSegmentedButton(
            self.tab_ai,
            values=self._preset_display_values(),
            variable=self.preset_var,
            command=self.apply_preset,
        )
        self.preset_button.pack(fill="x", pady=(0, 8))

        self._create_sync_control(
            self.tab_ai,
            "ai_strength",
            0,
            100,
            78,
            "ai_strength",
            step=1,
            hint_key="ai_strength_hint",
        )
        self._create_compact_entry(self.tab_ai, "scale", "4", "entry_scale")
        self._create_compact_entry(self.tab_ai, "tile_size", "512", "entry_tile")
        self._create_compact_entry(self.tab_ai, "tile_pad", "16", "entry_pad")

        self.var_tta = ctk.BooleanVar(value=False)
        self.tta_checkbox = ctk.CTkCheckBox(self.tab_ai, text=self._t("tta"), variable=self.var_tta)
        self.tta_checkbox.pack(anchor="w", pady=(10, 4))
        self.tta_hint_label = ctk.CTkLabel(self.tab_ai, text=self._t("tta_hint"), text_color="#89919A", wraplength=300, justify="left")
        self.tta_hint_label.pack(fill="x")

    def _build_lighting_tab(self) -> None:
        self._create_sync_control(self.tab_light, "gamma", 0.6, 1.4, 1.0, "gamma", step=0.01)
        self._create_sync_control(self.tab_light, "brightness", 0.8, 1.2, 1.0, "brightness", step=0.01)
        self._create_sync_control(self.tab_light, "contrast", 0.8, 1.3, 1.0, "contrast", step=0.01)
        self._create_sync_control(self.tab_light, "saturation", 0.5, 1.5, 1.0, "saturation", step=0.01)
        self._create_sync_control(
            self.tab_light,
            "temperature",
            -20,
            20,
            0,
            "temperature",
            step=1,
            hint_key="temperature_hint",
        )

    def _build_texture_tab(self) -> None:
        self._create_sync_control(
            self.tab_texture,
            "bloom",
            0,
            100,
            0,
            "bloom",
            step=1,
            hint_key="bloom_hint",
        )
        self._create_sync_control(self.tab_texture, "denoise", 0, 20, 0, "denoise", step=1)
        self._create_sync_control(
            self.tab_texture,
            "sharpen",
            0,
            0.5,
            0,
            "sharpen",
            step=0.01,
            hint_key="sharpen_hint",
        )

    def _build_main_area(self) -> None:
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=12, pady=12)
        self.viewer = CompareViewer(self.main_frame, language=self.language)
        self.viewer.pack(expand=True, fill="both")

    def _create_compact_entry(self, parent, label_key: str, default: str, attr: str) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", pady=3)
        label = ctk.CTkLabel(frame, text=self._t(label_key), width=92, anchor="w")
        label.pack(side="left")
        entry = ctk.CTkEntry(frame, height=28)
        entry.insert(0, default)
        entry.pack(side="right", expand=True, fill="x")
        self.compact_labels[attr] = label
        setattr(self, attr, entry)

    def _create_sync_control(
        self,
        parent,
        label_key: str,
        minimum: float,
        maximum: float,
        default: float,
        key: str,
        step: float,
        hint_key: str | None = None,
    ) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", pady=(8, 0))
        label_widget = ctk.CTkLabel(frame, text=self._t(label_key), font=("Arial", 11, "bold"), anchor="w")
        label_widget.pack(fill="x")
        row = ctk.CTkFrame(frame, fg_color="transparent")
        row.pack(fill="x")
        entry = ctk.CTkEntry(row, width=62, height=24, font=("Arial", 11))
        entry.insert(0, self._format_control_value(default, step))
        entry.pack(side="right", padx=(7, 0))
        slider = ctk.CTkSlider(
            row,
            from_=minimum,
            to=maximum,
            number_of_steps=max(1, int(round((maximum - minimum) / step))),
            height=18,
        )
        slider.set(default)
        slider.pack(side="right", fill="x", expand=True)

        hint_widget = None
        if hint_key:
            hint_widget = ctk.CTkLabel(
                frame,
                text=self._t(hint_key),
                text_color="#89919A",
                font=("Arial", 9),
                anchor="w",
                justify="left",
                wraplength=300,
            )
            hint_widget.pack(fill="x", pady=(2, 0))

        def on_slider(value: float) -> None:
            value = float(value)
            text = self._format_control_value(value, step)
            if entry.get() != text:
                entry.delete(0, "end")
                entry.insert(0, text)
            self.schedule_post_processing()

        def on_entry(_event=None) -> None:
            try:
                value = float(entry.get())
            except ValueError:
                value = float(slider.get())
            value = max(minimum, min(maximum, value))
            slider.set(value)
            entry.delete(0, "end")
            entry.insert(0, self._format_control_value(value, step))
            self.schedule_post_processing()

        slider.configure(command=on_slider)
        entry.bind("<Return>", on_entry)
        entry.bind("<FocusOut>", on_entry)
        self.controls[key] = {
            "slider": slider,
            "entry": entry,
            "min": minimum,
            "max": maximum,
            "step": step,
            "label_widget": label_widget,
            "label_key": label_key,
            "hint_widget": hint_widget,
            "hint_key": hint_key,
        }

    @staticmethod
    def _format_control_value(value: float, step: float) -> str:
        return str(int(round(value))) if step >= 1 else f"{value:.2f}"

    # ------------------------------ Language ------------------------------
    def _preset_display_values(self) -> list[str]:
        return [self._t("preset_natural"), self._t("preset_balanced"), self._t("preset_detailed")]

    def _preset_display_for_key(self, key: str) -> str:
        return self._t(f"preset_{key}")

    def _preset_key_from_display(self, value: str) -> str:
        for key in ("natural", "balanced", "detailed"):
            if value == self._t(f"preset_{key}"):
                return key
        return self.preset_key

    def _on_language_change(self, choice: str) -> None:
        new_language = "zh" if choice == "中文" else "en"
        if new_language == self.language:
            return

        current_tab_name = self.tabs.get()
        current_tab_key = next((key for key, name in self._tab_names.items() if name == current_tab_name), "ai")
        old_tab_names = dict(self._tab_names)
        self.language = new_language

        new_tab_names = {
            "ai": self._t("tab_inference"),
            "light": self._t("tab_lighting"),
            "texture": self._t("tab_texture"),
        }
        for key in ("ai", "light", "texture"):
            old_name = old_tab_names[key]
            new_name = new_tab_names[key]
            if old_name != new_name:
                self.tabs.rename(old_name, new_name)
        self._tab_names = new_tab_names
        self.tabs.set(self._tab_names[current_tab_key])

        self.device_label.configure(text=self._device_text())
        self.model_title_label.configure(text=self._t("model"))
        self.btn_refresh_models.configure(text=self._t("refresh"))
        self.btn_open_models.configure(text=self._t("open_models"))
        self.look_label.configure(text=self._t("look"))
        self.tta_checkbox.configure(text=self._t("tta"))
        self.tta_hint_label.configure(text=self._t("tta_hint"))
        self.btn_load.configure(text=self._t("load_image"))
        self.btn_process.configure(text=self._t("start_processing"))
        self.btn_save.configure(text=self._t("export_image"))

        for control in self.controls.values():
            control["label_widget"].configure(text=self._t(control["label_key"]))
            if control["hint_widget"] is not None and control["hint_key"] is not None:
                control["hint_widget"].configure(text=self._t(control["hint_key"]))

        self.compact_labels["entry_scale"].configure(text=self._t("scale"))
        self.compact_labels["entry_tile"].configure(text=self._t("tile_size"))
        self.compact_labels["entry_pad"].configure(text=self._t("tile_pad"))

        preset_values = self._preset_display_values()
        self.preset_button.configure(values=preset_values)
        preset_display = self._preset_display_for_key(self.preset_key)
        self.preset_var.set(preset_display)
        self.preset_button.set(preset_display)
        self.viewer.set_language(self.language)

        if self.model_info is not None and self.engine is not None:
            self._set_loaded_model_meta()
        elif self.model_paths:
            self._update_model_path_hint()
        else:
            self.model_combo.configure(values=[self._t("no_model")])
            self.model_var.set(self._t("no_model"))
            self.model_meta_label.configure(text=self._t("no_model_hint"))

        if not self.cuda_available:
            self._set_status(self._t("cuda_unavailable_status"), error=True)

    # ------------------------------ Model handling ------------------------------
    def refresh_models(self, load_selected: bool = False) -> None:
        previous_filename = filename_from_display_name(self.model_var.get(), self.model_paths)
        self.model_paths = discover_models(MODEL_DIR)
        if not self.model_paths:
            self.model_combo.configure(values=[self._t("no_model")])
            self.model_var.set(self._t("no_model"))
            self.model_meta_label.configure(text=self._t("no_model_hint"))
            self.btn_process.configure(state="disabled")
            return

        displays = [display_name_for_model(path) for path in self.model_paths]
        self.model_combo.configure(values=displays)
        selected = None
        if previous_filename:
            for path in self.model_paths:
                if path.name == previous_filename:
                    selected = display_name_for_model(path)
                    break
        if selected is None:
            preferred = next((path for path in self.model_paths if path.name == "RealESRGAN_x4plus_anime_6B.pth"), None)
            selected = display_name_for_model(preferred or self.model_paths[0])
        self.model_var.set(selected)
        self._update_model_path_hint()

        if not self.cuda_available:
            self.engine = None
            self.model_info = None
            self.btn_process.configure(state="disabled")
            self._set_status(self._t("cuda_unavailable_status"), error=True)
            return

        if load_selected or self.engine is None:
            self.load_selected_model()

    def _selected_model_path(self) -> Path | None:
        filename = filename_from_display_name(self.model_var.get(), self.model_paths)
        if filename is None:
            return None
        for path in self.model_paths:
            if path.name == filename:
                return path
        return None

    def _update_model_path_hint(self) -> None:
        path = self._selected_model_path()
        if path is None:
            return
        self.model_meta_label.configure(text=path.name)

    def on_model_change(self, _choice: str) -> None:
        self._update_model_path_hint()
        self.load_selected_model()

    def load_selected_model(self) -> None:
        if not self.cuda_available:
            self.engine = None
            self.model_info = None
            self.btn_process.configure(state="disabled")
            self._set_status(self._t("cuda_unavailable_status"), error=True)
            return

        path = self._selected_model_path()
        if path is None:
            self._set_status(self._t("select_model_first"), error=True)
            return
        self.model_load_generation += 1
        generation = self.model_load_generation
        old_engine = self.engine
        self.engine = None
        self.model_info = None
        self.btn_process.configure(state="disabled")
        self.progress.set(0.0)
        self._set_status(self._t("loading_model", name=path.name))

        def worker() -> None:
            try:
                if old_engine is not None:
                    old_engine.unload()
                engine = UpscaleEngine(path, self.device)
                info = engine.load()
                self.worker_events.put(("model_loaded", generation, engine, info))
            except Exception as exc:
                self.worker_events.put(("model_error", generation, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _set_loaded_model_meta(self) -> None:
        if self.model_info is None or self.engine is None:
            return
        precision = "FP16" if self.engine.use_half else "FP32"
        self.model_meta_label.configure(
            text=f"{self.model_info.path.name}\n{self.model_info.architecture} · {self._t('native')} {self.model_info.scale}× · {precision}"
        )

    def open_model_folder(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(MODEL_DIR)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(MODEL_DIR)])
            else:
                subprocess.Popen(["xdg-open", str(MODEL_DIR)])
        except Exception as exc:
            messagebox.showerror(self._t("dialog_models"), str(exc))

    # ------------------------------ Image handling ------------------------------
    def _bind_events(self) -> None:
        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<Drop>>", self.on_drop)

    def on_drop(self, event) -> None:
        paths = self.tk.splitlist(event.data)
        if paths:
            self.select_image(paths[0])

    def select_image(self, path: str | Path | None = None) -> None:
        if path is None:
            chosen = filedialog.askopenfilename(
                filetypes=[
                    ("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                    ("All files", "*.*"),
                ]
            )
            if not chosen:
                return
            path = chosen
        image_path = Path(path)
        try:
            image = read_image(image_path)
        except Exception as exc:
            messagebox.showerror(self._t("dialog_load"), str(exc))
            return
        self.input_path = image_path
        self.input_cv2 = image
        self.model_output_cv2 = None
        self.final_cv2_output = None
        self.viewer.set_images(cv_to_pil(image), None)
        self.btn_save.configure(state="disabled")
        self.progress.set(0.0)
        if self.engine is not None and self.cuda_available:
            self.btn_process.configure(state="normal")
        self._set_status(self._t("loaded", name=image_path.name, width=image.shape[1], height=image.shape[0]))

    def save_image(self) -> None:
        if self.final_cv2_output is None:
            return
        default_name = "enhanced.png"
        if self.input_path is not None:
            default_name = f"{self.input_path.stem}_bigjpg.png"
        chosen = filedialog.asksaveasfilename(
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("WebP", "*.webp")],
        )
        if not chosen:
            return
        try:
            write_image(Path(chosen), self.final_cv2_output)
            self._set_status(self._t("saved", name=Path(chosen).name))
        except Exception as exc:
            messagebox.showerror(self._t("dialog_export"), str(exc))

    # ------------------------------ Inference ------------------------------
    def start_processing(self) -> None:
        if self.input_cv2 is None or self.engine is None or not self.cuda_available:
            if not self.cuda_available:
                self._set_status(self._t("cuda_unavailable_status"), error=True)
            return
        try:
            scale = float(self.entry_scale.get())
            tile_size = int(self.entry_tile.get())
            tile_pad = int(self.entry_pad.get())
            if scale <= 0:
                raise ValueError(self._t("scale_positive"))
            if tile_size < 0:
                raise ValueError(self._t("tile_nonnegative"))
            if tile_pad < 0:
                raise ValueError(self._t("pad_nonnegative"))
        except ValueError as exc:
            messagebox.showerror(self._t("dialog_inference"), str(exc))
            return

        source = self.input_cv2.copy()
        engine = self.engine
        tta = bool(self.var_tta.get())
        self.model_output_cv2 = None
        self.final_cv2_output = None
        self.viewer.set_result(None)
        self.inference_generation += 1
        generation = self.inference_generation
        self.btn_process.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        self.progress.set(0.0)
        self._set_status(self._t("processing"))

        def progress(fraction: float, label: str) -> None:
            self.worker_events.put(("progress", generation, float(fraction), label))

        def worker() -> None:
            try:
                output = engine.upscale(
                    source,
                    outscale=scale,
                    tile_size=tile_size,
                    tile_pad=tile_pad,
                    tta=tta,
                    progress=progress,
                )
                self.worker_events.put(("inference_done", generation, output))
            except Exception as exc:
                self.worker_events.put(("inference_error", generation, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------ Post-processing ------------------------------
    def schedule_post_processing(self) -> None:
        if self.model_output_cv2 is None or self.input_cv2 is None:
            return
        if self._post_after_id is not None:
            self.after_cancel(self._post_after_id)
        self._post_after_id = self.after(220, self._start_post_processing)

    def _start_post_processing(self) -> None:
        self._post_after_id = None
        if self.model_output_cv2 is None or self.input_cv2 is None:
            return
        try:
            strength = self._control_value("ai_strength") / 100.0
            params = PostProcessParams(
                gamma=self._control_value("gamma"),
                brightness=self._control_value("brightness"),
                contrast=self._control_value("contrast"),
                saturation=self._control_value("saturation"),
                temperature=self._control_value("temperature"),
                denoise=self._control_value("denoise"),
                bloom=self._control_value("bloom"),
                sharpen=self._control_value("sharpen"),
            )
        except ValueError as exc:
            self._set_status(str(exc), error=True)
            return

        source = self.input_cv2.copy()
        enhanced = self.model_output_cv2.copy()
        self.post_generation += 1
        generation = self.post_generation
        self._set_status(self._t("rendering"))

        def worker() -> None:
            try:
                restored = blend_restoration(source, enhanced, strength)
                final = apply_post_processing(restored, params)
                self.worker_events.put(("post_done", generation, final))
            except Exception as exc:
                self.worker_events.put(("post_error", generation, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _control_value(self, key: str) -> float:
        control = self.controls[key]
        try:
            value = float(control["entry"].get())
        except ValueError as exc:
            raise ValueError(self._t("invalid_value", key=key)) from exc
        value = max(float(control["min"]), min(float(control["max"]), value))
        return value

    def _set_control(self, key: str, value: float) -> None:
        control = self.controls[key]
        value = max(float(control["min"]), min(float(control["max"]), float(value)))
        control["slider"].set(value)
        control["entry"].delete(0, "end")
        control["entry"].insert(0, self._format_control_value(value, float(control["step"])))

    def apply_preset(self, preset_display: str) -> None:
        preset = self._preset_key_from_display(preset_display)
        self.preset_key = preset
        if preset == "natural":
            values = {"ai_strength": 65, "sharpen": 0.0, "bloom": 0, "denoise": 0}
        elif preset == "detailed":
            values = {"ai_strength": 100, "sharpen": 0.18, "bloom": 0, "denoise": 0}
        else:
            values = {"ai_strength": 78, "sharpen": 0.06, "bloom": 0, "denoise": 0}
        for key, value in values.items():
            self._set_control(key, value)
        self.schedule_post_processing()

    # ------------------------------ Worker event bridge ------------------------------
    def _poll_worker_events(self) -> None:
        try:
            while True:
                event = self.worker_events.get_nowait()
                kind = event[0]
                if kind == "model_loaded":
                    _, generation, engine, info = event
                    if generation == self.model_load_generation:
                        self.engine = engine
                        self.model_info = info
                        self._set_loaded_model_meta()
                        self.progress.set(0.0)
                        self._set_status(self._t("model_ready", architecture=info.architecture))
                        if self.input_cv2 is not None:
                            self.btn_process.configure(state="normal")
                    else:
                        engine.unload()
                elif kind == "model_error":
                    _, generation, message = event
                    if generation == self.model_load_generation:
                        self.engine = None
                        self.model_info = None
                        self.btn_process.configure(state="disabled")
                        self._set_status(self._t("model_load_failed", message=message), error=True)
                elif kind == "progress":
                    _, generation, fraction, label = event
                    if generation == self.inference_generation:
                        self.progress.set(max(0.0, min(1.0, fraction)))
                        self._set_status(label)
                elif kind == "inference_done":
                    _, generation, output = event
                    if generation == self.inference_generation:
                        self.model_output_cv2 = output
                        self.progress.set(1.0)
                        self.btn_process.configure(state="normal" if self.engine is not None else "disabled")
                        self.schedule_post_processing()
                elif kind == "inference_error":
                    _, generation, message = event
                    if generation == self.inference_generation:
                        self.btn_process.configure(state="normal" if self.engine is not None else "disabled")
                        self._set_status(self._t("inference_failed", message=message), error=True)
                elif kind == "post_done":
                    _, generation, final = event
                    if generation == self.post_generation:
                        self.final_cv2_output = final
                        self.viewer.set_result(cv_to_pil(final))
                        self.btn_save.configure(state="normal")
                        self._set_status(self._t("done", width=final.shape[1], height=final.shape[0]))
                elif kind == "post_error":
                    _, generation, message = event
                    if generation == self.post_generation:
                        self._set_status(self._t("render_failed", message=message), error=True)
        except queue.Empty:
            pass
        self.after(50, self._poll_worker_events)

    # ------------------------------ Device diagnostics ------------------------------
    def _device_text(self) -> str:
        if self.cuda_available:
            return f"CUDA · {torch.cuda.get_device_name(0)} · torch {torch.__version__}"
        runtime = torch.version.cuda if torch.version.cuda is not None else "None"
        return f"CPU ONLY · torch {torch.__version__} · CUDA runtime {runtime}"

    def _show_cuda_warning(self) -> None:
        runtime = torch.version.cuda if torch.version.cuda is not None else "None"
        self._set_status(self._t("cuda_unavailable_status"), error=True)
        messagebox.showwarning(
            self._t("dialog_cuda"),
            self._t("cuda_unavailable_body", torch_version=torch.__version__, cuda_runtime=runtime),
        )

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status_label.configure(text=text, text_color="#FF6B6B" if error else "#A8AFB7")


def run_app() -> None:
    app = BigJPGApp()
    app.mainloop()
