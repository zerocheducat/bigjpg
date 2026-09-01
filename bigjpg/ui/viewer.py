from __future__ import annotations

import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageTk

CANVAS_BG = "#181A1D"
DIVIDER_COLOR = "#FFFFFF"
TEXT_COLOR = "#FFFFFF"
MUTED_TEXT_COLOR = "#B5BBC3"

if hasattr(Image, "Resampling"):
    _LANCZOS = Image.Resampling.LANCZOS
else:
    _LANCZOS = Image.LANCZOS


_VIEWER_TEXT = {
    "en": {
        "preview": "Preview",
        "compare": "Compare",
        "result": "Result",
        "fit": "Fit",
        "original": "Original",
        "enhanced": "Enhanced",
        "drop": "Drop an image here",
    },
    "zh": {
        "preview": "预览",
        "compare": "对比",
        "result": "结果",
        "fit": "适应窗口",
        "original": "原图",
        "enhanced": "增强后",
        "drop": "将图片拖到这里",
    },
}


class CompareViewer(ctk.CTkFrame):
    """Before/after viewer with a screen-space wipe divider.

    The previous implementation rebuilt/cropped a PhotoImage for every slider
    event. On Windows/Tk that is both expensive and prone to visible flashing.
    This implementation keeps two persistent Canvas widgets instead:

    - the base canvas always covers the whole viewport;
    - the enhanced canvas is clipped by changing only its widget geometry.

    Dragging the comparison slider therefore performs no PIL resize, crop, or
    ImageTk.PhotoImage allocation. The divider position is also defined in
    viewport coordinates, so it stays aligned after zooming or panning.
    """

    def __init__(self, master, language: str = "zh"):
        super().__init__(master, fg_color="transparent")
        self.language = language if language in _VIEWER_TEXT else "en"

        self.original: Image.Image | None = None
        self.result: Image.Image | None = None
        self._display_original: Image.Image | None = None

        self._scaled_original: Image.Image | None = None
        self._scaled_result: Image.Image | None = None
        self._scaled_cache_key: tuple | None = None
        self._tk_original: ImageTk.PhotoImage | None = None
        self._tk_result: ImageTk.PhotoImage | None = None

        self.scale = 1.0
        self.fit_active = True
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.last_root_x = 0
        self.last_root_y = 0
        self.wipe_percent = 50.0
        self.mode_key = "compare"
        self._configure_after_id: str | None = None

        self._build_toolbar()
        self._build_viewport()
        self._build_wipe_controls()
        self._bind_viewport_events()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_toolbar(self) -> None:
        toolbar = ctk.CTkFrame(self, fg_color="transparent")
        toolbar.pack(fill="x", pady=(0, 8))

        self.preview_label = ctk.CTkLabel(
            toolbar,
            text=self._t("preview"),
            font=("Arial", 16, "bold"),
        )
        self.preview_label.pack(side="left", padx=(4, 12))

        self.mode_var = ctk.StringVar(value=self._t("compare"))
        self.mode_button = ctk.CTkSegmentedButton(
            toolbar,
            values=[self._t("compare"), self._t("result")],
            variable=self.mode_var,
            command=self._on_mode_change,
            width=180,
        )
        self.mode_button.pack(side="left")

        self.fit_button = ctk.CTkButton(
            toolbar,
            text=self._t("fit"),
            width=82,
            command=self.fit,
        )
        self.fit_button.pack(side="right", padx=(5, 0))

        self.zoom_200_button = ctk.CTkButton(
            toolbar,
            text="200%",
            width=58,
            command=lambda: self.set_scale(2.0),
        )
        self.zoom_200_button.pack(side="right", padx=(5, 0))

        self.zoom_100_button = ctk.CTkButton(
            toolbar,
            text="100%",
            width=58,
            command=lambda: self.set_scale(1.0),
        )
        self.zoom_100_button.pack(side="right", padx=(5, 0))

    def _build_viewport(self) -> None:
        self.viewport = tk.Frame(self, bg=CANVAS_BG, bd=0, highlightthickness=0)
        self.viewport.pack(expand=True, fill="both")

        self.base_canvas = tk.Canvas(
            self.viewport,
            bg=CANVAS_BG,
            bd=0,
            highlightthickness=0,
            cursor="fleur",
        )
        self.base_canvas.place(x=0, y=0, relwidth=1, relheight=1)

        self.enhanced_canvas = tk.Canvas(
            self.viewport,
            bg=CANVAS_BG,
            bd=0,
            highlightthickness=0,
            cursor="fleur",
        )
        self.enhanced_canvas.place_forget()

        # Compatibility for any outside code that previously referenced
        # viewer.canvas directly.
        self.canvas = self.base_canvas

        self._base_image_item = self.base_canvas.create_image(
            0, 0, anchor="nw", state="hidden"
        )
        self._base_original_text_item = self.base_canvas.create_text(
            0,
            0,
            text="",
            fill=TEXT_COLOR,
            anchor="nw",
            font=("Arial", 11, "bold"),
            state="hidden",
        )
        self._base_zoom_text_item = self.base_canvas.create_text(
            0,
            0,
            text="",
            fill=MUTED_TEXT_COLOR,
            anchor="se",
            font=("Arial", 10),
            state="hidden",
        )
        self._drop_text_item = self.base_canvas.create_text(
            0,
            0,
            text=self._t("drop"),
            fill="#858B93",
            font=("Arial", 16),
            state="hidden",
        )

        self._enhanced_image_item = self.enhanced_canvas.create_image(
            0, 0, anchor="nw", state="hidden"
        )
        self._enhanced_text_item = self.enhanced_canvas.create_text(
            0,
            0,
            text="",
            fill=TEXT_COLOR,
            anchor="ne",
            font=("Arial", 11, "bold"),
            state="hidden",
        )
        self._enhanced_zoom_text_item = self.enhanced_canvas.create_text(
            0,
            0,
            text="",
            fill=MUTED_TEXT_COLOR,
            anchor="se",
            font=("Arial", 10),
            state="hidden",
        )

        # A separate widget is used for the divider. It moves independently of
        # both image layers and never requires either layer to be regenerated.
        self.divider = tk.Frame(
            self.viewport,
            bg=DIVIDER_COLOR,
            bd=0,
            highlightthickness=0,
            width=2,
        )
        self.divider.place_forget()

    def _build_wipe_controls(self) -> None:
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", pady=(8, 0))

        label_row = ctk.CTkFrame(bottom, fg_color="transparent")
        label_row.pack(fill="x")

        self.original_label = ctk.CTkLabel(label_row, text=self._t("original"))
        self.original_label.pack(side="left")

        self.enhanced_label = ctk.CTkLabel(label_row, text=self._t("enhanced"))
        self.enhanced_label.pack(side="right")

        # The slider gets the full viewport width. In the old layout the labels
        # occupied horizontal space in the same row, so the slider's visual
        # position did not correspond to the viewer width.
        self.wipe_slider = ctk.CTkSlider(
            bottom,
            from_=0,
            to=100,
            command=self._on_wipe,
        )
        self.wipe_slider.set(self.wipe_percent)
        self.wipe_slider.pack(fill="x", padx=0, pady=(2, 0))

    def _bind_viewport_events(self) -> None:
        for widget in (self.viewport, self.base_canvas, self.enhanced_canvas):
            widget.bind("<ButtonPress-1>", self._on_mouse_down)
            widget.bind("<B1-Motion>", self._on_mouse_drag)
            widget.bind("<MouseWheel>", self._on_wheel)
            widget.bind("<Button-4>", self._on_wheel)
            widget.bind("<Button-5>", self._on_wheel)

        self.viewport.bind("<Configure>", self._on_configure)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def _t(self, key: str) -> str:
        return _VIEWER_TEXT[self.language][key]

    def set_language(self, language: str) -> None:
        if language not in _VIEWER_TEXT or language == self.language:
            return

        self.language = language
        self.preview_label.configure(text=self._t("preview"))
        self.fit_button.configure(text=self._t("fit"))
        self.original_label.configure(text=self._t("original"))
        self.enhanced_label.configure(text=self._t("enhanced"))

        mode_values = [self._t("compare"), self._t("result")]
        self.mode_button.configure(values=mode_values)
        self.mode_var.set(self._t(self.mode_key))
        self.mode_button.set(self._t(self.mode_key))
        self.base_canvas.itemconfigure(self._drop_text_item, text=self._t("drop"))
        self.render()

    def set_images(
        self,
        original: Image.Image | None,
        result: Image.Image | None = None,
    ) -> None:
        self.original = original.copy() if original is not None else None
        self.result = result.copy() if result is not None else None
        self._rebuild_display_original()
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.fit_active = True
        self._invalidate_image_cache()
        self.render()

    def set_result(self, result: Image.Image | None) -> None:
        self.result = result.copy() if result is not None else None
        self._rebuild_display_original()
        self._invalidate_image_cache()
        self.render()

    def fit(self) -> None:
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.fit_active = True
        self._set_fit_scale()
        self._invalidate_image_cache()
        self.render()

    def set_scale(self, scale: float) -> None:
        self.scale = max(0.02, min(16.0, float(scale)))
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.fit_active = False
        self._invalidate_image_cache()
        self.render()

    # ------------------------------------------------------------------
    # Image/cache handling
    # ------------------------------------------------------------------
    def _rebuild_display_original(self) -> None:
        if self.original is None:
            self._display_original = None
            return
        if self.result is None or self.original.size == self.result.size:
            self._display_original = self.original
            return

        # Comparison requires both layers to use identical image coordinates.
        self._display_original = self.original.resize(self.result.size, _LANCZOS)

    def _reference_image(self) -> Image.Image | None:
        return self.result or self._display_original or self.original

    def _invalidate_image_cache(self) -> None:
        self._scaled_cache_key = None
        self._scaled_original = None
        self._scaled_result = None
        # Keep current PhotoImage references alive until replacements have been
        # fully created and attached. This avoids a blank transitional frame.

    def _ensure_image_cache(self, disp_w: int, disp_h: int) -> None:
        result_source = self.result
        original_source = self._display_original or self.original
        key = (id(original_source), id(result_source), disp_w, disp_h)
        if key == self._scaled_cache_key:
            return

        new_scaled_original = (
            original_source.resize((disp_w, disp_h), _LANCZOS)
            if original_source is not None
            else None
        )
        new_scaled_result = (
            result_source.resize((disp_w, disp_h), _LANCZOS)
            if result_source is not None
            else None
        )

        new_tk_original = (
            ImageTk.PhotoImage(new_scaled_original, master=self.base_canvas)
            if new_scaled_original is not None
            else None
        )
        new_tk_result = (
            ImageTk.PhotoImage(new_scaled_result, master=self.base_canvas)
            if new_scaled_result is not None
            else None
        )

        self._scaled_original = new_scaled_original
        self._scaled_result = new_scaled_result
        self._tk_original = new_tk_original
        self._tk_result = new_tk_result
        self._scaled_cache_key = key

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _viewport_size(self) -> tuple[int, int]:
        return max(1, self.viewport.winfo_width()), max(1, self.viewport.winfo_height())

    def _set_fit_scale(self) -> None:
        image = self._reference_image()
        if image is None:
            return
        width, height = self._viewport_size()
        new_scale = min(width / image.width, height / image.height)
        if abs(new_scale - self.scale) > 1e-9:
            self.scale = new_scale
            self._invalidate_image_cache()

    def _image_geometry(self) -> tuple[int, int, int, int, int, int] | None:
        image = self._reference_image()
        if image is None:
            return None

        cw, ch = self._viewport_size()
        if self.fit_active:
            self._set_fit_scale()

        disp_w = max(1, int(round(image.width * self.scale)))
        disp_h = max(1, int(round(image.height * self.scale)))
        x0 = int(round((cw - disp_w) / 2 + self.pan_x))
        y0 = int(round((ch - disp_h) / 2 + self.pan_y))
        return cw, ch, disp_w, disp_h, x0, y0

    @staticmethod
    def _split_x(cw: int, wipe_percent: float) -> int:
        percent = max(0.0, min(100.0, float(wipe_percent)))
        return max(0, min(cw, int(round(cw * percent / 100.0))))

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _hide_compare_layer(self) -> None:
        self.enhanced_canvas.place_forget()
        self.divider.place_forget()

    def _show_empty_state(self, cw: int, ch: int) -> None:
        self._hide_compare_layer()
        self.base_canvas.itemconfigure(self._base_image_item, state="hidden")
        self.base_canvas.itemconfigure(self._base_original_text_item, state="hidden")
        self.base_canvas.itemconfigure(self._base_zoom_text_item, state="hidden")
        self.base_canvas.coords(self._drop_text_item, cw / 2, ch / 2)
        self.base_canvas.itemconfigure(
            self._drop_text_item,
            text=self._t("drop"),
            state="normal",
        )

    def _render_result_mode(
        self,
        cw: int,
        ch: int,
        x0: int,
        y0: int,
    ) -> None:
        self._hide_compare_layer()
        photo = self._tk_result or self._tk_original
        if photo is None:
            self.base_canvas.itemconfigure(self._base_image_item, state="hidden")
            return

        self.base_canvas.itemconfigure(
            self._base_image_item,
            image=photo,
            state="normal",
        )
        self.base_canvas.coords(self._base_image_item, x0, y0)
        self.base_canvas.itemconfigure(self._base_original_text_item, state="hidden")
        self.base_canvas.coords(self._base_zoom_text_item, cw - 12, ch - 12)
        self.base_canvas.itemconfigure(
            self._base_zoom_text_item,
            text=f"{self.scale * 100:.0f}%",
            state="normal",
        )

    def _render_compare_mode(
        self,
        cw: int,
        ch: int,
        disp_w: int,
        disp_h: int,
        x0: int,
        y0: int,
    ) -> None:
        if self._tk_original is None or self._tk_result is None:
            self._render_result_mode(cw, ch, x0, y0)
            return

        self.base_canvas.itemconfigure(
            self._base_image_item,
            image=self._tk_original,
            state="normal",
        )
        self.base_canvas.coords(self._base_image_item, x0, y0)
        self.base_canvas.coords(self._base_original_text_item, x0 + 12, y0 + 12)
        self.base_canvas.itemconfigure(
            self._base_original_text_item,
            text=self._t("original"),
            state="normal",
        )
        self.base_canvas.coords(self._base_zoom_text_item, cw - 12, ch - 12)
        self.base_canvas.itemconfigure(
            self._base_zoom_text_item,
            text=f"{self.scale * 100:.0f}%",
            state="normal",
        )

        self._update_wipe_geometry(
            cw=cw,
            ch=ch,
            disp_w=disp_w,
            disp_h=disp_h,
            x0=x0,
            y0=y0,
        )

    def _update_wipe_geometry(
        self,
        *,
        cw: int | None = None,
        ch: int | None = None,
        disp_w: int | None = None,
        disp_h: int | None = None,
        x0: int | None = None,
        y0: int | None = None,
    ) -> None:
        """Move the wipe boundary without rebuilding image pixels."""
        if self.mode_key != "compare" or self._tk_original is None or self._tk_result is None:
            self._hide_compare_layer()
            return

        if None in (cw, ch, disp_w, disp_h, x0, y0):
            geometry = self._image_geometry()
            if geometry is None:
                return
            cw, ch, disp_w, disp_h, x0, y0 = geometry

        assert cw is not None
        assert ch is not None
        assert disp_w is not None
        assert disp_h is not None
        assert x0 is not None
        assert y0 is not None

        split_x = self._split_x(cw, self.wipe_percent)

        if split_x >= cw:
            self.enhanced_canvas.place_forget()
        else:
            overlay_width = max(1, cw - split_x)
            self.enhanced_canvas.place(
                x=split_x,
                y=0,
                width=overlay_width,
                height=ch,
            )
            self.enhanced_canvas.itemconfigure(
                self._enhanced_image_item,
                image=self._tk_result,
                state="normal",
            )
            # The overlay canvas starts at split_x in screen coordinates. Shift
            # the image left by exactly the same amount so both layers retain
            # the same global x/y coordinates.
            self.enhanced_canvas.coords(
                self._enhanced_image_item,
                x0 - split_x,
                y0,
            )

            enhanced_label_global_x = x0 + disp_w - 12
            self.enhanced_canvas.coords(
                self._enhanced_text_item,
                enhanced_label_global_x - split_x,
                y0 + 12,
            )
            self.enhanced_canvas.itemconfigure(
                self._enhanced_text_item,
                text=self._t("enhanced"),
                state="normal",
            )
            self.enhanced_canvas.coords(
                self._enhanced_zoom_text_item,
                cw - 12 - split_x,
                ch - 12,
            )
            self.enhanced_canvas.itemconfigure(
                self._enhanced_zoom_text_item,
                text=f"{self.scale * 100:.0f}%",
                state="normal",
            )

        # Screen-space divider: zooming/panning no longer changes the mapping
        # between slider value and divider position.
        divider_x = min(max(0, split_x - 1), max(0, cw - 2))
        self.divider.place(x=divider_x, y=0, width=2, height=ch)
        self.divider.lift()

    def render(self) -> None:
        geometry = self._image_geometry()
        if geometry is None:
            cw, ch = self._viewport_size()
            self._show_empty_state(cw, ch)
            return

        cw, ch, disp_w, disp_h, x0, y0 = geometry
        self.base_canvas.itemconfigure(self._drop_text_item, state="hidden")
        self._ensure_image_cache(disp_w, disp_h)

        if self.mode_key == "compare" and self.result is not None and self._display_original is not None:
            self._render_compare_mode(cw, ch, disp_w, disp_h, x0, y0)
        else:
            self._render_result_mode(cw, ch, x0, y0)

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def _on_configure(self, _event=None) -> None:
        # Resize events can arrive in bursts while Windows is laying out the
        # application. Coalesce only those expensive image-resize operations.
        if self._configure_after_id is not None:
            try:
                self.after_cancel(self._configure_after_id)
            except Exception:
                pass
        self._configure_after_id = self.after(40, self._flush_configure)

    def _flush_configure(self) -> None:
        self._configure_after_id = None
        if self.fit_active:
            self._set_fit_scale()
            self._invalidate_image_cache()
        self.render()

    def _on_wipe(self, value: float) -> None:
        self.wipe_percent = max(0.0, min(100.0, float(value)))
        # Important: do not call render() here. Slider movement changes only
        # widget clipping geometry; the existing PhotoImages stay untouched.
        self._update_wipe_geometry()

    def _on_mode_change(self, value: str) -> None:
        self.mode_key = "result" if value == self._t("result") else "compare"
        self.render()

    def _on_mouse_down(self, event) -> None:
        self.last_root_x = event.x_root
        self.last_root_y = event.y_root

    def _on_mouse_drag(self, event) -> None:
        self.pan_x += event.x_root - self.last_root_x
        self.pan_y += event.y_root - self.last_root_y
        self.last_root_x = event.x_root
        self.last_root_y = event.y_root
        self.fit_active = False
        # Panning changes only Canvas item coordinates. No image rebuild.
        geometry = self._image_geometry()
        if geometry is None:
            return
        cw, ch, disp_w, disp_h, x0, y0 = geometry
        if self.mode_key == "compare" and self._tk_original is not None and self._tk_result is not None:
            self.base_canvas.coords(self._base_image_item, x0, y0)
            self.base_canvas.coords(self._base_original_text_item, x0 + 12, y0 + 12)
            self._update_wipe_geometry(
                cw=cw,
                ch=ch,
                disp_w=disp_w,
                disp_h=disp_h,
                x0=x0,
                y0=y0,
            )
        else:
            self.base_canvas.coords(self._base_image_item, x0, y0)

    def _on_wheel(self, event) -> None:
        if self._reference_image() is None:
            return

        zoom_in = event.num == 4 or getattr(event, "delta", 0) > 0
        self.scale *= 1.12 if zoom_in else 1.0 / 1.12
        self.scale = max(0.02, min(16.0, self.scale))
        self.fit_active = False
        self._invalidate_image_cache()
        self.render()
