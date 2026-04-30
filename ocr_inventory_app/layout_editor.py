#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from tkinter import scrolledtext
from typing import Optional
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


try:
    from PIL import Image, ImageTk
except ImportError:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Не хватает зависимости",
    )
    sys.exit(1)

try:
    import fitz as _fitz
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

try:
    import cv2
    import numpy as np
    HAS_AUTODETECT = True
except ImportError:
    cv2 = None
    np = None
    HAS_AUTODETECT = False

LAYOUT_FILENAME   = "_column_layouts.json"
def _find_extractor_script() -> Path:
    candidates = [
        Path(__file__).resolve().parent / "inventory_extractor.py",
        Path.cwd() / "inventory_extractor.py",
    ]
    if getattr(sys, "frozen", False):
        candidates.insert(0, Path(sys.executable).resolve().parent / "inventory_extractor.py")
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

EXTRACTOR_SCRIPT  = _find_extractor_script()
SUPPORTED_EXTS    = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}

DEFAULT_BOUNDS: dict[int, list[float]] = {
    5: [0.13, 0.68, 0.84, 0.92],
    6: [0.09, 0.20, 0.68, 0.84, 0.92],
}
COL_NAMES: dict[int, list[str]] = {
    5: ["№", "Заголовок", "Даты", "Листы", "Прим."],
    6: ["№", "Индекс", "Заголовок", "Даты", "Листы", "Прим."],
}

MIN_GAP     = 0.020
MARGIN      = 0.015
HIT_R       = 11

C_LINE      = "#1565C0"
C_HOVER     = "#E65100"
C_DRAG      = "#B71C1C"
C_SAVED     = "#1B5E20"
C_HANDLE    = "#FFFFFF"
C_ZONE      = ["#E3F2FD", "#FFFFFF", "#FFF8E1", "#F3E5F5", "#E8F5E9", "#FBE9E7"]
LINE_W      = 2
HANDLE_R    = 7


@dataclass
class PageEntry:
    path:      Path
    page_num:  int = 1
    _count:    int = 0

    @property
    def page_count(self) -> int:
        if self._count == 0:
            self._count = _page_count(self.path)
        return self._count

    @property
    def label(self) -> str:
        if self.page_count > 1:
            return f"{self.path.name}  [p.{self.page_num}]"
        return self.path.name

    @property
    def file_key(self) -> str:
        return self.path.name

    @property
    def page_key(self) -> str:
        return str(self.page_num)


_count_cache: dict[Path, int] = {}


def _page_count(path: Path) -> int:
    if path in _count_cache:
        return _count_cache[path]
    ext = path.suffix.lower()
    n   = 1
    try:
        if ext == ".pdf" and HAS_PDF:
            with _fitz.open(str(path)) as doc:
                n = doc.page_count
        elif ext in {".tif", ".tiff"}:
            from PIL import ImageSequence
            with Image.open(str(path)) as im:
                n = sum(1 for _ in ImageSequence.Iterator(im))
    except Exception:
        n = 1
    _count_cache[path] = n
    return n


def _load_image(path: Path, page_num: int) -> Image.Image:
    ext = path.suffix.lower()
    if ext == ".pdf":
        if not HAS_PDF:
            raise RuntimeError(
                "PDF support requires PyMuPDF.\n"
                "Install it with:  pip install pymupdf"
            )
        import numpy as np
        with _fitz.open(str(path)) as doc:
            page = doc.load_page(page_num - 1)
            pix  = page.get_pixmap(matrix=_fitz.Matrix(2.0, 2.0), alpha=False)
            arr  = np.frombuffer(pix.samples, dtype="uint8").reshape(pix.height, pix.width, pix.n)
            mode = "RGBA" if pix.n == 4 else "RGB"
            return Image.fromarray(arr, mode).convert("RGB")
    if ext in {".tif", ".tiff"}:
        from PIL import ImageSequence
        with Image.open(str(path)) as im:
            for i, frame in enumerate(ImageSequence.Iterator(im), start=1):
                if i == page_num:
                    return frame.copy().convert("RGB")
        raise IndexError(f"Страница {page_num} не найдена в файле {path.name}")
    return Image.open(str(path)).convert("RGB")


class LayoutEditor(tk.Tk):

    def __init__(self) -> None:
        super().__init__()
        self.title("Редактор разметки колонок - OCR архивной описи")
        self.geometry("1400x860")
        self.minsize(960, 620)

        self._folder:   Optional[Path]             = None
        self._pages:    list[PageEntry]             = []
        self._cur_idx:  int                         = -1
        self._image:    Optional[Image.Image]       = None
        self._photo:    Optional[ImageTk.PhotoImage] = None
        self._layouts:  dict[str, dict[str, object]] = {}
        self._bounds:   list[float]                 = list(DEFAULT_BOUNDS[5])
        self._dirty:    bool                        = False

        self._img_x = self._img_y = self._img_w = self._img_h = 0
        self._drag_idx  = -1
        self._hover_idx = -1
        self._undo_stack: list[list[float]] = []

        self._zoom: float = 1.0
        self._angle: float = 0.0

        self._pan_x = 0
        self._pan_y = 0
        self._pan_start_x = 0
        self._pan_start_y = 0
        self._panning = False

        self._build_ui()
        self._bind_keys()

    def _build_ui(self) -> None:
        self._build_toolbar()
        pane = tk.PanedWindow(self, orient=tk.HORIZONTAL,
                              sashwidth=5, sashrelief=tk.RIDGE,
                              sashcursor="sb_h_double_arrow")
        pane.pack(fill=tk.BOTH, expand=True, padx=2, pady=(0, 2))
        self._build_left(pane)
        self._build_right(pane)
        pane.paneconfig(pane.panes()[0], minsize=230)
        pane.paneconfig(pane.panes()[1], minsize=500)
        self._build_statusbar()

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self, relief=tk.RIDGE, padding=3)
        bar.pack(fill=tk.X, side=tk.TOP)

        def btn(text: str, cmd, **kw) -> ttk.Button:
            b = ttk.Button(bar, text=text, command=cmd, **kw)
            b.pack(side=tk.LEFT, padx=2)
            return b

        def sep() -> None:
            ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=2)

        btn("📂  Открыть папку", self._open_folder)
        sep()
        btn("💾  Сохранить разметку", self._save_layout)
        btn("⏭ Пропустить OCR", self._toggle_skip_current, width=16)
        btn("📋  На все", self._copy_to_all, width=13)
        sep()
        btn("▶  OCR страницы",    self._ocr_current)
        btn("⚡  OCR папки", self._ocr_batch)
        sep()
        ttk.Label(bar, text="Выходной файл:").pack(side=tk.LEFT)
        self._out_var = tk.StringVar(value="inventory_output.xlsx")
        ttk.Entry(bar, textvariable=self._out_var, width=30).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="…", width=3, command=self._pick_output).pack(side=tk.LEFT)
        ttk.Label(bar, text="Вид:").pack(side=tk.LEFT)

        ttk.Button(bar, text="−", width=3, command=self._zoom_out).pack(side=tk.LEFT, padx=1)
        ttk.Button(bar, text="+", width=3, command=self._zoom_in).pack(side=tk.LEFT, padx=1)

        ttk.Button(bar, text="⟲ -0.5°", command=lambda: self._rotate(-0.5)).pack(side=tk.LEFT, padx=1)
        ttk.Button(bar, text="⟳ +0.5°", command=lambda: self._rotate(0.5)).pack(side=tk.LEFT, padx=1)
        ttk.Button(bar, text="⟲ -90°", command=lambda: self._rotate_90(-90)).pack(side=tk.LEFT, padx=1)
        ttk.Button(bar, text="⟳ +90°", command=lambda: self._rotate_90(90)).pack(side=tk.LEFT, padx=1)

        ttk.Button(bar, text="Сброс вида", command=self._reset_view).pack(side=tk.LEFT, padx=2)

        sep()


    def _build_left(self, pane: tk.PanedWindow) -> None:
        frame = ttk.Frame(pane, padding=(4, 4, 0, 4))
        pane.add(frame, width=270)

        ttk.Label(frame, text="Файлы / страницы", font=("", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))

        lf = ttk.Frame(frame)
        lf.pack(fill=tk.BOTH, expand=True)
        self._listbox = tk.Listbox(
            lf, selectmode=tk.SINGLE, activestyle="dotbox",
            font=("Consolas", 9), exportselection=False,
        )
        sb = ttk.Scrollbar(lf, command=self._listbox.yview)
        self._listbox.config(yscrollcommand=sb.set)
        self._listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._listbox.bind("<<ListboxSelect>>", self._on_list_select)

        info = ttk.LabelFrame(frame, text="Информация о странице", padding=4)
        info.pack(fill=tk.X, pady=(6, 0))
        self._info_var = tk.StringVar(value="—")
        ttk.Label(info, textvariable=self._info_var, wraplength=250, font=("", 8),
                  justify=tk.LEFT).pack(anchor=tk.W)

        saved_f = ttk.LabelFrame(frame, text="Файл разметки", padding=4)
        saved_f.pack(fill=tk.X, pady=(4, 0))
        self._saved_var = tk.StringVar(value="Файл разметки не найден")
        ttk.Label(saved_f, textvariable=self._saved_var, wraplength=250, font=("", 8),
                  justify=tk.LEFT).pack(anchor=tk.W)

    def _build_right(self, pane: tk.PanedWindow) -> None:
        frame = ttk.Frame(pane, padding=(0, 4, 4, 4))
        pane.add(frame)

        ctrl = ttk.Frame(frame)
        ctrl.pack(fill=tk.X, pady=(0, 3))

        def btn(text: str, cmd, **kw) -> ttk.Button:
            b = ttk.Button(ctrl, text=text, command=cmd, **kw)
            b.pack(side=tk.LEFT, padx=2)
            return b

        def sep() -> None:
            ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4, pady=1)

        ttk.Label(ctrl, text="Линии:").pack(side=tk.LEFT, padx=(0, 2))
        btn("+ Добавить",        self._add_line,   width=10)
        btn("− Удалить",     self._del_line,   width=10)
        btn("↺ Сброс",      self._reset,      width=9)
        btn("🔎 Авто-линии", self._auto_detect_lines, width=13)
        sep()
        ttk.Label(ctrl, text="Колонки:").pack(side=tk.LEFT)
        self._ncols_var = tk.IntVar(value=5)
        for n in (5, 6):
            ttk.Radiobutton(ctrl, text=str(n), variable=self._ncols_var, value=n,
                            command=self._on_ncols).pack(side=tk.LEFT)
        sep()

        canvas_wrap = ttk.Frame(frame, relief=tk.SUNKEN, borderwidth=1)
        canvas_wrap.pack(fill=tk.BOTH, expand=True)
        self._cv = tk.Canvas(canvas_wrap, bg="#222", cursor="crosshair", highlightthickness=0)
        self._cv.pack(fill=tk.BOTH, expand=True)
        self._cv.bind("<Configure>",       lambda _: self.after(40, self._redraw))
        self._cv.bind("<ButtonPress-1>",   self._on_press)
        self._cv.bind("<B1-Motion>",       self._on_drag)
        self._cv.bind("<ButtonRelease-1>", self._on_release)
        self._cv.bind("<Double-Button-1>", self._on_dbl)
        self._cv.bind("<ButtonPress-3>",   self._on_right)
        self._cv.bind("<Motion>",          self._on_hover)
        self._cv.bind("<MouseWheel>", self._on_mousewheel)
        self._cv.bind("<ButtonPress-2>", self._start_pan)
        self._cv.bind("<B2-Motion>", self._do_pan)
        self._cv.bind("<ButtonRelease-2>", self._end_pan)

        bnd = ttk.LabelFrame(frame, text="Координаты границ", padding=4)
        bnd.pack(fill=tk.X, pady=(4, 0))
        self._bnd_var = tk.StringVar()
        e = ttk.Entry(bnd, textvariable=self._bnd_var, font=("Consolas", 9))
        e.pack(fill=tk.X)
        e.bind("<Return>", self._on_bnd_enter)

    def _start_pan(self, event: tk.Event) -> None:
        self._panning = True
        self._pan_start_x = event.x
        self._pan_start_y = event.y

    def _do_pan(self, event: tk.Event) -> None:
        if not self._panning:
            return
        self._pan_x += event.x - self._pan_start_x
        self._pan_y += event.y - self._pan_start_y
        self._pan_start_x = event.x
        self._pan_start_y = event.y
        self._dirty = True
        self._redraw()

    def _end_pan(self, event: tk.Event) -> None:
        self._panning = False

    def _build_statusbar(self) -> None:
        bar = ttk.Frame(self, relief=tk.SUNKEN, padding=2)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        self._status_var = tk.StringVar(value="Готово - откройте папку для начала работы")
        ttk.Label(bar, textvariable=self._status_var, anchor=tk.W, font=("", 8)).pack(fill=tk.X)

    def _bind_keys(self) -> None:
        self.bind("<Control-s>", lambda _: self._save_layout())
        self.bind("<Control-z>", lambda _: self._undo())
        self.bind("<Left>",      lambda _: self._prev_page())
        self.bind("<Right>",     lambda _: self._next_page())

    # folder/page management

    def _open_folder(self) -> None:
        folder = filedialog.askdirectory(title="Выберите папку с документами")
        if not folder:
            return
        self._folder = Path(folder)
        self._load_layouts_from_disk()
        self._populate_list()
        self._status(f"Открыта папка: {self._folder}")

    def _populate_list(self) -> None:
        self._listbox.delete(0, tk.END)
        self._pages.clear()
        if self._folder is None:
            return

        files = sorted(
            f for f in self._folder.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
        )
        if not files:
            self._status("Поддерживаемые файлы не найдены")
            return

        for fpath in files:
            count = _page_count(fpath)
            for pg in range(1, count + 1):
                e = PageEntry(path=fpath, page_num=pg)
                self._pages.append(e)
                self._listbox.insert(tk.END, self._entry_label(e))

        self._update_saved_info()
        if self._pages:
            self._listbox.selection_set(0)
            self._load_page(0)

    def _entry_label(self, e: PageEntry) -> str:
        if self._is_skipped(e):
            mark = "⏭ "
        elif self._has_saved(e):
            mark = "✔ "
        else:
            mark = "  "
        return mark + e.label

    def _on_list_select(self, _=None) -> None:
        sel = self._listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if idx != self._cur_idx:
            self._load_page(idx)

    def _prev_page(self) -> None:
        if self._cur_idx > 0:
            self._listbox.selection_clear(0, tk.END)
            self._listbox.selection_set(self._cur_idx - 1)
            self._load_page(self._cur_idx - 1)

    def _next_page(self) -> None:
        if self._cur_idx < len(self._pages) - 1:
            self._listbox.selection_clear(0, tk.END)
            self._listbox.selection_set(self._cur_idx + 1)
            self._load_page(self._cur_idx + 1)

    def _load_page(self, idx: int) -> None:
        if not (0 <= idx < len(self._pages)):
            return
        e = self._pages[idx]
        self._cur_idx = idx
        self._status(f"Загрузка {e.label} …")
        self.update_idletasks()
        try:
            self._image = _load_image(e.path, e.page_num)
        except Exception as exc:
            messagebox.showerror("Ошибка загрузки", str(exc))
            return

        saved = self._get_saved(e)
        view = self._get_saved_view(e)
        self._bounds = saved if saved else list(DEFAULT_BOUNDS[self._ncols_var.get()])
        self._zoom = float(view.get("zoom", 1.0))
        self._angle = float(view.get("angle", 0.0))
        self._pan_x = int(view.get("pan_x", 0))
        self._pan_y = int(view.get("pan_y", 0))
        self._dirty  = False
        self._undo_stack.clear()
        self._push_undo()
        self._update_ncols_radio()

        if self._image is None:
            return

        self._info_var.set(
            f"{e.path.name}\n"
            f"Страница {e.page_num} / {e.page_count}\n"
            f"Изображение: {self._image.width} × {self._image.height} px\n"
            f"Разметка: {'пропуск OCR ⏭' if self._is_skipped(e) else ('сохранена ✔' if saved else 'по умолчанию')}"
        )
        
        self._redraw()
        self._sync_bnd_entry()
        self._status(f"Загружено: {e.label}  (← → для перехода, Ctrl+S - сохранить)")

    def _update_ncols_radio(self) -> None:
        n = len(self._bounds) + 1
        self._ncols_var.set(n if n in (5, 6) else 5)


    def _zoom_in(self) -> None:
        self._zoom = min(4.0, self._zoom * 1.2)
        self._dirty = True
        self._redraw()

    def _zoom_out(self) -> None:
        self._zoom = max(0.4, self._zoom / 1.2)
        self._dirty = True
        self._redraw()

    def _rotate(self, deg: float) -> None:
        self._angle = self._angle + deg
        self._dirty = True
        self._redraw()

    def _rotate_90(self, deg: int) -> None:
        self._angle = (self._angle + deg) % 360
        self._pan_x = 0
        self._pan_y = 0
        self._dirty = True
        self._redraw()

    def _reset_view(self) -> None:
        self._zoom = 1.0
        self._angle = 0.0
        self._pan_x = 0
        self._pan_y = 0
        self._dirty = True
        self._redraw()
    
    
    # canvas

    def _redraw(self) -> None:
        if self._image is None:
            return
        cv = self._cv
        cw = cv.winfo_width()
        ch = cv.winfo_height()
        if cw < 4 or ch < 4:
            return

        img = self._image

        if self._angle:
            img = img.rotate(self._angle, expand=True, fillcolor=(34, 34, 34))

        scale = min(cw / img.width, ch / img.height) * self._zoom
        disp_w = int(img.width  * scale)
        disp_h = int(img.height * scale)
        ox = (cw - disp_w) // 2 + self._pan_x
        oy = (ch - disp_h) // 2 + self._pan_y

        self._img_x, self._img_y = ox, oy
        self._img_w, self._img_h = disp_w, disp_h

        if hasattr(Image, "Resampling"):
            resized = img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        else:
            resized = img.resize((disp_w, disp_h), 1)
        self._photo = ImageTk.PhotoImage(resized)
        cv.delete("all")

        all_x = [ox] + [ox + int(b * disp_w) for b in self._bounds] + [ox + disp_w]
        for i in range(len(all_x) - 1):
            cv.create_rectangle(all_x[i], oy, all_x[i + 1], oy + disp_h,
                                 fill=C_ZONE[i % len(C_ZONE)], outline="", stipple="gray25")

        cv.create_image(ox, oy, anchor=tk.NW, image=self._photo)

        names = COL_NAMES.get(len(self._bounds) + 1, COL_NAMES[5])
        for i in range(len(all_x) - 1):
            cx = (all_x[i] + all_x[i + 1]) // 2
            label = names[i] if i < len(names) else f"col{i+1}"
            cv.create_text(cx, max(10, oy - 10), text=label,
                           fill="#888", font=("", 8, "bold"))

        for i, b in enumerate(self._bounds):
            x = ox + int(b * disp_w)
            if i == self._drag_idx:
                color = C_DRAG
            elif i == self._hover_idx:
                color = C_HOVER
            else:
                color = C_LINE
            tag = f"b{i}"
            cv.create_line(x, 0, x, ch, fill=color, width=LINE_W,
                           dash=(8, 4), tags=tag)
            cv.create_oval(x - HANDLE_R, oy + 2,
                            x + HANDLE_R, oy + HANDLE_R * 2 + 2,
                            fill=color, outline=C_HANDLE, width=2, tags=tag)
            cv.create_oval(x - HANDLE_R, oy + disp_h - HANDLE_R * 2 - 2,
                            x + HANDLE_R, oy + disp_h - 2,
                            fill=color, outline=C_HANDLE, width=2, tags=tag)
            cv.create_text(x + 4, oy + disp_h // 2,
                           text=f"{b:.3f}", anchor=tk.W,
                           fill=color, font=("Consolas", 8, "bold"), tags=tag)



    # coordinate helpers

    def _cx_to_ratio(self, cx: int) -> float:
        if self._img_w == 0:
            return 0.5
        return (cx - self._img_x) / self._img_w

    def _ratio_to_cx(self, r: float) -> int:
        return self._img_x + int(r * self._img_w)

    def _nearest(self, cx: int) -> int:
        if not self._bounds:
            return -1
        dists = [abs(cx - self._ratio_to_cx(b)) for b in self._bounds]
        idx   = int(min(range(len(dists)), key=lambda i: dists[i]))
        return idx if dists[idx] <= HIT_R else -1



    # mouse events

    def _on_hover(self, event: tk.Event) -> None:
        idx = self._nearest(event.x)
        if idx != self._hover_idx:
            self._hover_idx = idx
            self._cv.config(cursor="sb_h_double_arrow" if idx >= 0 else "crosshair")
            self._redraw()

    def _on_press(self, event: tk.Event) -> None:
        idx = self._nearest(event.x)
        if idx >= 0:
            self._push_undo()
            self._drag_idx = idx
            self._redraw()
            return

        self._panning = True
        self._pan_start_x = event.x
        self._pan_start_y = event.y

    def _on_drag(self, event: tk.Event) -> None:
        if self._drag_idx >= 0:
            r = max(MARGIN, min(1.0 - MARGIN, self._cx_to_ratio(event.x)))
            if self._drag_idx > 0:
                r = max(r, self._bounds[self._drag_idx - 1] + MIN_GAP)
            if self._drag_idx < len(self._bounds) - 1:
                r = min(r, self._bounds[self._drag_idx + 1] - MIN_GAP)

            self._bounds[self._drag_idx] = r
            self._dirty = True
            self._redraw()
            self._sync_bnd_entry()
            self._status(f"Граница {self._drag_idx + 1}: {r:.4f}  (отпустите мышь для подтверждения)")
            return

        if self._panning:
            self._pan_x += event.x - self._pan_start_x
            self._pan_y += event.y - self._pan_start_y
            self._pan_start_x = event.x
            self._pan_start_y = event.y
            self._dirty = True
            self._redraw()

    def _on_release(self, event: tk.Event) -> None:
        if self._drag_idx >= 0:
            self._drag_idx = -1
            self._redraw()
            self._status("Перетаскивание завершено - Ctrl+S для сохранения")

        if self._panning:
            self._panning = False

    def _on_dbl(self, event: tk.Event) -> None:
        if self._nearest(event.x) >= 0:
            return 
        r = max(MARGIN, min(1.0 - MARGIN, self._cx_to_ratio(event.x)))
        self._push_undo()
        self._bounds.append(r)
        self._bounds.sort()
        self._dirty = True
        self._redraw()
        self._sync_bnd_entry()

    def _on_right(self, event: tk.Event) -> None:
        idx = self._nearest(event.x)
        if idx < 0:
            return
        if messagebox.askyesno(
            "Удалить границу",
            f"Удалить границу {idx + 1}  ({self._bounds[idx]:.4f})?",
            parent=self,
        ):
            self._push_undo()
            self._bounds.pop(idx)
            self._dirty = True
            self._redraw()
            self._sync_bnd_entry()


    # line management buttons

    def _auto_detect_lines(self) -> None:
        if self._image is None:
            messagebox.showinfo("Нет изображения", "Сначала выберите страницу.", parent=self)
            return
        if not HAS_AUTODETECT:
            messagebox.showerror(
                "Автоопределение недоступно",
                "Для автоопределения линий установите зависимости:\n\n    pip install opencv-python numpy",
                parent=self,
            )
            return

        ncols = int(self._ncols_var.get())
        expected = max(1, ncols - 1)
        try:
            bounds = self._detect_vertical_boundaries(self._image, expected)
        except Exception as exc:
            messagebox.showerror("Ошибка автоопределения", str(exc), parent=self)
            return

        if not bounds:
            messagebox.showwarning(
                "Линии не найдены",
                "Не удалось надежно определить границы. Оставлена текущая разметка.",
                parent=self,
            )
            return

        self._push_undo()
        self._bounds = bounds
        self._dirty = True
        self._redraw()
        self._sync_bnd_entry()
        self._status("Автоопределение завершено - проверьте линии и сохраните разметку")
        messagebox.showinfo(
            "Автоопределение завершено",
            f"Найдено границ: {len(bounds)}. Проверьте положение линий и нажмите «Сохранить разметку».",
            parent=self,
        )

    def _detect_vertical_boundaries(self, image: Image.Image, expected: int) -> list[float]:
        if cv2 is None or np is None:
            return []

        arr = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        y1 = int(h * 0.03)
        y2 = int(h * 0.45)
        roi = gray[y1:y2, :]

        _, inv = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel_h = max(12, int(roi.shape[0] * 0.18))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_h))
        vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk, iterations=1)
        vert = cv2.dilate(vert, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)

        proj = vert.sum(axis=0).astype("float64")
        max_val = float(np.max(proj)) if proj.size else 0.0
        if max_val <= 0:
            return []

        threshold = max_val * 0.10
        peaks: list[int] = []
        x = 0
        while x < w:
            if proj[x] >= threshold:
                start = x
                while x < w and proj[x] >= threshold:
                    x += 1
                center = (start + x - 1) // 2
                ratio = center / max(w, 1)
                if MARGIN < ratio < 1.0 - MARGIN:
                    if not peaks or abs(center - peaks[-1]) > int(w * 0.018):
                        peaks.append(center)
            else:
                x += 1

        ratios = sorted(p / max(w, 1) for p in peaks)
        if len(ratios) < expected:
            return []

        defaults = DEFAULT_BOUNDS.get(expected + 1, DEFAULT_BOUNDS[5])
        selected: list[float] = []
        used: set[int] = set()
        for d in defaults[:expected]:
            candidates = [i for i in range(len(ratios)) if i not in used]
            if not candidates:
                break
            best_i = min(candidates, key=lambda i: abs(ratios[i] - d))
            if abs(ratios[best_i] - d) <= 0.12:
                used.add(best_i)
                selected.append(ratios[best_i])

        if len(selected) < expected:
            step = max(1, len(ratios) // expected)
            selected = ratios[::step][:expected]

        selected = sorted(max(MARGIN, min(1.0 - MARGIN, r)) for r in selected[:expected])
        fixed: list[float] = []
        for r in selected:
            if fixed and r - fixed[-1] < MIN_GAP:
                r = fixed[-1] + MIN_GAP
            if r < 1.0 - MARGIN:
                fixed.append(r)
        return fixed if len(fixed) == expected else []

    def _add_line(self) -> None:
        if not self._bounds:
            r = 0.5
        else:
            edges = [0.0] + sorted(self._bounds) + [1.0]
            gaps  = [(edges[i + 1] - edges[i], i) for i in range(len(edges) - 1)]
            _, bi = max(gaps)
            r = (edges[bi] + edges[bi + 1]) / 2.0
        self._push_undo()
        self._bounds.append(r)
        self._bounds.sort()
        self._dirty = True
        self._redraw()
        self._sync_bnd_entry()

    def _del_line(self) -> None:
        if not self._bounds:
            return
        self._push_undo()
        self._bounds.pop()
        self._dirty = True
        self._redraw()
        self._sync_bnd_entry()

    def _reset(self) -> None:
        self._push_undo()
        self._bounds = list(DEFAULT_BOUNDS[self._ncols_var.get()])
        self._dirty  = True
        self._redraw()
        self._sync_bnd_entry()

    def _on_ncols(self) -> None:
        self._push_undo()
        self._bounds = list(DEFAULT_BOUNDS[self._ncols_var.get()])
        self._dirty  = True
        self._redraw()
        self._sync_bnd_entry()

    def _sync_bnd_entry(self) -> None:
        self._bnd_var.set("  ".join(f"{b:.4f}" for b in self._bounds))

    def _on_bnd_enter(self, _=None) -> None:
        try:
            vals = [float(x) for x in self._bnd_var.get().replace(",", " ").split()]
            vals = sorted(max(MARGIN, min(1.0 - MARGIN, v)) for v in vals)
            self._push_undo()
            self._bounds = vals
            self._dirty  = True
            self._redraw()
        except ValueError:
            self._sync_bnd_entry()

    
    
    # undo

    def _push_undo(self) -> None:
        self._undo_stack.append(list(self._bounds))
        if len(self._undo_stack) > 60:
            self._undo_stack.pop(0)

    def _undo(self) -> None:
        if len(self._undo_stack) > 1:
            self._undo_stack.pop()
            self._bounds = list(self._undo_stack[-1])
            self._dirty  = True
            self._redraw()
            self._sync_bnd_entry()



    # layout persistence

    def _lf(self) -> Optional[Path]:
        return (self._folder / LAYOUT_FILENAME) if self._folder else None

    def _load_layouts_from_disk(self) -> None:
        self._layouts.clear()
        lf = self._lf()
        if lf and lf.exists():
            try:
                with open(lf, encoding="utf-8") as f:
                    self._layouts = json.load(f)
            except Exception as exc:
                self._status(f"Предупреждение: не удалось загрузить файл разметки: {exc}")

    def _write_layouts_to_disk(self) -> None:
        lf = self._lf()
        if lf is None:
            return
        try:
            with open(lf, "w", encoding="utf-8") as f:
                json.dump(self._layouts, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            messagebox.showerror("Ошибка записи", str(exc))

    def _has_saved(self, e: PageEntry) -> bool:
        return e.file_key in self._layouts and e.page_key in self._layouts[e.file_key]

    def _get_saved_payload(self, e: PageEntry) -> object:
        return self._layouts.get(e.file_key, {}).get(e.page_key, [])

    def _is_skipped(self, e: PageEntry) -> bool:
        saved = self._get_saved_payload(e)
        return isinstance(saved, dict) and bool(saved.get("skip_ocr", False))

    def _get_saved(self, e: PageEntry) -> Optional[list[float]]:
        saved = self._get_saved_payload(e)
        if isinstance(saved, list):
            return [float(x) for x in saved]
        if isinstance(saved, dict):
            bounds = saved.get("bounds")
            if isinstance(bounds, list):
                return [float(x) for x in bounds]
        return None

    def _get_saved_view(self, e: PageEntry) -> dict[str, float | int]:
        saved = self._get_saved_payload(e)
        if isinstance(saved, dict):
            return {
                "angle": float(saved.get("angle", 0.0)),
                "zoom": float(saved.get("zoom", 1.0)),
                "pan_x": int(saved.get("pan_x", 0)),
                "pan_y": int(saved.get("pan_y", 0)),
            }
        return {"angle": 0.0, "zoom": 1.0, "pan_x": 0, "pan_y": 0}

    def _set_saved(self, e: PageEntry, bounds: list[float]) -> None:
        if e.file_key not in self._layouts:
            self._layouts[e.file_key] = {}

        old = self._layouts[e.file_key].get(e.page_key, {})
        skip_ocr = bool(old.get("skip_ocr", False)) if isinstance(old, dict) else False

        self._layouts[e.file_key][e.page_key] = {
            "bounds": list(bounds),
            "angle": float(self._angle),
            "zoom": float(self._zoom),
            "pan_x": int(self._pan_x),
            "pan_y": int(self._pan_y),
            "skip_ocr": skip_ocr,
        }

    def _save_layout(self) -> None:
        if self._cur_idx < 0 or not self._pages:
            return
        e = self._pages[self._cur_idx]
        self._set_saved(e, self._bounds)
        self._write_layouts_to_disk()
        self._dirty = False
        self._refresh_listbox_mark(self._cur_idx)
        self._update_saved_info()
        self._status(f"Разметка сохранена для {e.label}")

    def _toggle_skip_current(self) -> None:
        if self._cur_idx < 0 or not self._pages:
            return

        e = self._pages[self._cur_idx]

        if e.file_key not in self._layouts:
            self._layouts[e.file_key] = {}

        old = self._layouts[e.file_key].get(e.page_key, {})
        if not isinstance(old, dict):
            old = {
                "bounds": list(self._bounds),
                "angle": float(self._angle),
                "zoom": float(self._zoom),
                "pan_x": int(self._pan_x),
                "pan_y": int(self._pan_y),
            }

        old.setdefault("bounds", list(self._bounds))
        old.setdefault("angle", float(self._angle))
        old.setdefault("zoom", float(self._zoom))
        old.setdefault("pan_x", int(self._pan_x))
        old.setdefault("pan_y", int(self._pan_y))
        old["skip_ocr"] = not bool(old.get("skip_ocr", False))

        self._layouts[e.file_key][e.page_key] = old
        self._write_layouts_to_disk()
        self._dirty = False
        self._refresh_listbox_mark(self._cur_idx)
        self._update_saved_info()

        if old["skip_ocr"]:
            self._status(f"Страница будет пропущена OCR: {e.label}")
        else:
            self._status(f"Страница снова включена в OCR: {e.label}")

    def _copy_to_all(self) -> None:
        if self._cur_idx < 0:
            return
        if not messagebox.askyesno(
            "Копирование на все страницы",
            f"Применить текущую разметку ко всем {len(self._pages)} страницам в папке?\n\n"
            "Это перезапишет индивидуальные настройки страниц.",
            parent=self,
        ):
            return
        for idx, e in enumerate(self._pages):
            self._set_saved(e, self._bounds)
            self._refresh_listbox_mark(idx)
        self._write_layouts_to_disk()
        self._update_saved_info()
        self._status(f"Разметка применена ко всем {len(self._pages)} pages")

    def _refresh_listbox_mark(self, idx: int) -> None:
        e    = self._pages[idx]
        text = self._entry_label(e)
        sel  = idx in self._listbox.curselection()
        self._listbox.delete(idx)
        self._listbox.insert(idx, text)
        if sel:
            self._listbox.selection_set(idx)

    def _update_saved_info(self) -> None:
        lf = self._lf()
        if lf and lf.exists():
            total = sum(len(pgs) for pgs in self._layouts.values())
            self._saved_var.set(f"Файл: {lf.name}\nСохранено страниц: {total}")
        else:
            self._saved_var.set("Пока не сохранено")



    # output path

    def _pick_output(self) -> None:
        p = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Книга Excel", "*.xlsx"), ("Все файлы", "*.*")],
            title="Выберите выходной Excel-файл",
        )
        if p:
            self._out_var.set(p)

    def _resolved_output(self) -> str:
        out = self._out_var.get().strip() or "inventory_output.xlsx"
        if self._folder and not Path(out).is_absolute():
            out = str(self._folder / out)
        return out



    # OCR integration

    def _ocr_current(self) -> None:
        if self._cur_idx < 0:
            messagebox.showinfo("Страница не выбрана", "Сначала выберите страницу.")
            return
        if self._dirty:
            self._save_layout()
        e = self._pages[self._cur_idx]
        self._run_extractor(
            inputs=[str(e.path)],
            output=self._resolved_output(),
            extra_args=["--only-page", str(e.page_num)],
        )

    def _ocr_batch(self) -> None:
        if self._folder is None:
            messagebox.showinfo("Папка не выбрана", "Сначала откройте папку.")
            return
        if self._dirty and messagebox.askyesno("Несохраненные изменения",
                                               "Сохранить текущую разметку перед запуском?"):
            self._save_layout()
        self._run_extractor(inputs=[str(self._folder)], output=self._resolved_output())

    def _run_extractor(self, inputs: list[str], output: str, extra_args: Optional[list[str]] = None) -> None:
        layout_dir = str(self._folder) if self._folder else ""

        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--extractor", *inputs, "--out", output]
        else:
            if not EXTRACTOR_SCRIPT.exists():
                messagebox.showerror(
                    "Скрипт не найден",
                    f"inventory_extractor.py не найден по пути:\n  {EXTRACTOR_SCRIPT}\n\n"
                    "Поместите layout_editor.py и inventory_extractor.py в одну папку.",
                    parent=self,
                )
                return
            cmd = [sys.executable, str(EXTRACTOR_SCRIPT), *inputs, "--out", output]

        if layout_dir:
            cmd += ["--layout-dir", layout_dir]

        if extra_args:
            cmd += extra_args

        self._show_ocr_window(cmd, output, inputs)

    def _show_ocr_window(self, cmd: list[str], output: str, inputs: list[str]) -> None:
        win = tk.Toplevel(self)
        win.title("Выполняется OCR")
        win.geometry("820x520")
        win.resizable(True, True)
        win.grab_set()

        title_var = tk.StringVar(value="Идет извлечение данных…")
        ttk.Label(win, textvariable=title_var, font=("", 12, "bold")).pack(pady=(10, 4))

        hint_var = tk.StringVar(value="Пожалуйста, дождитесь завершения.")
        ttk.Label(win, textvariable=hint_var, foreground="#555").pack(pady=(0, 6))

        log = scrolledtext.ScrolledText(win, height=22, font=("Consolas", 9), state=tk.DISABLED, wrap=tk.WORD)
        log.pack(fill=tk.BOTH, expand=True, padx=8)

        prog_lbl = tk.StringVar(value="Запуск…")
        ttk.Label(win, textvariable=prog_lbl).pack(pady=2)
        bar = ttk.Progressbar(win, mode="indeterminate")
        bar.pack(fill=tk.X, padx=8, pady=4)
        bar.start(12)

        btn_frame = ttk.Frame(win)
        btn_frame.pack(fill=tk.X, padx=8, pady=(2, 8))
        close_btn = ttk.Button(btn_frame, text="Закрыть", state=tk.DISABLED, command=win.destroy)
        close_btn.pack(side=tk.RIGHT)

        result = {"saved_path": ""}

        def _append(text: str) -> None:
            try:
                if not win.winfo_exists():
                    return
                log.config(state=tk.NORMAL)
                log.insert(tk.END, text)
                log.see(tk.END)
                log.config(state=tk.DISABLED)
            except tk.TclError:
                return

        def _finish_and_close(message: str) -> None:
            try:
                bar.stop()
            except tk.TclError:
                pass
            try:
                messagebox.showinfo("Готово", message, parent=win)
            finally:
                if win.winfo_exists():
                    win.after(50, win.destroy)

        def _handle_marker(line: str) -> None:
            line = line.strip()

            if line.startswith("EXCEL_SAVED|"):
                parts = line.split("|")
                if len(parts) >= 3:
                    result["saved_path"] = parts[1]

        def _worker() -> None:
            win.after(0, _append, "Команда:\n  " + " ".join(cmd) + "\n\n")
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                if proc.stdout is not None:
                    for line in proc.stdout:
                        _handle_marker(line)
                        win.after(0, _append, line)
                proc.wait()
                rc = proc.returncode
            except Exception as exc:
                win.after(0, _append, f"\nОШИБКА: {exc}\n")
                rc = -1

            def _done() -> None:
                if not win.winfo_exists():
                    return

                try:
                    bar.stop()
                except tk.TclError:
                    return
                close_btn.config(state=tk.NORMAL)

                if rc == 0:
                    saved = result.get("saved_path") or output
                    title_var.set("✅ Обработка полностью завершена")
                    hint_var.set("Файл Excel успешно сохранен. Можно закрыть окно.")
                    prog_lbl.set(f"Готово: {saved}")
                    self._status(f"OCR завершен → {saved}")
                    _finish_and_close(f"Обработка полностью завершена.\n\nФайл сохранен:\n{saved}")
                else:
                    title_var.set("❌ Обработка завершилась с ошибкой")
                    hint_var.set("Проверьте журнал обработки ниже.")
                    prog_lbl.set(f"Ошибка выполнения, код выхода: {rc}")
                    self._status(f"OCR завершился с ошибкой: {rc}")

            win.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_mousewheel(self, event: tk.Event) -> None:
        old_zoom = self._zoom

        if event.delta > 0:
            new_zoom = min(5.0, self._zoom * 1.15)
        else:
            new_zoom = max(0.25, self._zoom / 1.15)

        if new_zoom == old_zoom:
            return

        rel_x = event.x - self._img_x
        rel_y = event.y - self._img_y

        factor = new_zoom / old_zoom

        self._pan_x = int(event.x - rel_x * factor - (self._cv.winfo_width() - self._img_w * factor) / 2)
        self._pan_y = int(event.y - rel_y * factor - (self._cv.winfo_height() - self._img_h * factor) / 2)

        self._zoom = new_zoom
        self._dirty = True
        self._redraw()


    # status bar

    def _status(self, msg: str) -> None:
        self._status_var.set(msg)
        self.update_idletasks()


def main() -> None:
    if "--extractor" in sys.argv:
        sys.argv.remove("--extractor")

        import importlib.util

        if getattr(sys, "frozen", False):
            base_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        else:
            base_dir = Path(__file__).resolve().parent

        extractor_path = base_dir / "inventory_extractor.py"

        if not extractor_path.exists():
            raise FileNotFoundError(f"inventory_extractor.py не найден: {extractor_path}")
    
        spec = importlib.util.spec_from_file_location("inventory_extractor", extractor_path)
        module = importlib.util.module_from_spec(spec)

        assert spec and spec.loader

        sys.modules["inventory_extractor"] = module

        spec.loader.exec_module(module)

        module.main()
        return

    app = LayoutEditor()
    app.mainloop()


if __name__ == "__main__":
    main()