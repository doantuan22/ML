# Ghi log chi tiết mỗi lần chạy. Dùng log_run.start() để mở, get() để lấy log đang mở
import contextlib
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config

WIDTH = 110


def fmt(v, digits=6):
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{digits}g}"
    if isinstance(v, np.ndarray):
        if v.size <= 10:
            return "[" + ", ".join(fmt(x, digits) for x in v.ravel()) + "]"
        return summary(v)
    if isinstance(v, (list, tuple)) and len(v) <= 12:
        return "[" + ", ".join(fmt(x, digits) for x in v) + "]"
    if isinstance(v, dict) and len(v) <= 12:
        return "{" + ", ".join(f"{k}: {fmt(x, digits)}" for k, x in v.items()) + "}"
    return str(v)


def summary(a):
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return f"mảng rỗng {a.shape}"
    return (f"mảng {a.shape}: min={a.min():.4g}, max={a.max():.4g}, tb={a.mean():.4g}, "
            f"‖·‖₂={np.linalg.norm(a):.4g}")


class RunLog:
    active = True

    def __init__(self, path, title, every_batch=True, parent=None):
        # parent: ghi nối thành một phần của file phiên
        self.parent = parent
        self.t0 = time.perf_counter()
        self.n = 0
        self.depth = 0
        self.every_batch = every_batch
        self.feature_names = None
        self.title = title
        if parent is None:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(self.path, "w", encoding="utf-8")
            self.lines = 0
            self.parts = []
            self._w("=" * WIDTH + "\n" + title + "\n" + "=" * WIDTH + "\n")
            self.kv({"bắt đầu": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "file log": str(self.path),
                     "python": sys.version.split()[0], "numpy": np.__version__, "máy": platform.platform()})
        else:
            self.path, self.f = parent.path, parent.f
            self.index = len(parent.parts) + 1
            self._w("\n\n" + "#" * WIDTH + "\n")
            self.start_line = self.root.lines + 1
            self._w(f"PHẦN {self.index}  |  {title}\n" + "#" * WIDTH + "\n")
            self.kv({"bắt đầu": f"{datetime.now():%Y-%m-%d %H:%M:%S}"})

    @property
    def root(self):
        return self.parent if self.parent is not None else self

    def _w(self, text):
        self.f.write(text)
        self.root.lines += text.count("\n")

    # ghi
    def _elapsed(self):
        return f"+{time.perf_counter() - self.t0:9.3f}s"

    def line(self, text=""):
        pad = "    " * self.depth
        for row in str(text).split("\n"):
            self._w(pad + row + "\n")

    def section(self, title):
        self._w("\n" + "=" * WIDTH + "\n" + f"{title}" + "\n" + "=" * WIDTH + "\n")

    def step(self, text):
        if self.depth == 0:
            self.n += 1
            head = f"[{self._elapsed()}] [Bước {self.n}] "
        else:
            head = f"[{self._elapsed()}] • "
        self.line(head + str(text))

    @contextlib.contextmanager
    def block(self, title):
        self.step(title)
        self.depth += 1
        start = time.perf_counter()
        try:
            yield self
        finally:
            self.line(f"(xong sau {time.perf_counter() - start:.3f}s)")
            self.depth -= 1

    def kv(self, d=None, digits=6, **kw):
        d = {**(d or {}), **kw}
        if not d:
            return
        w = max(len(str(k)) for k in d)
        for k, v in d.items():
            self.line(f"  {str(k).ljust(w)} : {fmt(v, digits)}")

    def table(self, rows, columns, digits=5):
        # rows: list các list giá trị
        cells = [[fmt(v, digits) if not isinstance(v, str) else v for v in r] for r in rows]
        widths = [max([len(str(c))] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
        self.line("  " + " | ".join(str(c).rjust(w) for c, w in zip(columns, widths)))
        self.line("  " + "-+-".join("-" * w for w in widths))
        for r in cells:
            self.line("  " + " | ".join(v.rjust(w) for v, w in zip(r, widths)))

    def metrics(self, m, title=None):
        if title:
            self.line(title)
        self.kv({k: v for k, v in m.items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)})
        if "confusion" in m:
            labels = [str(x) for x in m["labels"]]
            self.line("  Ma trận nhầm lẫn (hàng = nhãn thật, cột = nhãn đoán):")
            self.table([[lab] + list(row) for lab, row in zip(labels, m["confusion"])], ["thật \\ đoán"] + labels)

    def name(self, f):
        # Tên đặc trưng thứ f
        if self.feature_names is not None and 0 <= f < len(self.feature_names):
            return f"{self.feature_names[f]} (#{f})"
        return f"x{f}"

    def close(self, ok=True):
        seconds = time.perf_counter() - self.t0
        if self.parent is not None:
            self._w("\n" + "-" * WIDTH + "\n" + f"KẾT THÚC PHẦN {self.index}: {'thành công' if ok else 'LỖI'}, "
                    f"thời gian {seconds:.3f}s\n")
            self.parent.parts.append((self.index, self.start_line, "ok" if ok else "LỖI", round(seconds, 3), self.title))
            return
        if self.parts:
            self.section(f"MỤC LỤC: {len(self.parts)} PHẦN TRONG FILE (dòng = dòng bắt đầu của phần, tìm 'PHẦN k')")
            self.table([list(p) for p in self.parts], ["phần", "dòng", "kết quả", "giây", "nội dung"])
        self._w("\n" + "=" * WIDTH + "\n" + f"KẾT THÚC: {'thành công' if ok else 'LỖI'} lúc "
                f"{datetime.now():%Y-%m-%d %H:%M:%S}, tổng thời gian {seconds:.3f}s\n")
        self.f.close()


class NullLog:
    # Không ghi gì
    active = False
    every_batch = False
    feature_names = None

    def __getattr__(self, _):
        return lambda *a, **k: None

    @contextlib.contextmanager
    def block(self, title):
        yield self

    def name(self, f):
        return f"x{f}"


NULL = NullLog()
_stack = []
_session = None


def get():
    return _stack[-1] if _stack else NULL


@contextlib.contextmanager
def tat():
    # Tạm tắt ghi log
    _stack.append(NULL)
    try:
        yield
    finally:
        _stack.pop()


def _unique(path):
    path = Path(path)
    k = 2
    while path.exists():
        path = path.with_name(f"{path.stem.split('~')[0]}~{k}{path.suffix}")
        k += 1
    return path


@contextlib.contextmanager
def _run(log):
    _stack.append(log)
    ok = False
    try:
        yield log
        ok = True
    except BaseException as e:
        if not getattr(e, "_da_ghi_log", False):
            log.section("LỖI KHI CHẠY")
            log.line(traceback.format_exc())
            try:
                e._da_ghi_log = True
            except AttributeError:
                pass
        raise
    finally:
        _stack.pop()
        log.close(ok)


@contextlib.contextmanager
def start(path, title):
    # Đang có phiên thì ghi nối, không thì mở file tại path
    if _session is not None:
        log = RunLog(None, title, every_batch=config.LOG_EVERY_BATCH, parent=_session)
    else:
        log = RunLog(_unique(path), title, every_batch=config.LOG_EVERY_BATCH)
    with _run(log):
        yield log


@contextlib.contextmanager
def session(path, title):
    # Gom mọi lần chạy bên trong vào một file log
    global _session
    if _session is not None:
        yield _session
        return
    _session = RunLog(_unique(path), title, every_batch=config.LOG_EVERY_BATCH)
    try:
        with _run(_session) as log:
            yield log
    finally:
        _session = None


def log_dir(task):
    return Path(config.LOG_DIR) / task


def stamp():
    return f"{datetime.now():%Y%m%d-%H%M%S}"
