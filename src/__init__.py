"""In tiếng Việt được cả khi đầu ra bị chuyển hướng (Windows mặc định cp1252 -> UnicodeEncodeError)."""
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower().replace("-", "") != "utf8":
        _stream.reconfigure(encoding="utf-8")
