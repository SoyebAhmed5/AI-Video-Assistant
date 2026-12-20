import shutil
import subprocess
import sys
import yt_dlp

print("Python:", sys.version)
print("yt-dlp:", yt_dlp.version.__version__)

for executable in ["ffmpeg", "ffprobe", "deno"]:
    path = shutil.which(executable)
    print(f"{executable}: {path or 'NOT FOUND'}")

try:
    result = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        text=True,
        timeout=10
    )
    print("FFmpeg status:", result.returncode)
except Exception as e:
    print("FFmpeg error:", e)

try:
    import yt_dlp_ejs
    print("yt-dlp-ejs: Installed")
except ImportError:
    print("yt-dlp-ejs: NOT INSTALLED")