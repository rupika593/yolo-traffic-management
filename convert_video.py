
from pathlib import Path
import subprocess
import imageio_ffmpeg

BASE_DIR = Path(__file__).resolve().parent

input_video = BASE_DIR / "results" / "tracked_video.mp4"
output_video = BASE_DIR / "results" / "tracked_video_browser.mp4"

if not input_video.exists():
    print("ERROR: Original processed video not found!")
    raise SystemExit

if input_video.stat().st_size == 0:
    print("ERROR: The original video is empty!")
    raise SystemExit

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

command = [
    ffmpeg,
    "-y",
    "-i", str(input_video),
    "-c:v", "libx264",
    "-preset", "fast",
    "-crf", "23",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-an",
    str(output_video)
]

try:
    subprocess.run(command, check=True)

    print("\nVideo conversion successful!")
    print("New video:", output_video)
    print(
        "File size:",
        round(output_video.stat().st_size / (1024 * 1024), 2),
        "MB"
    )

except subprocess.CalledProcessError as error:
    print("Video conversion failed:", error)
