"""
Download AVA videos from official S3 mirror.
Saves to: D:\LightweightTalkNet\lightweight-asd\data\videos\trainval\
"""

import os
import urllib.request
import ssl

# Base paths (your folder structure)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # lightweight-asd folder
VIDEO_DIR = os.path.join(BASE_DIR, "data", "videos", "trainval")
os.makedirs(VIDEO_DIR, exist_ok=True)

# Disable SSL verification (Windows sometimes needs this)
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

# Video filenames from AVA dataset (with extensions)
VIDEO_FILES = [
    "-5KQ66BBWC4.mkv",
    "-FaXLcSFjUI.mp4",
    "-IELREHX_js.mp4",
    "053oq2xB3oU.mkv",
    "0f39OWEqJ24.mp4",
    "1j20qq1JyX4.mp4",
    "20TAGRElvfE.mkv",
    "26V9UzqSguo.mp4",
    "2DUITARAsWQ.mp4",
    "2PpxiG0WU18.mkv",
]

S3_BASE = "https://s3.amazonaws.com/ava-dataset/trainval/"

print("=" * 60)
print("Downloading AVA Videos from S3")
print(f"Save location: {VIDEO_DIR}")
print("=" * 60)

downloaded = 0
failed = 0

for filename in VIDEO_FILES:
    output_path = os.path.join(VIDEO_DIR, filename)
    url = S3_BASE + filename
    
    # Skip if already exists and > 1MB
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1000000:
        size_mb = os.path.getsize(output_path) / (1024*1024)
        print(f"  {filename} - exists ({size_mb:.1f} MB)")
        downloaded += 1
        continue
    
    print(f"  {filename}...", end=" ", flush=True)
    
    try:
        urllib.request.urlretrieve(url, output_path)
        size_mb = os.path.getsize(output_path) / (1024*1024)
        print(f"OK ({size_mb:.1f} MB)")
        downloaded += 1
    except Exception as e:
        print(f"FAIL ({str(e)[:50]})")
        failed += 1

print("\n" + "=" * 60)
print(f"Done! Downloaded: {downloaded}, Failed: {failed}")
print(f"\nNext: Upload '{os.path.join(BASE_DIR, 'data')}' to Google Drive")
