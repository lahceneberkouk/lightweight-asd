"""
AVA-ActiveSpeaker Dataset Download Helper

Downloads the AVA-ActiveSpeaker dataset annotations and provides
links to download video files.

Usage:
    python scripts/download_ava.py --output_dir ./data/ava --download_annotations

Dataset Info:
    - Annotations: ~2MB
    - Videos: ~60GB (235 movies from YouTube)
    - Pre-extracted face tracks: Available upon request

Alternative (faster):
    Use the pre-extracted TalkNet features available at:
    https://github.com/TaoRuijie/TalkNet-ASD
"""

import os
import csv
import json
import argparse
import subprocess
from pathlib import Path
from urllib.request import urlretrieve
from tqdm import tqdm


# AVA-ActiveSpeaker annotation URLs
AVA_ANNOTATION_URLS = {
    'train': 'https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_train_v1.0.tar.bz2',
    'val': 'https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_val_v1.0.tar.bz2',
    'test': 'https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_test_v1.0.tar.bz2',
    'train_list': 'https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_trainval_v2.1.txt',
    'test_list': 'https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_test_v2.1.txt',
}

# Video source URLs (YouTube)
YOUTUBE_BASE = 'https://www.youtube.com/watch?v={}'


def download_file(url, output_path):
    """Download a file with progress bar."""
    print(f"Downloading: {url}")
    
    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urlretrieve(url, str(output_path), reporthook=t.update_to)


def download_annotations(output_dir):
    """Download all annotation files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Downloading AVA-ActiveSpeaker Annotations")
    print("=" * 60)
    
    for split, url in AVA_ANNOTATION_URLS.items():
        output_file = output_dir / f"ava_activespeaker_{split}.tar.bz2"
        
        if output_file.exists():
            print(f"{split}: Already exists, skipping")
            continue
        
        try:
            download_file(url, output_file)
            
            # Extract
            print(f"Extracting {output_file.name}...")
            subprocess.run(['tar', '-xjf', str(output_file), '-C', str(output_dir)], 
                         capture_output=True)
            print(f"{split}: Done")
        except Exception as e:
            print(f"{split}: Failed - {e}")
    
    print("\nAnnotations downloaded!")
    print(f"Location: {output_dir}")


def generate_video_list(output_dir):
    """Generate list of YouTube video IDs to download."""
    output_dir = Path(output_dir)
    
    # Read train/val video IDs
    video_ids = set()
    
    for split in ['train', 'val']:
        csv_file = output_dir / f"ava_activespeaker_{split}_v1.0.csv"
        if not csv_file.exists():
            continue
        
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                video_ids.add(row['video_id'])
    
    # Save video list
    video_list_file = output_dir / 'video_list.txt'
    with open(video_list_file, 'w') as f:
        for vid in sorted(video_ids):
            f.write(f"{YOUTUBE_BASE.format(vid)}\n")
    
    print(f"\nGenerated video list: {video_list_file}")
    print(f"Total videos: {len(video_ids)}")
    
    return video_ids


def print_download_instructions():
    """Print instructions for downloading videos."""
    print("\n" + "=" * 60)
    print("VIDEO DOWNLOAD INSTRUCTIONS")
    print("=" * 60)
    print("""
Option 1: Use yt-dlp (recommended)
    pip install yt-dlp
    yt-dlp -a video_list.txt -P ./videos -f 'bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4]/best'

Option 2: Use youtube-dl
    pip install youtube-dl
    youtube-dl -a video_list.txt -o './videos/%(id)s.%(ext)s' -f 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]'

Option 3: Manual download
    Open video_list.txt and download each video manually.

Option 4: Use pre-extracted features (FASTEST)
    The TalkNet repository provides pre-extracted features:
    https://github.com/TaoRuijie/TalkNet-ASD
    
    Download from Google Drive link in their README.
    This skips video download and face extraction entirely!
    
    Steps:
    1. Download pre-extracted features (~20GB)
    2. Extract to ./data/ava/
    3. Start training immediately
""")


def download_talknet_features(output_dir):
    """
    Instructions for downloading TalkNet pre-extracted features.
    These are the recommended way to get started quickly.
    """
    print("\n" + "=" * 60)
    print("PRE-EXTRACTED FEATURES (RECOMMENDED)")
    print("=" * 60)
    print("""
The TalkNet repository provides pre-extracted features that allow
you to start training immediately without downloading 60GB of videos.

1. Visit: https://github.com/TaoRuijie/TalkNet-ASD

2. Find the Google Drive link in the README (usually):
   https://drive.google.com/file/d/1C3lP84FmSpX4VKH_9BvvG_F7YcOVkQdH/view

3. Download and extract:
   unzip talknet_features.zip -d {output_dir}

4. The features include:
   - Pre-extracted face crops (112x112)
   - Pre-extracted audio features
   - Train/val annotations
   
5. Start training with:
   python train.py --data_dir {output_dir} --use_preextracted
""".format(output_dir=output_dir))


def create_directory_structure(output_dir):
    """Create the recommended directory structure."""
    dirs = [
        'annotations',
        'videos',
        'face_crops',
        'audio',
        'pretrained',
        'checkpoints',
        'logs',
    ]
    
    output_dir = Path(output_dir)
    for d in dirs:
        (output_dir / d).mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreated directory structure in: {output_dir}")
    print("""
Recommended structure:
{output_dir}/
├── annotations/      # CSV annotation files
├── videos/           # Raw video files (mp4)
├── face_crops/       # Extracted face images
├── audio/            # Extracted audio (wav)
├── pretrained/       # Pretrained model weights
├── checkpoints/      # Training checkpoints
└── logs/             # Training logs
""".format(output_dir=output_dir))


def main():
    parser = argparse.ArgumentParser(
        description='AVA-ActiveSpeaker Dataset Setup Helper',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download annotations only
    python scripts/download_ava.py --output_dir ./data/ava --download_annotations
    
    # Setup full directory structure
    python scripts/download_ava.py --output_dir ./data/ava --setup_dirs
    
    # Full setup
    python scripts/download_ava.py --output_dir ./data/ava --all
        """
    )
    
    parser.add_argument('--output_dir', type=str, default='./data/ava',
                       help='Output directory for dataset')
    parser.add_argument('--download_annotations', action='store_true',
                       help='Download annotation files')
    parser.add_argument('--setup_dirs', action='store_true',
                       help='Create directory structure')
    parser.add_argument('--show_instructions', action='store_true',
                       help='Show video download instructions')
    parser.add_argument('--show_features_info', action='store_true',
                       help='Show pre-extracted features info')
    parser.add_argument('--all', action='store_true',
                       help='Run all setup steps')
    
    args = parser.parse_args()
    
    if args.all:
        args.download_annotations = True
        args.setup_dirs = True
        args.show_instructions = True
        args.show_features_info = True
    
    print("=" * 60)
    print("AVA-ActiveSpeaker Dataset Setup")
    print("=" * 60)
    
    if args.setup_dirs:
        create_directory_structure(args.output_dir)
    
    if args.download_annotations:
        download_annotations(Path(args.output_dir) / 'annotations')
        generate_video_list(Path(args.output_dir) / 'annotations')
    
    if args.show_instructions:
        print_download_instructions()
    
    if args.show_features_info:
        download_talknet_features(args.output_dir)
    
    if not any([args.download_annotations, args.setup_dirs, 
                args.show_instructions, args.show_features_info, args.all]):
        parser.print_help()
        print("\nTip: Use --all to run all setup steps")


if __name__ == '__main__':
    main()
