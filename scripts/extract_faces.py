#!/usr/bin/env python3
"""
Extract face tracks from videos using MTCNN.

Preprocesses raw videos by detecting and cropping faces for each frame.
Output structure:
    output_dir/
    ├── video_id_1/
    │   ├── track_0001/
    │   │   ├── 000000.jpg
    │   │   ├── 000001.jpg
    │   │   └── ...
    │   └── track_0002/
    │       └── ...
    └── video_id_2/
        └── ...

Usage:
    # Process single video
    python scripts/extract_faces.py --video ./video.mp4 --output ./faces

    # Process directory of videos
    python scripts/extract_faces.py --video_dir ./videos --output ./faces

    # Process AVA dataset
    python scripts/extract_faces.py --video_dir ./data/ava/videos \\
        --annotation_file ./data/ava/train_annotations.csv \\
        --output ./data/ava/face_crops
"""

import os
import sys
import cv2
import json
import argparse
from pathlib import Path
from collections import defaultdict, deque

import torch
import numpy as np
from tqdm import tqdm
from facenet_pytorch import MTCNN

sys.path.insert(0, str(Path(__file__).parent.parent))


class FaceExtractor:
    """
    Extracts and tracks faces from videos.
    
    Uses MTCNN for detection and simple IoU-based tracking.
    """
    def __init__(self, image_size=112, device='cuda', min_face_size=40,
                 face_thresholds=[0.6, 0.7, 0.7], margin=20):
        self.image_size = image_size
        self.device = device
        
        print(f"Initializing MTCNN (device: {device})...")
        self.detector = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=face_thresholds,
            factor=0.709,
            post_process=False,
            device=device,
            keep_all=True
        )
    
    def extract_from_video(self, video_path, output_dir, target_fps=25,
                          save_frames=True, every_n_frames=1):
        """
        Extract face tracks from a video.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save face crops
            target_fps: Target frame rate for extraction
            save_frames: Whether to save cropped images
            every_n_frames: Process every Nth frame (for speed)
        
        Returns:
            tracks: Dict of track_id -> list of (frame_idx, bbox)
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        
        if save_frames:
            output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Error: Cannot open {video_path}")
            return {}
        
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = max(1, int(video_fps / target_fps))
        
        # Tracking
        tracks = {}
        track_counter = 0
        active_tracks = {}  # track_id -> {bbox, last_seen}
        max_track_missing = int(target_fps * 2)  # 2 seconds
        
        pbar = tqdm(total=total_frames, desc=f"Processing {video_path.name}")
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process at target FPS
            if frame_idx % frame_interval != 0:
                frame_idx += 1
                pbar.update(1)
                continue
            
            # Detect faces
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, probs = self.detector.detect(frame_rgb)
            
            current_detections = []
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob < 0.9:
                        continue
                    x1, y1, x2, y2 = map(int, box)
                    current_detections.append((x1, y1, x2, y2))
            
            # Match detections to existing tracks
            matched_tracks = set()
            matched_dets = set()
            
            # Sort by detection confidence (already sorted by MTCNN)
            for det_idx, det in enumerate(current_detections):
                best_iou = 0.3
                best_track = None
                
                for track_id, track_info in active_tracks.items():
                    if track_id in matched_tracks:
                        continue
                    iou = self._compute_iou(det, track_info['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_track = track_id
                
                if best_track is not None:
                    active_tracks[best_track]['bbox'] = det
                    active_tracks[best_track]['last_seen'] = frame_idx
                    matched_tracks.add(best_track)
                    matched_dets.add(det_idx)
                
                # Save face crop
                if save_frames:
                    track_dir = output_dir / f"track_{best_track:04d}" if best_track is not None else None
                    if track_dir is None:
                        track_dir = output_dir / f"track_{track_counter:04d}"
                    
                    track_dir.mkdir(exist_ok=True)
                    
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = max(0, det[0]), max(0, det[1]), min(w, det[2]), min(h, det[3])
                    
                    if x2 > x1 and y2 > y1:
                        face_crop = frame_rgb[y1:y2, x1:x2]
                        face_crop = cv2.resize(face_crop, (self.image_size, self.image_size))
                        save_path = track_dir / f"{frame_idx:06d}.jpg"
                        cv2.imwrite(str(save_path), cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR))
            
            # Create new tracks for unmatched detections
            for det_idx, det in enumerate(current_detections):
                if det_idx not in matched_dets:
                    track_id = track_counter
                    track_counter += 1
                    active_tracks[track_id] = {
                        'bbox': det,
                        'last_seen': frame_idx
                    }
                    
                    if save_frames:
                        track_dir = output_dir / f"track_{track_id:04d}"
                        track_dir.mkdir(exist_ok=True)
                        
                        h, w = frame.shape[:2]
                        x1, y1, x2, y2 = max(0, det[0]), max(0, det[1]), min(w, det[2]), min(h, det[3])
                        
                        if x2 > x1 and y2 > y1:
                            face_crop = frame_rgb[y1:y2, x1:x2]
                            face_crop = cv2.resize(face_crop, (self.image_size, self.image_size))
                            save_path = track_dir / f"{frame_idx:06d}.jpg"
                            cv2.imwrite(str(save_path), cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR))
            
            # Remove stale tracks
            active_tracks = {
                k: v for k, v in active_tracks.items()
                if (frame_idx - v['last_seen']) <= max_track_missing
            }
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        print(f"  Found {track_counter} face tracks")
        return tracks
    
    def _compute_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        
        return inter / (union + 1e-8) if union > 0 else 0


def main():
    parser = argparse.ArgumentParser(description='Extract face tracks from videos')
    parser.add_argument('--video', type=str, default=None,
                       help='Single video file')
    parser.add_argument('--video_dir', type=str, default=None,
                       help='Directory of videos')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--target_fps', type=int, default=25,
                       help='Target frame rate')
    parser.add_argument('--image_size', type=int, default=112,
                       help='Face crop size')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    parser.add_argument('--every_n_frames', type=int, default=1,
                       help='Process every N frames')
    
    args = parser.parse_args()
    
    if args.video is None and args.video_dir is None:
        parser.error("Either --video or --video_dir must be specified")
    
    # Initialize extractor
    extractor = FaceExtractor(
        image_size=args.image_size,
        device=args.device
    )
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process videos
    if args.video:
        videos = [Path(args.video)]
    else:
        video_dir = Path(args.video_dir)
        videos = sorted([
            f for f in video_dir.iterdir()
            if f.suffix.lower() in ['.mp4', '.avi', '.mkv', '.mov', '.webm']
        ])
    
    print(f"Found {len(videos)} videos to process")
    
    for video_path in videos:
        video_output = output_dir / video_path.stem
        print(f"\nProcessing: {video_path.name}")
        
        try:
            extractor.extract_from_video(
                video_path=video_path,
                output_dir=video_output,
                target_fps=args.target_fps,
                every_n_frames=args.every_n_frames
            )
        except Exception as e:
            print(f"  Error processing {video_path.name}: {e}")
            continue
    
    print(f"\nDone! Face crops saved to: {output_dir}")


if __name__ == '__main__':
    main()
