#!/usr/bin/env python3
"""
Real-Time Active Speaker Detection Demo

Processes a video file and visualizes active speaker predictions
in real-time. Draws bounding boxes around active speakers.

Usage:
    # Process a video file
    python demo.py --checkpoint ./checkpoints/best_model.pth \\
        --video ./test_video.mp4 --output ./output_video.mp4

    # Process with specific face detection
    python demo.py --checkpoint ./checkpoints/best_model.pth \\
        --video ./test_video.mp4 --face_detector mtcnn

    # Real-time webcam demo
    python demo.py --checkpoint ./checkpoints/best_model.pth \\
        --webcam --camera_id 0

    # Adjust inference settings
    python demo.py --checkpoint ./checkpoints/best_model.pth \\
        --video ./test_video.mp4 --clip_length 3 --fps 15
"""

import os
import sys
import argparse
import tempfile
import subprocess
from pathlib import Path
from collections import deque

import torch
import torch.nn as nn
import numpy as np
import cv2
from facenet_pytorch import MTCNN
from torch.cuda.amp import autocast

sys.path.insert(0, str(Path(__file__).parent))

from model import LightweightTalkNet, StudentTalkNet
from utils import get_device


class FaceTracker:
    """
    Simple face tracker using IoU-based assignment.
    Maintains face tracks across frames.
    """
    def __init__(self, max_missing=5, min_iou=0.3):
        self.tracks = {}  # track_id -> {bbox, missing_count, features}
        self.next_id = 0
        self.max_missing = max_missing
        self.min_iou = min_iou
    
    def update(self, detections):
        """
        Update tracks with new detections.
        
        Args:
            detections: List of (x1, y1, x2, y2) boxes
        
        Returns:
            List of (track_id, bbox) assignments
        """
        # Increment missing count for all tracks
        for tid in self.tracks:
            self.tracks[tid]['missing'] += 1
        
        # Assign detections to existing tracks
        assigned = set()
        assignments = []
        
        # Sort tracks by missing count (prefer recently seen)
        sorted_tracks = sorted(
            self.tracks.items(),
            key=lambda x: x[1]['missing']
        )
        
        for tid, track_data in sorted_tracks:
            best_iou = self.min_iou
            best_det_idx = -1
            
            for i, det in enumerate(detections):
                if i in assigned:
                    continue
                iou = self._compute_iou(track_data['bbox'], det)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = i
            
            if best_det_idx >= 0:
                self.tracks[tid]['bbox'] = detections[best_det_idx]
                self.tracks[tid]['missing'] = 0
                assigned.add(best_det_idx)
                assignments.append((tid, detections[best_det_idx]))
        
        # Create new tracks for unassigned detections
        for i, det in enumerate(detections):
            if i not in assigned:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'bbox': det,
                    'missing': 0
                }
                assignments.append((tid, det))
        
        # Remove stale tracks
        self.tracks = {
            k: v for k, v in self.tracks.items()
            if v['missing'] <= self.max_missing
        }
        
        return assignments
    
    @staticmethod
    def _compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        
        return inter / (union + 1e-8)


class ActiveSpeakerDetector:
    """
    End-to-end active speaker detector for video processing.
    
    Handles:
        - Face detection and tracking
        - Face crop extraction
        - Audio extraction and mel spectrogram computation
        - Model inference
        - Visualization
    """
    def __init__(self, checkpoint_path, device='cuda', 
                 clip_length=5, fps=25, image_size=112, n_mels=80,
                 use_amp=True, model_type='lightweight'):
        self.device = torch.device(device) if torch.cuda.is_available() else torch.device('cpu')
        self.clip_length = clip_length
        self.fps = fps
        self.image_size = image_size
        self.n_mels = n_mels
        self.use_amp = use_amp
        self.buffer_size = int(clip_length * fps)
        
        # Load model
        self.model = self._load_model(checkpoint_path, model_type)
        
        # Face detector
        self.face_detector = MTCNN(
            image_size=image_size,
            margin=10,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            device=self.device,
            keep_all=True
        )
        
        # Face tracker
        self.face_tracker = FaceTracker(max_missing=5)
        
        # Audio mel transform
        import torchaudio
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
            power=2.0,
            normalized=True
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(st_ref=1.0, top_db=80)
        
        # Frame buffer per track
        self.frame_buffers = {}  # track_id -> deque of (frame_idx, face_crop)
        self.audio_buffer = deque(maxlen=int(clip_length * 16000))
    
    def _load_model(self, checkpoint_path, model_type):
        """Load model from checkpoint."""
        if model_type == 'student':
            model = StudentTalkNet(n_mels=self.n_mels)
        else:
            model = LightweightTalkNet(
                clip_frames=self.buffer_size,
                n_mels=self.n_mels
            )
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        model.eval()
        
        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Loaded model: {params:.2f}M parameters")
        
        return model
    
    def process_video(self, video_path, output_path=None, display=False):
        """
        Process a video file and optionally save output.
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video (optional)
            display: Whether to show real-time display
        
        Returns:
            results: List of frame predictions
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video: {width}x{height} @ {video_fps:.1f}fps, {total_frames} frames")
        
        # Setup video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, video_fps, (width, height))
        
        # Extract full audio
        audio_data = self._extract_video_audio(video_path)
        
        results = []
        frame_idx = 0
        frame_skip = max(1, int(video_fps / self.fps))
        
        print("Processing...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process at target fps
            if frame_idx % frame_skip == 0:
                annotated_frame, frame_results = self._process_frame(
                    frame, frame_idx, video_fps, audio_data
                )
                results.extend(frame_results)
            else:
                annotated_frame = frame
            
            # Write output
            if writer:
                writer.write(annotated_frame)
            
            # Display
            if display:
                cv2.imshow('Active Speaker Detection', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                print(f"  Processed {frame_idx}/{total_frames} frames")
        
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        print(f"Done! Processed {frame_idx} frames")
        if output_path:
            print(f"Output saved to: {output_path}")
        
        return results
    
    def process_webcam(self, camera_id=0):
        """
        Real-time webcam demo.
        
        Args:
            camera_id: Camera device ID
        """
        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("Webcam active. Press 'q' to quit.")
        
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Simple audio simulation (webcam has no audio)
            # In practice, you'd need to capture audio separately
            dummy_audio = np.zeros(int(self.clip_length * 16000))
            
            annotated_frame, _ = self._process_frame(
                frame, frame_idx, 25, dummy_audio
            )
            
            cv2.imshow('Active Speaker Detection', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_idx += 1
        
        cap.release()
        cv2.destroyAllWindows()
    
    def _process_frame(self, frame, frame_idx, video_fps, audio_data):
        """Process a single frame."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Detect faces
        boxes, probs = self.face_detector.detect(frame_rgb)
        
        results = []
        
        if boxes is None or len(boxes) == 0:
            return frame, results
        
        # Track faces
        detections = [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in boxes]
        tracks = self.face_tracker.update(detections)
        
        # Process each track
        for track_id, bbox in tracks:
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            
            # Extract face crop
            face_crop = frame_rgb[y1:y2, x1:x2]
            face_crop = cv2.resize(face_crop, (self.image_size, self.image_size))
            
            # Add to buffer
            if track_id not in self.frame_buffers:
                self.frame_buffers[track_id] = deque(maxlen=self.buffer_size)
            self.frame_buffers[track_id].append((frame_idx, face_crop))
            
            # Run inference when buffer is full
            if len(self.frame_buffers[track_id]) >= self.buffer_size // 2:
                # Prepare video clip
                face_sequence = list(self.frame_buffers[track_id])
                
                # Pad if needed
                while len(face_sequence) < self.buffer_size:
                    face_sequence.append(face_sequence[-1])
                face_sequence = face_sequence[-self.buffer_size:]
                
                # Extract audio for this time window
                start_sample = int((frame_idx - self.buffer_size / self.fps) * 16000)
                end_sample = int(frame_idx / video_fps * 16000) if video_fps > 0 else start_sample + int(self.clip_length * 16000)
                start_sample = max(0, start_sample)
                end_sample = min(len(audio_data), end_sample)
                
                if end_sample > start_sample:
                    audio_clip = audio_data[start_sample:end_sample]
                else:
                    audio_clip = np.zeros(int(self.clip_length * 16000))
                
                # Run model
                score = self._run_inference(face_sequence, audio_clip)
                
                # Determine color and label
                is_speaking = score > 0.5
                color = (0, 255, 0) if is_speaking else (0, 0, 255)
                label = f"Speaking: {score:.2f}" if is_speaking else f"Silent: {score:.2f}"
                
                # Draw
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                results.append({
                    'frame': frame_idx,
                    'track_id': track_id,
                    'bbox': [x1, y1, x2, y2],
                    'score': float(score),
                    'speaking': bool(is_speaking)
                })
            else:
                # Buffering - show gray box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                cv2.putText(frame, f"Buffering...", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        
        return frame, results
    
    def _run_inference(self, face_sequence, audio_clip):
        """Run model inference on a face sequence and audio clip."""
        # Prepare video tensor
        video_tensor = torch.from_numpy(
            np.stack(face_sequence)[:, 1]  # Get just the crops
        ).float().permute(0, 3, 1, 2) / 255.0  # T x 3 x H x W
        
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        video_tensor = (video_tensor - mean) / std
        video_tensor = video_tensor.unsqueeze(0).to(self.device)  # 1 x T x 3 x H x W
        
        # Prepare audio tensor
        if len(audio_clip) < int(self.clip_length * 16000):
            audio_clip = np.pad(audio_clip, 
                               (0, int(self.clip_length * 16000) - len(audio_clip)))
        
        audio_tensor = torch.from_numpy(audio_clip[:int(self.clip_length * 16000)]).float()
        audio_tensor = audio_tensor.unsqueeze(0)  # 1 x samples
        
        # Compute mel spectrogram
        mel_spec = self.mel_transform(audio_tensor)  # 1 x n_mels x time
        mel_spec = self.amplitude_to_db(mel_spec)
        mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)
        mel_spec = mel_spec.unsqueeze(0).to(self.device)  # 1 x 1 x n_mels x time
        
        # Pad or trim to expected size
        target_time = 500
        if mel_spec.shape[-1] < target_time:
            mel_spec = torch.nn.functional.pad(mel_spec, (0, target_time - mel_spec.shape[-1]))
        else:
            mel_spec = mel_spec[:, :, :, :target_time]
        
        # Pad video to buffer_size
        if video_tensor.shape[1] < self.buffer_size:
            pad_len = self.buffer_size - video_tensor.shape[1]
            video_tensor = torch.cat([
                video_tensor,
                video_tensor[:, -1:].repeat(1, pad_len, 1, 1, 1)
            ], dim=1)
        
        # Run model
        with torch.no_grad():
            with autocast(enabled=self.use_amp):
                _, clip_pred = self.model(video_tensor, mel_spec)
        
        return clip_pred.item()
    
    def _extract_video_audio(self, video_path):
        """Extract audio from video file."""
        try:
            import torchaudio
            waveform, sr = torchaudio.load(str(video_path))
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0)
            return waveform.squeeze().numpy()
        except:
            # Fallback: use ffmpeg
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            temp_file.close()
            
            try:
                subprocess.run([
                    'ffmpeg', '-y', '-i', str(video_path),
                    '-ar', '16000', '-ac', '1', '-vn', temp_file.name
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
                
                import torchaudio
                waveform, _ = torchaudio.load(temp_file.name)
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0)
                return waveform.squeeze().numpy()
            except:
                return np.zeros(16000)
            finally:
                os.unlink(temp_file.name)


def parse_args():
    parser = argparse.ArgumentParser(description='Active Speaker Detection Demo')
    
    # Input
    parser.add_argument('--video', type=str, default=None,
                       help='Input video file')
    parser.add_argument('--webcam', action='store_true',
                       help='Use webcam input')
    parser.add_argument('--camera_id', type=int, default=0,
                       help='Camera device ID')
    
    # Model
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Model checkpoint path')
    parser.add_argument('--model_type', type=str, default='lightweight',
                       choices=['lightweight', 'student'])
    
    # Output
    parser.add_argument('--output', type=str, default=None,
                       help='Output video path')
    parser.add_argument('--display', action='store_true',
                       help='Display real-time output')
    
    # Inference settings
    parser.add_argument('--clip_length', type=int, default=5,
                       help='Clip length in seconds')
    parser.add_argument('--fps', type=int, default=25,
                       help='Processing FPS')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    if not args.webcam and args.video is None:
        parser.error("Either --video or --webcam must be specified")
    
    return args


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Active Speaker Detection - Demo")
    print("=" * 60)
    
    # Create detector
    detector = ActiveSpeakerDetector(
        checkpoint_path=args.checkpoint,
        device=args.device,
        clip_length=args.clip_length,
        fps=args.fps,
        model_type=args.model_type
    )
    
    # Process
    if args.webcam:
        detector.process_webcam(camera_id=args.camera_id)
    else:
        results = detector.process_video(
            video_path=args.video,
            output_path=args.output,
            display=args.display
        )
        
        # Print summary
        speaking_frames = sum(1 for r in results if r['speaking'])
        print(f"\nResults: {speaking_frames}/{len(results)} frames with active speaker")


if __name__ == '__main__':
    main()
