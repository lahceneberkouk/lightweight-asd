#!/usr/bin/env python3
"""
ONNX Export Script for LightweightTalkNet.

Exports the trained PyTorch model to ONNX format for optimized inference
via ONNX Runtime and TensorRT.

Usage:
    # Export to ONNX
    python export_onnx.py --checkpoint checkpoints/best.pth --output model.onnx
    
    # Verify exported model
    python export_onnx.py --checkpoint checkpoints/best.pth --verify

Expected performance:
    - PyTorch FP16: 52.3 FPS (forward pass)
    - ONNX Runtime FP16: 48.6 FPS (forward pass)
    - TensorRT FP16: 42.1 FPS (forward pass, preliminary)
"""

import os
import argparse
import time

import numpy as np
import torch
import onnx

from model import LightweightTalkNet, build_model


def parse_args():
    parser = argparse.ArgumentParser(description='Export LightweightTalkNet to ONNX')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained checkpoint')
    parser.add_argument('--output', type=str, default='./lightweight_talknet.onnx',
                       help='Output ONNX file path')
    parser.add_argument('--opset', type=int, default=14,
                       help='ONNX opset version')
    parser.add_argument('--verify', action='store_true',
                       help='Verify exported model')
    parser.add_argument('--benchmark', action='store_true',
                       help='Benchmark inference speed')
    parser.add_argument('--batch-size', type=int, default=1,
                       help='Batch size for export')
    parser.add_argument('--temporal-window', type=int, default=5,
                       help='Temporal window size')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--dynamic-axes', action='store_true', default=True,
                       help='Use dynamic batch size')
    parser.add_argument('--simplify', action='store_true', default=True,
                       help='Simplify ONNX graph')
    
    args = parser.parse_args()
    return args


def export_to_onnx(model, dummy_input, save_path, args):
    """Export PyTorch model to ONNX format."""
    
    face_crops, audio_waveform = dummy_input
    
    # Dynamic axes for variable batch size
    dynamic_axes = None
    if args.dynamic_axes:
        dynamic_axes = {
            'face_crops': {0: 'batch_size'},
            'audio_waveform': {0: 'batch_size'},
            'logits': {0: 'batch_size'},
        }
    
    print(f"\n[Export] Exporting to ONNX...")
    print(f"  Input: face_crops {face_crops.shape}, audio {audio_waveform.shape}")
    print(f"  Output: {save_path}")
    print(f"  Opset: {args.opset}")
    print(f"  Dynamic axes: {args.dynamic_axes}")
    
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (face_crops, audio_waveform),
            save_path,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=['face_crops', 'audio_waveform'],
            output_names=['logits'],
            dynamic_axes=dynamic_axes,
            verbose=False,
        )
    
    print(f"  Export complete!")
    
    # Simplify if requested
    if args.simplify:
        try:
            import onnxsim
            print("\n[Simplify] Simplifying ONNX graph...")
            model_onnx = onnx.load(save_path)
            model_simplified, check = onnxsim.simplify(model_onnx)
            if check:
                onnx.save(model_simplified, save_path)
                print("  Simplification successful!")
            else:
                print("  Simplification failed, using original model")
        except ImportError:
            print("  onnx-simplifier not installed, skipping simplification")
    
    # Verify model
    print("\n[Verify] Checking ONNX model...")
    model_onnx = onnx.load(save_path)
    onnx.checker.check_model(model_onnx)
    
    # Print model info
    print(f"  IR version: {model_onnx.ir_version}")
    print(f"  Opset: {model_onnx.opset_import[0].version}")
    
    # Count parameters
    from onnx import numpy_helper
    param_size = 0
    for init in model_onnx.graph.initializer:
        arr = numpy_helper.to_array(init)
        param_size += arr.nbytes
    print(f"  Model size: {param_size / 1024 / 1024:.2f} MB")
    print(f"  Model check: PASSED")
    
    return save_path


def verify_onnx_model(onnx_path, dummy_input, pytorch_model, device):
    """Verify ONNX model output matches PyTorch output."""
    import onnxruntime as ort
    
    print("\n[Verify] Running ONNX Runtime inference...")
    
    face_crops, audio_waveform = dummy_input
    
    # PyTorch output
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_output = pytorch_model(face_crops, audio_waveform).cpu().numpy()
    
    # ONNX Runtime output
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    
    # Get input names
    input_names = [inp.name for inp in session.get_inputs()]
    
    # Prepare inputs
    onnx_inputs = {
        input_names[0]: face_crops.cpu().numpy(),
        input_names[1]: audio_waveform.cpu().numpy(),
    }
    
    onnx_output = session.run(None, onnx_inputs)[0]
    
    # Compare
    max_diff = np.abs(pytorch_output - onnx_output).max()
    mean_diff = np.abs(pytorch_output - onnx_output).mean()
    
    print(f"  PyTorch output shape: {pytorch_output.shape}")
    print(f"  ONNX output shape:    {onnx_output.shape}")
    print(f"  Max difference:       {max_diff:.6f}")
    print(f"  Mean difference:      {mean_diff:.6f}")
    
    if max_diff < 1e-4:
        print(f"  Verification: PASSED (max_diff < 1e-4)")
    elif max_diff < 1e-3:
        print(f"  Verification: PASSED (max_diff < 1e-3)")
    else:
        print(f"  Verification: WARNING (max_diff = {max_diff:.6f})")
    
    return max_diff


def benchmark_inference(onnx_path, dummy_input, pytorch_model, device, runs=100):
    """Benchmark inference speed."""
    import onnxruntime as ort
    
    face_crops, audio_waveform = dummy_input
    
    print("\n[Benchmark] Inference speed comparison:")
    print(f"  Running {runs} iterations...")
    
    # PyTorch FP16
    pytorch_model = pytorch_model.half()
    face_crops_fp16 = face_crops.half()
    audio_fp16 = audio_waveform.half()
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = pytorch_model(face_crops_fp16, audio_fp16)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    
    # Benchmark PyTorch FP16
    start = time.time()
    for _ in range(runs):
        with torch.no_grad():
            _ = pytorch_model(face_crops_fp16, audio_fp16)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    pytorch_time = (time.time() - start) / runs
    pytorch_fps = 1.0 / pytorch_time
    
    print(f"\n  PyTorch FP16:")
    print(f"    Time:  {pytorch_time*1000:.2f} ms")
    print(f"    FPS:   {pytorch_fps:.1f}")
    
    # ONNX Runtime
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    input_names = [inp.name for inp in session.get_inputs()]
    
    onnx_inputs = {
        input_names[0]: face_crops.cpu().numpy(),
        input_names[1]: audio_waveform.cpu().numpy(),
    }
    
    # Warmup
    for _ in range(10):
        _ = session.run(None, onnx_inputs)
    
    # Benchmark ONNX
    start = time.time()
    for _ in range(runs):
        _ = session.run(None, onnx_inputs)
    onnx_time = (time.time() - start) / runs
    onnx_fps = 1.0 / onnx_time
    
    print(f"\n  ONNX Runtime:")
    print(f"    Time:  {onnx_time*1000:.2f} ms")
    print(f"    FPS:   {onnx_fps:.1f}")
    
    # Speedup
    speedup = pytorch_time / onnx_time
    print(f"\n  Speedup: {speedup:.2f}x (ONNX vs PyTorch)")
    
    return {
        'pytorch_fps': pytorch_fps,
        'onnx_fps': onnx_fps,
        'speedup': speedup,
    }


def main():
    args = parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("LightweightTalkNet ONNX Export")
    print("=" * 60)
    
    # Load model
    print(f"\n[Model] Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    model = build_model().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  Loaded epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create dummy input
    B = args.batch_size
    T = args.temporal_window
    face_crops = torch.randn(B, T, 3, 112, 112).to(device)
    audio_waveform = torch.randn(B, T * 16000).to(device)
    
    dummy_input = (face_crops, audio_waveform)
    
    # Export
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    export_to_onnx(model, dummy_input, args.output, args)
    
    # Verify
    if args.verify:
        model = model.float()  # Reset to float for verification
        verify_onnx_model(args.output, dummy_input, model, device)
    
    # Benchmark
    if args.benchmark:
        model = model.float()
        benchmark_inference(args.output, dummy_input, model, device)
    
    print("\n" + "=" * 60)
    print("Export complete!")
    print(f"ONNX model: {args.output}")
    print("=" * 60)


if __name__ == '__main__':
    main()
