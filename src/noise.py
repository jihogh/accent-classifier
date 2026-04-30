import torch
import numpy as np
import matplotlib.pyplot as plt
import torchaudio
from functools import lru_cache
from pathlib import Path
from dataset import get_dataloaders
from model import AccentClassifier
import torchaudio.transforms as T
import torch.nn.functional as F

try:
    from pedalboard import Pedalboard, Reverb
except ImportError:
    Pedalboard = None
    Reverb = None


def add_noise(waveform, snr_db):
    signal_power = waveform.pow(2).mean()
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = torch.randn_like(waveform) * noise_power.sqrt()
    return waveform + noise


def match_rms(reference, transformed, eps=1e-8):
    reference_rms = reference.pow(2).mean().sqrt().clamp_min(eps)
    transformed_rms = transformed.pow(2).mean().sqrt().clamp_min(eps)
    return transformed * (reference_rms / transformed_rms)


def match_rms_batch(reference, transformed, eps=1e-8):
    reference_rms = reference.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(eps)
    transformed_rms = transformed.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(eps)
    return transformed * (reference_rms / transformed_rms)


@lru_cache(maxsize=None)
def build_room_impulse_response(
    sample_rate=16000,
    room_size=0.5,
    reverb_seconds=0.8,
    early_reflection_count=6,
):
    ir_length = max(int(sample_rate * reverb_seconds), 1)
    impulse = torch.zeros(ir_length, dtype=torch.float32)
    impulse[0] = 1.0

    early_positions = torch.linspace(0.012, 0.08, steps=early_reflection_count)
    early_gains = torch.linspace(0.7, 0.25, steps=early_reflection_count) * (0.4 + 0.6 * room_size)
    for position, gain in zip(early_positions, early_gains):
        sample_idx = min(int(position.item() * sample_rate * (0.7 + 0.6 * room_size)), ir_length - 1)
        impulse[sample_idx] += gain.item()

    tail_start = min(int(0.03 * sample_rate), ir_length - 1)
    tail_length = ir_length - tail_start
    if tail_length > 0:
        tail_noise = torch.randn(tail_length, dtype=torch.float32)
        decay_curve = torch.exp(torch.linspace(0, -6 * (1.0 - 0.15 * room_size), steps=tail_length))
        impulse[tail_start:] += 0.12 * room_size * tail_noise * decay_curve

    impulse = impulse / impulse.abs().sum().clamp_min(1e-6)
    return impulse


@lru_cache(maxsize=None)
def get_reverb_board(room_size):
    if Pedalboard is None or Reverb is None:
        return None

    return Pedalboard(
        [
            Reverb(
                room_size=room_size,
                damping=0.35,
                wet_level=0.28,
                dry_level=0.72,
                width=1.0,
                freeze_mode=0.0,
            )
        ]
    )


def add_reverb(waveform, room_size=0.5, sample_rate=16000, wet_level=0.12):
    room_size = float(max(0.05, min(room_size, 0.95)))
    wet_level = float(max(0.0, min(wet_level, 1.0)))
    dry_level = 1.0 - wet_level

    board = get_reverb_board(room_size)
    if board is not None:
        processed = board(waveform.detach().cpu().unsqueeze(0).numpy(), sample_rate=sample_rate)
        processed = torch.from_numpy(processed).squeeze(0).to(dtype=waveform.dtype, device=waveform.device)
        mixed = dry_level * waveform + wet_level * processed
        return match_rms(waveform, mixed).clamp(-1.0, 1.0)

    impulse = build_room_impulse_response(sample_rate=sample_rate, room_size=room_size)
    impulse = impulse.to(device=waveform.device, dtype=waveform.dtype).flip(0).view(1, 1, -1)
    padded = F.pad(waveform.view(1, 1, -1), (impulse.shape[-1] - 1, 0))
    reverbed = F.conv1d(padded, impulse).view(-1)[: waveform.shape[0]]
    mixed = dry_level * waveform + wet_level * reverbed
    return match_rms(waveform, mixed).clamp(-1.0, 1.0)


def add_reverb_batch(waveforms, room_size=0.5, sample_rate=16000, wet_level=0.12):
    room_size = float(max(0.05, min(room_size, 0.95)))
    wet_level = float(max(0.0, min(wet_level, 1.0)))
    dry_level = 1.0 - wet_level
    impulse = build_room_impulse_response(sample_rate=sample_rate, room_size=room_size)
    impulse = impulse.to(device=waveforms.device, dtype=waveforms.dtype).flip(0).view(1, 1, -1)
    padded = F.pad(waveforms.unsqueeze(1), (impulse.shape[-1] - 1, 0))
    reverbed = F.conv1d(padded, impulse).squeeze(1)
    reverbed = reverbed[:, : waveforms.shape[1]]
    mixed = dry_level * waveforms + wet_level * reverbed
    return match_rms_batch(waveforms, mixed).clamp(-1.0, 1.0)


@lru_cache(maxsize=None)
def get_resampler(orig_sr, new_sr):
    return T.Resample(orig_sr, new_sr)


def reduce_sample_rate(waveform, original_sr=16000, target_sr=4000):
    waveform = waveform.unsqueeze(0)
    downsample = get_resampler(original_sr, target_sr)
    upsample = get_resampler(target_sr, original_sr)
    return upsample(downsample(waveform)).squeeze(0)


def save_audio_sample(waveform, output_path, sample_rate=16000):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    waveform = waveform.detach().cpu().clamp(-1.0, 1.0).unsqueeze(0)
    torchaudio.save(str(output_path), waveform, sample_rate)


def export_preview_samples(test_loader, sample_rate=16000):
    sample_waveform, _ = test_loader.dataset[0]
    preview_dir = Path("results/audio_samples")
    save_audio_sample(sample_waveform, preview_dir / "original.wav", sample_rate)

    previews = {
        "noise_snr_10db.wav": add_noise(sample_waveform, 10),
        "reverb_wet_020.wav": add_reverb(sample_waveform, room_size=0.3, sample_rate=sample_rate, wet_level=0.20),
        "sample_rate_4000hz.wav": reduce_sample_rate(sample_waveform, target_sr=4000),
    }

    for filename, transformed_waveform in previews.items():
        save_audio_sample(transformed_waveform, preview_dir / filename, sample_rate)

    print(f"Saved preview audio files to {preview_dir}")


def evaluate_with_degradation(
    model,
    test_loader,
    device,
    degradation_fn=None,
    batch_degradation_fn=None,
    progress_label=None,
):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        num_batches = len(test_loader)
        for batch_idx, (x, labels) in enumerate(test_loader, start=1):
            if batch_degradation_fn is not None:
                x = batch_degradation_fn(x)
            else:
                x = torch.stack([degradation_fn(sample) for sample in x])
            x = x.to(device)
            labels = labels.to(device)
            output = model(x)
            predicted = output.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            if progress_label is not None and (batch_idx == 1 or batch_idx % 25 == 0 or batch_idx == num_batches):
                print(f"{progress_label} | Batch {batch_idx}/{num_batches}")
    return correct / total


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, label_map = get_dataloaders(batch_size=8, num_workers=4)
    model = AccentClassifier(num_classes=len(label_map)).to(device)
    model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=device))
    export_preview_samples(test_loader)

    # noise experiment
    snr_levels = [30, 25, 20, 15, 10, 5, 0]
    noise_accs = []
    for snr in snr_levels:
        acc = evaluate_with_degradation(
            model,
            test_loader,
            device,
            lambda x, s=snr: add_noise(x, s),
            progress_label=f"SNR {snr}dB",
        )
        noise_accs.append(acc)
        print(f"SNR {snr}dB | Acc: {acc:.4f}")

    # reverb experiment
    fixed_room_size = 0.3
    wet_levels = [0.10, 0.15, 0.20, 0.25]
    reverb_accs = []
    for wet_level in wet_levels:
        acc = evaluate_with_degradation(
            model,
            test_loader,
            device,
            batch_degradation_fn=lambda x, w=wet_level: add_reverb_batch(x, room_size=fixed_room_size, wet_level=w),
            progress_label=f"Reverb wet level {wet_level:.2f}",
        )
        reverb_accs.append(acc)
        print(f"Reverb wet level {wet_level:.2f} | Acc: {acc:.4f}")

    # sample rate experiment
    target_srs = [15000, 14000, 12000, 10000, 8000, 6000, 4000, 3000, 2000, 1000]
    sr_accs = []
    for target_sr in target_srs:
        acc = evaluate_with_degradation(
            model,
            test_loader,
            device,
            lambda x, s=target_sr: reduce_sample_rate(x, target_sr=s),
            progress_label=f"Sample rate {target_sr}Hz",
        )
        sr_accs.append(acc)
        print(f"Sample rate {target_sr}Hz | Acc: {acc:.4f}")

    # plot
    Path("results").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(snr_levels, noise_accs, marker="o")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Gaussian Noise")
    axes[0].invert_xaxis()

    axes[1].plot(wet_levels, reverb_accs, marker="o")
    axes[1].set_xlabel("Wet Level")
    axes[1].set_title(f"Room Reverb (room_size={fixed_room_size})")

    axes[2].plot(target_srs, sr_accs, marker="o")
    axes[2].set_xlabel("Sample Rate (Hz)")
    axes[2].set_title("Sample Rate Reduction")
    axes[2].invert_xaxis()

    plt.suptitle("Accent Classifier Robustness to Audio Degradation")
    plt.tight_layout()
    plt.savefig("results/noise_experiment.png", dpi=150)
    print("Saved to results/noise_experiment.png")
