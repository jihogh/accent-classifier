import torchaudio
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

def preprocess_audio(
    raw_dir="data/raw/recordings",
    out_dir="data/processed",
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # loop over every .mp3
    raw_dir = Path(raw_dir)
    files = list(raw_dir.glob("*.mp3"))

    for file in files:
        out_path = Path(out_dir) / (file.stem + ".wav")
        if out_path.exists():
            continue

        waveform, sample_rate = torchaudio.load(file, backend="soundfile")
        # we average from stereo to mono, no useful info in stereo
        waveform = waveform.mean(dim=0, keepdim=True)
        # resample to 16000 for wav2vec2
        if sample_rate != 16000:
            resampler = T.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)

        torchaudio.save(str(out_path), waveform, 16000)

def load_metadata(
    csv_path="data/raw/speakers_all.csv",
    audio_dir="data/processed",
    target_col="native_language",
    top_k=10,
):
    df = pd.read_csv(csv_path)
    df["filepath"] = df["filename"].apply(lambda fn: str(Path(audio_dir) / (fn.strip() + ".wav")))
    top_classes = df[target_col].value_counts().head(top_k).index
    df = df[df[target_col].isin(top_classes)]

    label_map = {name: idx for idx, name in enumerate(sorted(top_classes))}
    df["label"] = df[target_col].map(label_map)

    return df, label_map

def split_dataframe(df, val_size=0.1, test_size=0.1):
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=42,
    )

    relative_val_size = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df["label"],
        random_state=42,
    )

    return train_df, val_df, test_df

class AccentDataset(Dataset):
    def __init__(self, df, max_duration=10.0, sample_rate=16000):
        self.df = df
        self.max_duration = max_duration
        self.sample_rate = sample_rate
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform, sr = torchaudio.load(row["filepath"], backend="soundfile")
        
        waveform = waveform.squeeze(0)
        
        max_samples = int(self.max_duration * self.sample_rate)
        
        if waveform.shape[0] > max_samples:
            waveform = waveform[:max_samples]
        elif waveform.shape[0] < max_samples:
            pad_length = max_samples - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, pad_length))
    
        return waveform.float(), int(row["label"])

def get_dataloaders(
    metadata_csv="data/raw/speakers_all.csv",
    audio_dir="data/processed",
    target_col="native_language",
    top_k=10,
    max_duration=10.0,
    batch_size=8,
    num_workers=4,
):
    # step 1: load and clean metadata
    df, label_map = load_metadata(metadata_csv, audio_dir, target_col, top_k)
    
    # step 2: split into train/val/test
    train_df, val_df, test_df = split_dataframe(df)
    
    # step 3: wrap in AccentDataset
    train_dataset = AccentDataset(train_df, max_duration=max_duration)
    val_dataset   = AccentDataset(val_df,   max_duration=max_duration)
    test_dataset  = AccentDataset(test_df,  max_duration=max_duration)
    
    # step 4: wrap in DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader, label_map

if __name__ == "__main__":
    train_loader, val_loader, test_loader, label_map = get_dataloaders(num_workers=0)
    print(f"Label map: {label_map}")
    waveforms, labels = next(iter(train_loader))
    print(f"Batch shape: {waveforms.shape}")
    print(f"Labels: {labels}")