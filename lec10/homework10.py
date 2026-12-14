import numpy as np
import torch, torch.nn
def waveform_to_frames(waveform, frame_length, step):
    starts = np.arange(0, len(waveform) - frame_length + 1, step, dtype=int)
    return np.stack([waveform[i:i + frame_length] for i in starts])

def frames_to_mstft(frames):
    return np.abs(np.fft.fft(frames, axis=1))

def get_features(waveform, Fs):
    '''
    Get features from a waveform.
    @params:
    waveform (numpy array) - the waveform
    Fs (scalar) - sampling frequency.

    @return:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step,
        then keep only the low-frequency half (the non-aliased half).
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    
    '''
    waveform = np.asarray(waveform, dtype=float)
    emphasized = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])
    frame_length = max(2, int(round(0.004 * Fs)))
    step = max(1, int(round(0.002 * Fs)))
    frames = waveform_to_frames(emphasized, frame_length, step)
    features = np.log(np.maximum(frames_to_mstft(frames)[:, :frame_length // 2], 1e-10))
    frame_centers = np.arange(len(features)) * step + frame_length // 2
    labels = np.zeros(len(features), dtype=np.int64)
    vad_length, vad_step = int(round(0.025 * Fs)), int(round(0.01 * Fs))
    vad_frames = waveform_to_frames(waveform, vad_length, vad_step)
    energy = np.mean(vad_frames ** 2, axis=1)
    active = energy > 0.1 * np.max(energy)
    indices = np.flatnonzero(active)
    groups = np.split(indices, np.where(np.diff(indices) > 3)[0] + 1) if len(indices) else []
    groups = [group for group in groups if len(group)]
    for label, group in enumerate(groups[:5], start=1):
        start, end = group[0] * vad_step, group[-1] * vad_step + vad_length
        labels[(frame_centers >= start) & (frame_centers < end)] = label
    return features, labels

def train_neuralnet(features, labels, iterations):
    '''
    @param:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step.
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    iterations (scalar) - number of iterations of training

    @return:
    model - a neural net model created in pytorch, and trained using the provided data
    lossvalues (numpy array, length=iterations) - the loss value achieved on each iteration of training

    The model should be Sequential(LayerNorm, Linear), 
    input dimension = NFEATS = number of columns in "features",
    output dimension = 1 + max(labels)

    The lossvalues should be computed using a CrossEntropy loss.
    '''
    X = torch.as_tensor(np.asarray(features), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    model = torch.nn.Sequential(torch.nn.LayerNorm(X.shape[1]),
                                torch.nn.Linear(X.shape[1], int(y.max()) + 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    criterion = torch.nn.CrossEntropyLoss()
    losses = np.empty(int(iterations), dtype=float)
    model.train()
    for i in range(int(iterations)):
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        losses[i] = loss.item()
    return model, losses

def test_neuralnet(model, features):
    '''
    @param:
    model - a neural net model created in pytorch, and trained
    features (NFRAMES, NFEATS) - numpy array
    @return:
    probabilities (NFRAMES, NLABELS) - model output, transformed by softmax, detach().numpy().
    '''
    model.eval()
    with torch.no_grad():
        X = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        return torch.softmax(model(X), dim=1).detach().cpu().numpy()

