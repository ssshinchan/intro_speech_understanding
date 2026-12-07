import numpy as np

def waveform_to_frames(waveform, frame_length, step):
    starts = np.arange(0, len(waveform) - frame_length + 1, step, dtype=int)
    return np.stack([waveform[i:i + frame_length] for i in starts])

def frames_to_mstft(frames):
    return np.abs(np.fft.fft(frames, axis=1))

def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate the energy in frames that have 25ms frame length and 10ms frame step.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    Fs (scalar) - sampling rate
    
    @returns:
    segments (list of arrays) - list of the waveform segments where energy is 
       greater than 10% of maximum energy
    '''
    waveform = np.asarray(waveform)
    frame_length = int(round(0.025 * Fs))
    step = int(round(0.01 * Fs))
    if len(waveform) < frame_length:
        return []
    frames = waveform_to_frames(waveform, frame_length, step)
    energy = np.mean(frames ** 2, axis=1)
    active = energy > 0.1 * np.max(energy)
    indices = np.flatnonzero(active)
    if not len(indices):
        return []
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    # Join brief gaps (up to 30 ms) commonly caused by consonant closures.
    merged = []
    for group in groups:
        if merged and group[0] - merged[-1][-1] <= 3:
            merged[-1] = np.concatenate((merged[-1], group))
        else:
            merged.append(group)
    segments = []
    for group in merged:
        start = int(group[0] * step)
        end = min(len(waveform), int(group[-1] * step + frame_length))
        segments.append(waveform[start:end])
    return segments

def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment:
    Pre-emphasize each segment, then calculate its spectrogram with 4ms frame length and 2ms step,
    then keep only the low-frequency half of each spectrum, then average the low-frequency spectra
    to make the model.
    
    @params:
    segments (list of arrays) - waveform segments that contain speech
    Fs (scalar) - sampling rate
    
    @returns:
    models (list of arrays) - average log spectra of pre-emphasized waveform segments
    '''
    models = []
    frame_length = max(2, int(round(0.004 * Fs)))
    step = max(1, int(round(0.002 * Fs)))
    for segment in segments:
        emphasized = np.append(segment[0], segment[1:] - 0.97 * segment[:-1])
        frames = waveform_to_frames(emphasized, frame_length, step)
        spectra = frames_to_mstft(frames)[:, :frame_length // 2]
        log_spectra = 20 * np.log10(np.maximum(1e-10, spectra))
        models.append(np.mean(log_spectra, axis=0))
    return models

def recognize_speech(testspeech, Fs, models, labels):
    '''
    Chop the testspeech into segments using VAD, convert it to models using segments_to_models,
    then compare each test segment to each model using cosine similarity,
    and output the label of the most similar model to each test segment.
    
    @params:
    testspeech (array) - test waveform
    Fs (scalar) - sampling rate
    models (list of Y arrays) - list of model spectra
    labels (list of Y strings) - one label for each model
    
    @returns:
    sims (Y-by-K array) - cosine similarity of each model to each test segment
    test_outputs (list of strings) - recognized label of each test segment
    '''
    test_models = segments_to_models(VAD(testspeech, Fs), Fs)
    model_matrix = np.asarray(models, dtype=float)
    test_matrix = np.asarray(test_models, dtype=float)
    numerator = model_matrix @ test_matrix.T
    denominator = (np.linalg.norm(model_matrix, axis=1)[:, None]
                   * np.linalg.norm(test_matrix, axis=1)[None, :])
    sims = numerator / np.maximum(denominator, np.finfo(float).eps)
    outputs = [labels[i] for i in np.argmax(sims, axis=0)]
    return sims, outputs


