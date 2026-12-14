import numpy as np

def lpc(speech, frame_length, frame_skip, order):
    '''
    Perform linear predictive analysis of input speech.
    
    @param:
    speech (duration) - input speech waveform
    frame_length (scalar) - frame length, in samples
    frame_skip (scalar) - frame skip, in samples
    order (scalar) - number of LPC coefficients to compute
    
    @returns:
    A (nframes,order+1) - linear predictive coefficients from each frames
    excitation (nframes,frame_length) - linear prediction excitation frames
      (only the last frame_skip samples in each frame need to be valid)
    '''
    speech = np.asarray(speech, dtype=float)
    nframes = int((len(speech) - frame_length) / frame_skip)
    starts = np.arange(nframes) * frame_skip
    frames = np.stack([speech[s:s + frame_length] for s in starts])
    A = np.stack([_lpc_coefficients(frame, order) for frame in frames])
    excitation = np.stack([np.convolve(frame, a)[:len(frame)] for a, frame in zip(A, frames)])
    return A, excitation

def _lpc_coefficients(frame, order):
    frame = np.asarray(frame, dtype=float)
    autocorrelation = np.correlate(frame, frame, mode='full')[len(frame) - 1:len(frame) + order]
    coefficients = np.zeros(order + 1)
    coefficients[0] = 1.0
    error = autocorrelation[0] + 1e-12
    for i in range(1, order + 1):
        reflection = -(autocorrelation[i] + np.dot(coefficients[1:i], autocorrelation[i - 1:0:-1])) / error
        previous = coefficients.copy()
        coefficients[i] = reflection
        if i > 1:
            coefficients[1:i] = previous[1:i] + reflection * previous[i - 1:0:-1]
        error *= max(1e-12, 1 - reflection ** 2)
    return coefficients

def synthesize(e, A, frame_skip):
    '''
    Synthesize speech from LPC residual and coefficients.
    
    @param:
    e (duration) - excitation signal
    A (nframes,order+1) - linear predictive coefficients from each frames
    frame_skip (1) - frame skip, in samples
    
    @returns:
    synthesis (duration) - synthetic speech waveform
    '''
    e = np.asarray(e, dtype=float)
    synthesis = np.zeros(len(e), dtype=float)
    order = A.shape[1] - 1
    for n in range(len(e)):
        frame = min(n // frame_skip, len(A) - 1)
        prediction = sum(A[frame, k] * synthesis[n - k] for k in range(1, min(order, n) + 1))
        synthesis[n] = e[n] - prediction
    return synthesis

def robot_voice(excitation, T0, frame_skip):
    '''
    Calculate the gain for each excitation frame, then create the excitation for a robot voice.
    
    @param:
    excitation (nframes,frame_length) - linear prediction excitation frames
    T0 (scalar) - pitch period, in samples
    frame_skip (scalar) - frame skip, in samples
    
    @returns:
    gain (nframes) - gain for each frame
    e_robot (nframes*frame_skip) - excitation for the robot voice
    '''
    excitation = np.asarray(excitation)
    nframes = excitation.shape[0]
    gain = np.sqrt(np.mean(excitation ** 2, axis=1))
    e_robot = np.zeros(nframes * frame_skip)
    if T0 > 0:
        e_robot[::T0] = np.repeat(gain, frame_skip)[:len(e_robot)][::T0]
    return gain, e_robot

