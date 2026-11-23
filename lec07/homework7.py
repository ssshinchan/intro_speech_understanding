import numpy as np

def major_chord(f, Fs):
    '''
    Generate a one-half-second major chord, based at frequency f, with sampling frequency Fs.

    @param:
    f (scalar): frequency of the root tone, in Hertz
    Fs (scalar): sampling frequency, in samples/second

    @return:
    x (array): a one-half-second waveform containing the chord
    
    A major chord is three notes, played at the same time:
    (1) The root tone (f)
    (2) A major third, i.e., four semitones above f
    (3) A major fifth, i.e., seven semitones above f
    '''
    n = np.arange(int(0.5 * Fs))
    return sum(np.cos(2 * np.pi * f * 2 ** (semitones / 12) * n / Fs)
               for semitones in (0, 4, 7))

def dft_matrix(N):
    '''
    Create a DFT transform matrix, W, of size N.
    
    @param:
    N (scalar): number of columns in the transform matrix
    
    @result:
    W (NxN array): a matrix of dtype='complex' whose (k,n)^th element is:
           W[k,n] = cos(2*np.pi*k*n/N) - j*sin(2*np.pi*k*n/N)
    '''
    k = np.arange(N)[:, None]
    n = np.arange(N)[None, :]
    return np.exp(-2j * np.pi * k * n / N).astype(complex)

def spectral_analysis(x, Fs):
    '''
    Find the three loudest frequencies in x.

    @param:
    x (array): the waveform
    Fs (scalar): sampling frequency (samples/second)

    @return:
    f1, f2, f3: The three loudest frequencies (in Hertz)
      These should be sorted so f1 < f2 < f3.
    '''
    x = np.asarray(x)
    spectrum = np.abs(np.fft.rfft(x))
    frequencies = np.fft.rfftfreq(len(x), d=1 / Fs)
    # Ignore DC and select local peaks, which are the component tones.
    peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) &
                           (spectrum[1:-1] >= spectrum[2:])) + 1
    if len(peaks) < 3:
        peaks = np.argsort(spectrum[1:])[-3:] + 1
    strongest = peaks[np.argsort(spectrum[peaks])[-3:]]
    return tuple(sorted(frequencies[strongest]))
