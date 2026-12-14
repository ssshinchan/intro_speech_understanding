import gtts, speech_recognition, librosa, soundfile

def synthesize(text, lang, filename):
    '''
    Use gtts.gTTS(text=text, lang=lang) to synthesize speech, then write it to filename.
    
    @params:
    text (str) - the text you want to synthesize
    lang (str) - the language in which you want to synthesize it
    filename (str) - the filename in which it should be saved
    '''
    gtts.gTTS(text=text, lang=lang).save(filename)

def make_a_corpus(texts, languages, filenames):
    '''
    Create many speech files, and check their content using SpeechRecognition.
    The output files should be created as MP3, then converted to WAV, then recognized.

    @param:
    texts - a list of the texts you want to synthesize
    languages - a list of their languages
    filenames - a list of their root filenames, without the ".mp3" ending

    @return:
    recognized_texts - list of the strings that were recognized from each file
    '''
    recognized_texts = []
    recognizer = speech_recognition.Recognizer()
    for text, language, filename in zip(texts, languages, filenames):
        mp3_filename = filename if filename.lower().endswith('.mp3') else filename + '.mp3'
        wav_filename = filename[:-4] + '.wav' if filename.lower().endswith('.mp3') else filename + '.wav'
        synthesize(text, language, mp3_filename)
        waveform, sample_rate = librosa.load(mp3_filename, sr=None, mono=True)
        soundfile.write(wav_filename, waveform, sample_rate)
        with speech_recognition.AudioFile(wav_filename) as source:
            audio = recognizer.record(source)
        try:
            recognized_texts.append(recognizer.recognize_google(audio, language=language))
        except speech_recognition.UnknownValueError:
            recognized_texts.append('')
    return recognized_texts
        
