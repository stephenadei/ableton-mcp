import librosa
import numpy as np
import logging
import os

logger = logging.getLogger("AbletonMCPAudio")

def analyze_audio_content(file_path):
    """
    Analyze an audio file to extract musical features.
    Returns a dictionary of features that an LLM can interpret.
    """
    try:
        if not os.path.exists(file_path):
            return {"error": f"File not found: {file_path}"}

        # Load audio (only first 30 seconds to be fast)
        y, sr = librosa.load(file_path, duration=30.0)
        
        # 1. Estimate Tempo
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        
        # 2. Spectral Centroid (Brightness)
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        avg_brightness = np.mean(cent)
        
        # 3. RMS Energy (Loudness)
        rms = librosa.feature.rms(y=y)
        avg_loudness = np.mean(rms)
        
        # 4. Zero Crossing Rate (Noisiness/Percussiveness)
        zcr = librosa.feature.zero_crossing_rate(y)
        avg_zcr = np.mean(zcr)

        # Heuristic Description
        description = []
        if avg_brightness < 1000:
            description.append("Dark/Bass-heavy")
        elif avg_brightness > 3000:
            description.append("Bright/Treble-heavy")
            
        if avg_zcr > 0.1:
            description.append("Noisy/Percussive")
        else:
            description.append("Tonal/Melodic")

        return {
            "tempo": float(tempo),
            "brightness_hz": float(avg_brightness),
            "loudness_rms": float(avg_loudness),
            "noisiness_index": float(avg_zcr),
            "suggested_tags": description,
            "duration": librosa.get_duration(y=y, sr=sr)
        }
    except Exception as e:
        logger.error(f"Error analyzing audio: {str(e)}")
        return {"error": str(e)}

def detect_silence(file_path, threshold_db=-60, min_silence_duration=0.5):
    """
    Detect silent intervals in an audio file.
    Returns list of (start, end) tuples in seconds.
    """
    try:
        y, sr = librosa.load(file_path)
        # Split returns non-silent intervals, so we invert logic or use the result to trim
        non_silent_intervals = librosa.effects.split(y, top_db=-threshold_db)
        
        # Convert samples to seconds
        intervals_sec = librosa.samples_to_time(non_silent_intervals, sr=sr)
        
        return intervals_sec.tolist()
    except Exception as e:
        return {"error": str(e)}
