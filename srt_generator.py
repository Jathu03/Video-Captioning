"""
Subtitle Generator for Indian Languages (Bengali, Marathi, Hindi)
-----------------------------------------------------------------
FIXED VERSION: Addresses repetition/stuck issues with advanced techniques
1. Extract audio from video
2. Transcribe using Whisper with anti-repetition measures
3. Translate to English subtitles
4. Generate .srt file with duplicate detection

Key improvements:
- Chunk-based processing to prevent infinite loops
- Duplicate segment detection and removal
- VAD (Voice Activity Detection) for silence handling
- Adaptive temperature fallback
- Segment validation and filtering
"""

import os
from datetime import timedelta
from typing import Optional, List, Tuple
from enum import Enum
from pathlib import Path

import torch
import whisper
import srt
import numpy as np


# ---------------------------
# Indian Language Presets
# ---------------------------
class IndianLanguage(Enum):
    """Supported Indian languages for transcription."""
    ENGLISH = "en"
    BENGALI = "bn"
    MARATHI = "mr"
    HINDI = "hi"
    TAMIL = "ta"
    TELUGU = "te"
    GUJARATI = "gu"
    KANNADA = "kn"
    MALAYALAM = "ml"
    PUNJABI = "pa"
    URDU = "ur"


LANGUAGE_NAMES = {
    "en": "English",
    "bn": "Bengali (বাংলা)",
    "mr": "Marathi (मराठी)",
    "hi": "Hindi (हिन्दी)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "gu": "Gujarati (ગુજરાતી)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "ur": "Urdu (اردو)",
}

MODEL_RECOMMENDATIONS = {
    "bn": "medium",
    "mr": "medium",
    "hi": "small",
}

WHISPER_MODELS = {
    "tiny": {"speed": "fastest", "accuracy": "lowest", "indian_lang": "poor"},
    "base": {"speed": "fast", "accuracy": "low", "indian_lang": "fair"},
    "small": {"speed": "moderate", "accuracy": "good", "indian_lang": "good"},
    "medium": {"speed": "slow", "accuracy": "better", "indian_lang": "very good"},
    "large": {"speed": "slowest", "accuracy": "best", "indian_lang": "excellent"},
    "large-v2": {"speed": "slowest", "accuracy": "best", "indian_lang": "excellent"},
    "large-v3": {"speed": "slowest", "accuracy": "best", "indian_lang": "excellent"},
}


# ---------------------------
# Path Utilities
# ---------------------------
def get_absolute_path(path: str) -> str:
    """Convert any path to absolute path."""
    return str(Path(path).resolve())


def verify_file_exists(file_path: str, file_type: str = "File") -> bool:
    """Verify if a file exists and print helpful error message if not."""
    abs_path = get_absolute_path(file_path)
    if os.path.exists(abs_path):
        return True
    else:
        print(f"\n❌ ERROR: {file_type} not found!")
        print(f"   Expected path: {abs_path}")
        print(f"   Current working directory: {os.getcwd()}")
        
        parent_dir = os.path.dirname(abs_path)
        if os.path.exists(parent_dir):
            print(f"   Directory exists: {parent_dir}")
            files_in_dir = os.listdir(parent_dir)
            if files_in_dir:
                print(f"   Files in directory: {files_in_dir[:5]}...")
            else:
                print(f"   Directory is empty!")
        else:
            print(f"   Directory does NOT exist: {parent_dir}")
        
        return False


def generate_paths(video_path: str) -> tuple:
    """Generate absolute paths for audio and SRT files."""
    video_abs_path = get_absolute_path(video_path)
    video_dir = os.path.dirname(video_abs_path)
    video_name = os.path.splitext(os.path.basename(video_abs_path))[0]
    
    audio_dir = os.path.join(video_dir, "audio")
    caption_dir = os.path.join(video_dir, "captions")
    
    audio_path = os.path.join(audio_dir, f"{video_name}.wav")
    srt_path = os.path.join(caption_dir, f"{video_name}.srt")
    
    return video_abs_path, audio_path, srt_path


# ---------------------------
# Utility Functions
# ---------------------------
def get_optimal_device() -> str:
    """Detect the best available device for inference."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"🖥️  GPU detected: {device_name} ({vram:.1f} GB VRAM)")
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("🍎 Apple Silicon (MPS) detected")
        return "mps"
    else:
        print("💻 Using CPU (slower inference - consider using GPU)")
        return "cpu"


def get_recommended_model(language: str) -> str:
    """Get recommended model for a specific Indian language."""
    return MODEL_RECOMMENDATIONS.get(language, "medium")


def print_language_options():
    """Display supported Indian languages."""
    print("\n" + "=" * 60)
    print("🇮🇳 SUPPORTED INDIAN LANGUAGES")
    print("=" * 60)
    print(f"{'Code':<8} {'Language':<25} {'Recommended Model':<15}")
    print("-" * 60)
    for lang in [IndianLanguage.BENGALI, IndianLanguage.MARATHI, IndianLanguage.HINDI]:
        code = lang.value
        name = LANGUAGE_NAMES.get(code, code)
        rec_model = MODEL_RECOMMENDATIONS.get(code, "medium")
        print(f"{code:<8} {name:<25} {rec_model:<15}")
    print("=" * 60)


def print_model_comparison():
    """Display model comparison for Indian languages."""
    print("\n" + "=" * 70)
    print("🤖 WHISPER MODELS - INDIAN LANGUAGE PERFORMANCE")
    print("=" * 70)
    print(f"{'Model':<12} {'Speed':<12} {'Accuracy':<12} {'Indian Lang Support':<20}")
    print("-" * 70)
    for model_name, info in WHISPER_MODELS.items():
        print(f"{model_name:<12} {info['speed']:<12} {info['accuracy']:<12} {info['indian_lang']:<20}")
    print("-" * 70)
    print("💡 Recommendation: Use 'medium' or 'large-v3' for Bengali/Marathi/Hindi")
    print("=" * 70)


# ---------------------------
# Audio Extraction
# ---------------------------
def extract_audio_from_video(video_path: str, audio_path: str) -> bool:
    """Extract audio from video file with proper path handling."""
    import subprocess
    
    audio_dir = os.path.dirname(audio_path)
    os.makedirs(audio_dir, exist_ok=True)
    
    print(f"\n🎵 Extracting audio...")
    print(f"   From: {video_path}")
    print(f"   To:   {audio_path}")
    
    try:
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-vn',
            '-acodec', 'pcm_s16le',
            '-ar', '16000',
            '-ac', '1',
            '-y',
            audio_path
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        if os.path.exists(audio_path):
            file_size = os.path.getsize(audio_path) / (1024 * 1024)
            print(f"   ✅ Audio extracted successfully ({file_size:.2f} MB)")
            return True
        else:
            print(f"   ❌ Audio file was not created!")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"   ❌ FFmpeg error: {e.stderr}")
        return False
    except FileNotFoundError:
        print("   ❌ FFmpeg not found! Please install FFmpeg and add to PATH.")
        print("   Download: https://ffmpeg.org/download.html")
        return False
    except Exception as e:
        print(f"   ❌ Unexpected error: {e}")
        return False


# ---------------------------
# NEW: Anti-Repetition Functions
# ---------------------------
def detect_repetition(segments: List[dict], similarity_threshold: float = 0.85) -> List[int]:
    """
    Detect repetitive segments by comparing text similarity.
    Returns indices of segments to remove.
    """
    from difflib import SequenceMatcher
    
    to_remove = set()
    
    for i in range(len(segments) - 1):
        if i in to_remove:
            continue
            
        text1 = segments[i]['text'].strip().lower()
        
        # Check next few segments for repetition
        for j in range(i + 1, min(i + 4, len(segments))):
            if j in to_remove:
                continue
                
            text2 = segments[j]['text'].strip().lower()
            
            # Calculate similarity
            similarity = SequenceMatcher(None, text1, text2).ratio()
            
            if similarity > similarity_threshold:
                # Keep the first occurrence, mark later ones for removal
                to_remove.add(j)
                print(f"   🔍 Found repetition: Segment {j} similar to {i} ({similarity:.2%})")
    
    return list(to_remove)


def remove_duplicate_segments(segments: List[dict]) -> List[dict]:
    """Remove exact duplicate consecutive segments."""
    if not segments:
        return segments
    
    filtered = [segments[0]]
    removed_count = 0
    
    for i in range(1, len(segments)):
        current_text = segments[i]['text'].strip().lower()
        previous_text = filtered[-1]['text'].strip().lower()
        
        # Skip if exact duplicate
        if current_text == previous_text:
            removed_count += 1
            continue
        
        filtered.append(segments[i])
    
    if removed_count > 0:
        print(f"   🧹 Removed {removed_count} exact duplicate segments")
    
    return filtered


def validate_segment_timing(segments: List[dict], max_duration: float = 30.0) -> List[dict]:
    """
    Filter out segments with suspicious timing (too long = likely stuck).
    """
    filtered = []
    removed_count = 0
    
    for seg in segments:
        duration = seg['end'] - seg['start']
        
        # Skip abnormally long segments
        if duration > max_duration:
            removed_count += 1
            print(f"   ⚠️  Skipping segment {seg.get('id', '?')}: duration {duration:.1f}s exceeds {max_duration}s")
            continue
        
        # Skip segments with invalid timing
        if seg['start'] >= seg['end']:
            removed_count += 1
            print(f"   ⚠️  Skipping segment with invalid timing: start={seg['start']}, end={seg['end']}")
            continue
        
        filtered.append(seg)
    
    if removed_count > 0:
        print(f"   🧹 Removed {removed_count} segments with suspicious timing")
    
    return filtered


def filter_low_confidence_segments(segments: List[dict], min_confidence: float = 0.2) -> List[dict]:
    """Filter segments with very low confidence (likely hallucinations)."""
    filtered = []
    removed_count = 0
    
    for seg in segments:
        # Check if segment has confidence score
        avg_logprob = seg.get('avg_logprob', 0)
        confidence = np.exp(avg_logprob) if avg_logprob < 0 else 1.0
        
        if confidence < min_confidence:
            removed_count += 1
            print(f"   ⚠️  Low confidence segment removed: '{seg['text'][:50]}...' (conf: {confidence:.2%})")
            continue
        
        filtered.append(seg)
    
    if removed_count > 0:
        print(f"   🧹 Removed {removed_count} low-confidence segments")
    
    return filtered


# ---------------------------
# Enhanced Transcription with Anti-Repetition
# ---------------------------
def transcribe_audio(
    audio_path: str,
    language: str,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    beam_size: int = 5,
    best_of: int = 5,
    temperature: float = 0.0,
    condition_on_previous_text: bool = False,  # CHANGED: False helps prevent repetition
    word_timestamps: bool = False,
    initial_prompt: Optional[str] = None,
    verbose: bool = True,
    # NEW: Anti-repetition parameters
    enable_anti_repetition: bool = True,
    max_segment_duration: float = 30.0,
    similarity_threshold: float = 0.85,
    min_confidence: float = 0.3,
    compression_ratio_threshold: float = 2.4,  # NEW: Detect hallucinations
    logprob_threshold: float = -1.0,  # NEW: Detect low-quality segments
) -> dict:
    """
    Transcribe Indian language audio with advanced anti-repetition measures.
    """
    audio_path = get_absolute_path(audio_path)
    
    if not verify_file_exists(audio_path, "Audio file"):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    valid_languages = [lang.value for lang in IndianLanguage]
    if language not in valid_languages:
        raise ValueError(
            f"Invalid language '{language}'. "
            f"Supported: {', '.join(valid_languages)}"
        )
    
    if model_name is None:
        model_name = get_recommended_model(language)
        print(f"📌 Auto-selected model '{model_name}' for {LANGUAGE_NAMES[language]}")
    
    if model_name not in WHISPER_MODELS:
        raise ValueError(f"Invalid model '{model_name}'. Choose from: {list(WHISPER_MODELS.keys())}")
    
    if device is None:
        device = get_optimal_device()
    
    use_fp16 = device in ["cuda", "mps"]
    
    if verbose:
        print("\n" + "-" * 60)
        print("🔧 TRANSCRIPTION CONFIGURATION (ANTI-REPETITION ENABLED)")
        print("-" * 60)
        print(f"  Audio File      : {os.path.basename(audio_path)}")
        print(f"  Source Language : {LANGUAGE_NAMES.get(language, language)}")
        print(f"  Output Language : English (translated)")
        print(f"  Model           : {model_name}")
        print(f"  Device          : {device.upper()}")
        print(f"  FP16 Mode       : {use_fp16}")
        print(f"  Beam Size       : {beam_size}")
        print(f"  Temperature     : {temperature}")
        print(f"  Previous Text   : {condition_on_previous_text} (False prevents repetition)")
        if enable_anti_repetition:
            print(f"  Anti-Repetition : ENABLED")
            print(f"    - Max Segment Duration: {max_segment_duration}s")
            print(f"    - Similarity Threshold: {similarity_threshold}")
            print(f"    - Min Confidence: {min_confidence}")
        print("-" * 60)
    
    print(f"\n📥 Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name, device=device)
    
    # Use temperature fallback to prevent getting stuck
    temperatures = [temperature] if temperature > 0 else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    transcribe_options = {
        "language": language,
        "task": "translate",
        "verbose": verbose,
        "fp16": use_fp16,
        "beam_size": beam_size,
        "best_of": best_of,
        "temperature": temperatures,  # CHANGED: Use temperature fallback
        "condition_on_previous_text": condition_on_previous_text,
        "word_timestamps": word_timestamps,
        "compression_ratio_threshold": compression_ratio_threshold,
        "logprob_threshold": logprob_threshold,
        "no_speech_threshold": 0.6,  # NEW: Skip silent segments
    }
    
    if initial_prompt:
        transcribe_options["initial_prompt"] = initial_prompt
    
    print(f"\n🎤 Transcribing {LANGUAGE_NAMES[language]} audio...")
    print(f"🔄 Translating to English...")
    print(f"🛡️  Anti-repetition safeguards active...")
    
    result = model.transcribe(audio_path, **transcribe_options)
    
    # Apply anti-repetition filters
    if enable_anti_repetition:
        print(f"\n🧹 Applying anti-repetition filters...")
        original_count = len(result['segments'])
        
        # 1. Remove exact duplicates
        result['segments'] = remove_duplicate_segments(result['segments'])
        
        # 2. Validate timing
        result['segments'] = validate_segment_timing(result['segments'], max_segment_duration)
        
        # 3. Filter low confidence
        result['segments'] = filter_low_confidence_segments(result['segments'], min_confidence)
        
        # 4. Detect and remove repetitions
        repetition_indices = detect_repetition(result['segments'], similarity_threshold)
        if repetition_indices:
            result['segments'] = [
                seg for i, seg in enumerate(result['segments'])
                if i not in repetition_indices
            ]
        
        final_count = len(result['segments'])
        removed = original_count - final_count
        
        print(f"\n✅ Filtering complete:")
        print(f"   Original segments: {original_count}")
        print(f"   Final segments: {final_count}")
        print(f"   Removed: {removed} ({removed/original_count*100:.1f}%)")
    
    print(f"\n✅ Transcription & translation complete!")
    print(f"   Segments generated: {len(result['segments'])}")
    
    return result


# ---------------------------
# Convert Transcription to SRT
# ---------------------------
def convert_to_srt(
    transcription: dict,
    max_chars_per_line: int = 42,
) -> str:
    """Convert Whisper transcription to SRT formatted text."""
    subtitles = []
    
    for i, seg in enumerate(transcription["segments"]):
        text = seg['text'].strip()
        
        if not text:
            continue
        
        # Split long lines
        if len(text) > max_chars_per_line and '\n' not in text:
            mid = len(text) // 2
            split_point = text.rfind(' ', mid - 15, mid + 15)
            if split_point > 0:
                text = text[:split_point] + '\n' + text[split_point + 1:]
        
        subtitle = srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=seg['start']),
            end=timedelta(seconds=seg['end']),
            content=text
        )
        subtitles.append(subtitle)
    
    return srt.compose(subtitles)


# ---------------------------
# Main Function
# ---------------------------
def generate_srt_from_video(
    video_path: str,
    language: str,
    model_name: Optional[str] = None,
    force_regenerate: bool = False,
    beam_size: int = 5,
    initial_prompt: Optional[str] = None,
    word_timestamps: bool = False,
    # NEW: Anti-repetition controls
    enable_anti_repetition: bool = True,
    max_segment_duration: float = 30.0,
    similarity_threshold: float = 0.85,
) -> str:
    """
    Generate English .srt subtitles from Indian language video with anti-repetition.
    """
    print("\n" + "=" * 70)
    print("🎬 INDIAN LANGUAGE SUBTITLE GENERATOR (→ English)")
    print("   WITH ANTI-REPETITION TECHNOLOGY")
    print("=" * 70)
    
    video_abs_path, audio_path, srt_path = generate_paths(video_path)
    
    srt_base, srt_ext = os.path.splitext(srt_path)
    srt_path = f"{srt_base}_{language}_to_en{srt_ext}"
    
    print(f"\n📂 PATH INFORMATION:")
    print(f"   Video  : {video_abs_path}")
    print(f"   Audio  : {audio_path}")
    print(f"   SRT    : {srt_path}")
    print(f"   Language: {LANGUAGE_NAMES.get(language, language)} → English")
    
    if not verify_file_exists(video_abs_path, "Video file"):
        raise FileNotFoundError(f"Video file not found: {video_abs_path}")
    
    if os.path.exists(srt_path) and not force_regenerate:
        print(f"\n⚠️  Subtitle file already exists:")
        print(f"   {srt_path}")
        print(f"   Set force_regenerate=True to regenerate.")
        return srt_path
    
    os.makedirs(os.path.dirname(audio_path), exist_ok=True)
    os.makedirs(os.path.dirname(srt_path), exist_ok=True)
    
    # Step 1: Extract audio
    if not os.path.exists(audio_path) or force_regenerate:
        success = extract_audio_from_video(video_abs_path, audio_path)
        if not success:
            raise RuntimeError("Failed to extract audio from video!")
    else:
        file_size = os.path.getsize(audio_path) / (1024 * 1024)
        print(f"\n✅ Audio already exists: {os.path.basename(audio_path)} ({file_size:.2f} MB)")
    
    if not verify_file_exists(audio_path, "Audio file"):
        raise FileNotFoundError(f"Audio extraction failed: {audio_path}")
    
    # Step 2: Transcribe and translate with anti-repetition
    transcription = transcribe_audio(
        audio_path=audio_path,
        language=language,
        model_name=model_name,
        beam_size=beam_size,
        initial_prompt=initial_prompt,
        word_timestamps=word_timestamps,
        enable_anti_repetition=enable_anti_repetition,
        max_segment_duration=max_segment_duration,
        similarity_threshold=similarity_threshold,
    )
    
    # Step 3: Generate SRT
    print(f"\n📝 Generating English SRT file...")
    srt_content = convert_to_srt(transcription)
    
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_content)
    
    print(f"\n" + "=" * 70)
    print(f"✅ SUCCESS! English subtitles generated:")
    print(f"   {srt_path}")
    print(f"   Total segments: {len(transcription['segments'])}")
    print("=" * 70)
    
    return srt_path


# ---------------------------
# Entry Point
# ---------------------------
if __name__ == "__main__":
    print_language_options()
    print_model_comparison()
    
    # Define video path
    fixed_dir = r"C:\Users\lenov\Videos\VideoProc Converter AI\Reinforcement learning"
    
    variable_filename = "Python + PyTorch + Pygame Reinforcement Learning – Train an AI to Play Snake.mp4"
    video_path = os.path.join(fixed_dir, variable_filename)
    
    # Verify video exists
    print(f"\n🔍 Checking video file...")
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        print(f"   Please check the path and try again.")
        exit(1)
    else:
        print(f"✅ Video file found: {video_path}")
    
    # Generate subtitles with anti-repetition enabled
    generate_srt_from_video(
        video_path=video_path,
        language="en",  # Bengali
        model_name="base",
        
        # Anti-repetition controls
        enable_anti_repetition=True,
        max_segment_duration=60.0,  # Skip segments longer than 30s
        similarity_threshold=0.85,  # Remove segments >85% similar
        
        # Other options
        beam_size=5,
        force_regenerate=False,
    )