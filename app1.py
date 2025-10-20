#!/usr/bin/env python3
"""
Medical Speech-to-Text Web Application
Flask web server with WebSocket support for real-time medical transcription
"""

import whisper
import wave
import time
import re
import os
import base64
from datetime import datetime
import logging
from typing import Dict

from flask import Flask, render_template
from flask_socketio import SocketIO, emit

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MedicalTermProcessor:
    """Process and enhance medical terminology in transcriptions"""
    
    def __init__(self):
        # Common medical abbreviations and their expansions
        self.medical_abbrev = {
            'bp': 'blood pressure',
            'hr': 'heart rate',
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'o2': 'oxygen',
            'co2': 'carbon dioxide',
            'ecg': 'electrocardiogram',
            'mri': 'magnetic resonance imaging',
            'ct': 'computed tomography',
            'rx': 'prescription',
            'dx': 'diagnosis',
            'hx': 'history',
            'sx': 'symptoms',
            'pt': 'patient',
            'mg': 'milligrams',
            'ml': 'milliliters',
            'iv': 'intravenous',
            'po': 'by mouth',
            'bid': 'twice daily',
            'tid': 'three times daily',
            'qid': 'four times daily'
        }
        
        # Common medical terms that are often misheard
        self.medical_corrections = {
            'hydrocodone': ['hydrogen', 'hydro code'],
            'acetaminophen': ['acetamine', 'acetaminophin'],
            'ibuprofen': ['ibu profen', 'eye buprofen'],
            'metformin': ['met formin', 'metform'],
            'lisinopril': ['lisinapril', 'lisin april'],
            'amlodipine': ['am lo dipine', 'amlo divine'],
            'atorvastatin': ['ator vastatin', 'statin'],
            'omeprazole': ['omeprasol', 'omega prazole'],
            'levothyroxine': ['levo thyroxine', 'thyroid'],
            'gabapentin': ['gaba pentin', 'gap pentin']
        }
    
    def process_text(self, text: str) -> str:
        """Process transcribed text to enhance medical terminology"""
        if not text.strip():
            return text
            
        processed_text = text.lower()
        
        # Expand abbreviations
        for abbrev, expansion in self.medical_abbrev.items():
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            processed_text = re.sub(pattern, expansion, processed_text)
        
        # Correct common misheard medical terms
        for correct_term, misheard_variants in self.medical_corrections.items():
            for variant in misheard_variants:
                pattern = r'\b' + re.escape(variant) + r'\b'
                processed_text = re.sub(pattern, correct_term, processed_text)
        
        # Format common medical patterns
        processed_text = self.format_medical_patterns(processed_text)
        
        return processed_text.capitalize()
    
    def format_medical_patterns(self, text: str) -> str:
        """Format common medical patterns like dosages, vital signs"""
        # Format dosages
        text = re.sub(r'(\d+)\s*(mg|ml|g|mcg|units?)', r'\1 \2', text)
        
        # Format vital signs
        text = re.sub(r'blood pressure (\d+) over (\d+)', r'blood pressure \1/\2', text)
        text = re.sub(r'(\d+) over (\d+)', r'\1/\2', text)
        
        # Format temperatures
        text = re.sub(r'(\d+\.?\d*)\s*degrees?\s*(fahrenheit|celsius|f|c)', 
                     r'\1°\2', text, flags=re.IGNORECASE)
        
        return text

class WebMedicalTranscriber:
    """Web-based medical speech transcription system"""
    
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self.sample_rate = 16000
        
        # Initialize components
        self.whisper_model = None
        self.medical_processor = MedicalTermProcessor()
        
        # Statistics
        self.stats = {
            'sessions_started': 0,
            'chunks_processed': 0,
            'total_processing_time': 0,
            'start_time': None
        }
        
        # Load model on initialization
        self.load_model()
    
    def load_model(self):
        """Load the Whisper model"""
        logger.info(f"Loading Whisper model '{self.model_size}'...")
        try:
            self.whisper_model = whisper.load_model(self.model_size)
            logger.info("Model loaded successfully!")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def transcribe_webm_file(self, webm_filename: str) -> Dict:
        """Transcribe WebM audio file directly"""
        try:
            start_time = time.time()
            
            # Check if file exists and has content
            if not os.path.exists(webm_filename) or os.path.getsize(webm_filename) < 1000:
                return {
                    'success': False,
                    'error': 'WebM file is too small or missing',
                    'timestamp': datetime.now().isoformat()
                }
            
            file_size = os.path.getsize(webm_filename)
            logger.info(f"Transcribing WebM file: {webm_filename}, size: {file_size} bytes")
            
            # Try with different Whisper parameters to handle quiet audio
            result = self.whisper_model.transcribe(
                webm_filename,
                language="en",
                task="transcribe",
                fp16=False,
                verbose=True,
                # Add these parameters to help with quiet/unclear audio
                temperature=0.2,  # Allow some randomness to help with unclear audio
                compression_ratio_threshold=2.4,  # Default threshold
                logprob_threshold=-1.0,  # Default threshold  
                no_speech_threshold=0.6,  # Lower threshold (default 0.6, try 0.4 for quieter audio)
            )
            
            # More detailed logging
            logger.info(f"Transcription complete:")
            logger.info(f"  - Text: '{result['text']}'")
            logger.info(f"  - Text length: {len(result['text'])}")
            logger.info(f"  - Language: {result.get('language', 'unknown')}")
            logger.info(f"  - Segments: {len(result.get('segments', []))}")
            
            # Log segment details if available
            if 'segments' in result:
                for i, segment in enumerate(result['segments']):
                    logger.info(f"  - Segment {i}: '{segment.get('text', '')}' "
                              f"(confidence: {segment.get('avg_logprob', 'N/A')})")
            
            # Check if it's a "no speech" result
            if not result['text'].strip():
                # Try with more aggressive settings
                logger.info("Empty result, trying with more aggressive settings...")
                result = self.whisper_model.transcribe(
                    webm_filename,
                    language="en",
                    task="transcribe",
                    fp16=False,
                    verbose=True,
                    temperature=0.8,  # Higher temperature for unclear audio
                    no_speech_threshold=0.3,  # Much lower threshold
                    condition_on_previous_text=False,  # Don't condition on previous text
                )
                logger.info(f"Second attempt result: '{result['text']}'")
            
            # Process medical terminology
            processed_text = self.medical_processor.process_text(result["text"])
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Update statistics
            self.stats['chunks_processed'] += 1
            self.stats['total_processing_time'] += processing_time
            
            return {
                'success': True,
                'text': processed_text,
                'raw_text': result["text"],
                'processing_time': processing_time,
                'timestamp': datetime.now().isoformat(),
                'file_size': file_size,
                'segments': len(result.get('segments', [])),
                'language': result.get('language', 'unknown'),
                'no_speech_prob': result.get('no_speech_prob', 'unknown')
            }
            
        except Exception as e:
            logger.error(f"WebM transcription error: {e}")
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def transcribe_audio_data(self, audio_data: bytes) -> Dict:
        """Transcribe audio data from web client (fallback method)"""
        try:
            start_time = time.time()
            
            # Check if audio data is sufficient
            if len(audio_data) < 1000:  # Less than 1KB likely means silence
                return {
                    'success': True,
                    'text': '',
                    'raw_text': '',
                    'processing_time': time.time() - start_time,
                    'timestamp': datetime.now().isoformat(),
                    'note': 'Audio too short or silent'
                }
            
            # Save audio data to temporary file
            temp_filename = f"temp_web_audio_{int(time.time() * 1000)}.wav"
            
            try:
                # Convert audio data to WAV format with proper headers
                with wave.open(temp_filename, 'wb') as wf:
                    wf.setnchannels(1)  # mono
                    wf.setsampwidth(2)  # 16-bit
                    wf.setframerate(self.sample_rate)
                    wf.writeframes(audio_data)
                
                # Verify the file was created and has content
                if not os.path.exists(temp_filename) or os.path.getsize(temp_filename) < 1000:
                    return {
                        'success': False,
                        'error': 'Failed to create valid audio file',
                        'timestamp': datetime.now().isoformat()
                    }
                
                # Transcribe with Whisper with optimized parameters
                result = self.whisper_model.transcribe(
                    temp_filename,
                    language="en",
                    task="transcribe",
                    fp16=False,
                    verbose=False
                )
                
                # Log the raw result for debugging
                logger.info(f"Raw transcription result: '{result['text']}'")
                
                # Process medical terminology
                processed_text = self.medical_processor.process_text(result["text"])
                
                # Calculate processing time
                processing_time = time.time() - start_time
                
                # Update statistics
                self.stats['chunks_processed'] += 1
                self.stats['total_processing_time'] += processing_time
                
                return {
                    'success': True,
                    'text': processed_text,
                    'raw_text': result["text"],
                    'processing_time': processing_time,
                    'timestamp': datetime.now().isoformat(),
                    'audio_length': len(audio_data),
                    'file_size': os.path.getsize(temp_filename) if os.path.exists(temp_filename) else 0
                }
                
            finally:
                # Clean up temporary file
                try:
                    if os.path.exists(temp_filename):
                        os.remove(temp_filename)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to cleanup temp file: {cleanup_error}")
            
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_stats(self) -> Dict:
        """Get current statistics"""
        avg_processing_time = 0
        if self.stats['chunks_processed'] > 0:
            avg_processing_time = self.stats['total_processing_time'] / self.stats['chunks_processed']
        
        return {
            'model_size': self.model_size,
            'sessions_started': self.stats['sessions_started'],
            'chunks_processed': self.stats['chunks_processed'],
            'total_processing_time': round(self.stats['total_processing_time'], 2),
            'avg_processing_time': round(avg_processing_time, 2)
        }

# Initialize Flask app and SocketIO
app = Flask(__name__)
app.config['SECRET_KEY'] = 'medical-speech-secret-key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize transcriber
transcriber = WebMedicalTranscriber(model_size="base")

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/stats')
def stats():
    """Get current statistics"""
    return transcriber.get_stats()

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    logger.info("Client connected")
    transcriber.stats['sessions_started'] += 1
    emit('status', {'message': 'Connected to medical transcription service', 'type': 'success'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    logger.info("Client disconnected")

@socketio.on('audio_data')
def handle_audio_data(data):
    """Handle incoming audio data from client"""
    try:
        # Get audio data and metadata
        audio_base64 = data.get('audio', '')
        original_size = data.get('originalSize', 0)
        mime_type = data.get('mimeType', 'audio/webm')
        
        logger.info(f"Received audio: {len(audio_base64)} base64 chars, {original_size} bytes, {mime_type}")
        
        # Decode base64 audio data
        audio_bytes = base64.b64decode(audio_base64)
        logger.info(f"Decoded audio: {len(audio_bytes)} bytes")
        
        # Save as WebM first, then let Whisper handle conversion via FFmpeg
        timestamp = int(time.time() * 1000)
        temp_webm = f"temp_audio_{timestamp}.webm"
        
        # Also save a copy for debugging (keep the first few files)
        debug_webm = f"debug_audio_{timestamp}.webm"
        
        try:
            # Write WebM file
            with open(temp_webm, 'wb') as f:
                f.write(audio_bytes)
            
            # Save debug copy (keep only first 3 files for inspection)
            if transcriber.stats['chunks_processed'] < 3:
                with open(debug_webm, 'wb') as f:
                    f.write(audio_bytes)
                logger.info(f"Saved debug file: {debug_webm} (you can play this to check audio)")
            
            logger.info(f"Saved WebM file: {temp_webm}, size: {os.path.getsize(temp_webm)} bytes")
            
            # Let Whisper handle the audio conversion internally
            result = transcriber.transcribe_webm_file(temp_webm)
            
            # Send result back to client
            emit('transcription_result', result)
            
        finally:
            # Clean up temp file (but keep debug files)
            try:
                if os.path.exists(temp_webm):
                    os.remove(temp_webm)
            except:
                pass
        
    except Exception as e:
        logger.error(f"Error processing audio data: {e}")
        emit('transcription_result', {
            'success': False,
            'error': f"Processing error: {str(e)}",
            'timestamp': datetime.now().isoformat()
        })

@socketio.on('get_stats')
def handle_get_stats():
    """Send current statistics to client"""
    stats = transcriber.get_stats()
    emit('stats_update', stats)

if __name__ == '__main__':
    logger.info("Starting Medical Speech-to-Text Web Application...")
    logger.info(f"Model loaded: {transcriber.model_size}")
    logger.info("Access the application at http://localhost:5000")
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)