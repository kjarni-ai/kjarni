mod encode;
mod loader;
mod mel;
mod resample;
mod stft;
mod wav;

pub use encode::{AudioFormat, encode_audio};
pub use loader::{
    AUDIO_EXTENSIONS, AudioData, AudioLoaderConfig, create_sine_wave, load_audio, load_audio_bytes,
    load_audio_channels, load_audio_for_whisper,
};
pub use mel::{
    AudioConvFrontend, AudioPipeline, MelConfig, NEMO_HOP, NEMO_N_FFT, NEMO_PREEMPHASIS,
    compute_mel_spectrogram, create_mel_filterbank_librosa, nemo_log_mel, nemo_log_mel_frames,
    whisper_log_mel_unpadded,
};
pub use resample::{Resampler, SincResampler, SincWindow, resample, resample_sinc};
pub use stft::{hann_window, istft, stft_magnitude_phase};
pub use wav::{pcm16_bytes, wav_bytes, wav_f32_bytes, wav_stereo_f32_bytes};
