import numpy as np
import cv2
import os
import scipy.signal
from model import MTTS_CAN


class LivePulsePredictor:
    def __init__(self):
        self.buffer_size = 100
        self.frame_buffer = []
        self.dim = 36

        self.frame_count = 0
        self.process_every_n_frames = 5

        self.bpm_history = []
        self.history_max_len = 10
        self.last_bpm = 0.0

        input_shape = (self.dim, self.dim, 3)
        self.n_frame = self.buffer_size - 1
        self.model = MTTS_CAN(self.n_frame, 32, 64, input_shape)

        model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../mtts_can.hdf5'))
        if os.path.exists(model_path):
            self.model.load_weights(model_path)
            print("Model loaded successfully.")
        else:
            print(f"Warning: Model file not found at {model_path}")

        # Load Haar Cascade for face detection
        cascade_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../haarcascade_frontalface_default.xml'))
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            print(f"Warning: Face cascade file not found at {cascade_path}")

    def reset_state(self):
        """Resets the state of the predictor."""
        self.frame_buffer = []
        self.bpm_history = []
        self.last_bpm = 0.0
        self.frame_count = 0

    def preprocess_in_memory(self, frames):
        dim = self.dim
        processed_frames = []

        for img in frames:
            height, width, _ = img.shape
            img_float = img.astype(np.float32) / 255.0

            start_col = int(width / 2) - int(height / 2 + 1)
            end_col = int(height / 2) + int(width / 2)

            if start_col < 0: start_col = 0
            if end_col > width: end_col = width

            vidLxL = img_float[:, start_col:end_col, :]
            vidLxL = cv2.resize(vidLxL, (dim, dim), interpolation=cv2.INTER_AREA)
            vidLxL = cv2.rotate(vidLxL, cv2.ROTATE_90_CLOCKWISE)
            vidLxL = cv2.cvtColor(vidLxL, cv2.COLOR_BGR2RGB)

            vidLxL[vidLxL > 1] = 1
            vidLxL[vidLxL < (1 / 255)] = 1 / 255

            processed_frames.append(vidLxL)

        Xsub = np.array(processed_frames)

        normalized_len = len(Xsub) - 1
        dXsub = np.zeros((normalized_len, dim, dim, 3), dtype=np.float32)
        for j in range(normalized_len):
            dXsub[j, :, :, :] = (Xsub[j + 1, :, :, :] - Xsub[j, :, :, :]) / (
                        Xsub[j + 1, :, :, :] + Xsub[j, :, :, :] + 1e-6)

        dXsub = dXsub / np.std(dXsub)

        Xsub = Xsub - np.mean(Xsub)
        Xsub = Xsub / np.std(Xsub)
        Xsub = Xsub[:normalized_len, :, :, :]

        return dXsub, Xsub

    def calculate_bpm_fft(self, filtered_signal, fs):
        N = 2048
        freqs = np.fft.rfftfreq(N, d=1 / fs)
        fft_mag = np.abs(np.fft.rfft(filtered_signal, n=N))
        roi_indices = np.where((freqs >= 1.0) & (freqs <= 3.0))[0]
        if len(roi_indices) == 0: return 0.0
        peak_index = roi_indices[np.argmax(fft_mag[roi_indices])]
        return freqs[peak_index] * 60.0

    def calculate_bpm(self, pulse_pred, fs):
        pulse_signal = np.cumsum(pulse_pred)
        pulse_signal = scipy.signal.detrend(pulse_signal)
        pulse_signal = (pulse_signal - np.mean(pulse_signal)) / (np.std(pulse_signal) + 1e-6)
        nyquist = 0.5 * fs
        low, high = 1.0 / nyquist, 3.0 / nyquist
        b, a = scipy.signal.butter(4, [low, high], btype='bandpass')
        filtered_signal = scipy.signal.filtfilt(b, a, pulse_signal)
        min_dist_samples = int(fs / (180 / 60.0))
        peaks, _ = scipy.signal.find_peaks(filtered_signal, distance=min_dist_samples, height=0.4)
        if len(peaks) >= 2:
            intervals = np.diff(peaks)
            median_interval = np.median(intervals)
            if median_interval > 0:
                bpm = (fs * 60.0) / median_interval
                if 60 <= bpm <= 180: return bpm
        return self.calculate_bpm_fft(filtered_signal, fs)

    def process_frame(self, frame, fps=30.0):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        if not np.any(faces):
            self.reset_state()
            return 0.0

        self.frame_count += 1
        self.frame_buffer.append(frame)

        if len(self.frame_buffer) > self.buffer_size:
            self.frame_buffer.pop(0)

        if len(self.frame_buffer) < self.buffer_size:
            return None if self.last_bpm == 0.0 else self.last_bpm

        if self.frame_count % self.process_every_n_frames != 0:
            return self.last_bpm

        diff_input, raw_input = self.preprocess_in_memory(self.frame_buffer)
        predictions = self.model.predict([diff_input, raw_input], batch_size=self.n_frame, verbose=0)
        pulse_pred = predictions[0].flatten()

        valid_fps = max(15.0, min(60.0, float(fps)))
        new_bpm = self.calculate_bpm(pulse_pred, fs=valid_fps)

        if new_bpm > 0:
            self.bpm_history.append(new_bpm)
            if len(self.bpm_history) > self.history_max_len:
                self.bpm_history.pop(0)

        if not self.bpm_history:
            return self.last_bpm

        smooth_bpm = np.median(self.bpm_history)

        if self.last_bpm > 0:
            allowed_window = 2.0
            min_bpm, max_bpm = self.last_bpm - allowed_window, self.last_bpm + allowed_window
            clamped_smooth_bpm = np.clip(smooth_bpm, min_bpm, max_bpm)
            alpha = 0.4
            smoothed_val = (alpha * clamped_smooth_bpm) + ((1 - alpha) * self.last_bpm)
        else:
            smoothed_val = smooth_bpm

        final_bpm = np.clip(smoothed_val, 60.0, 180.0)
        self.last_bpm = final_bpm
        return final_bpm
