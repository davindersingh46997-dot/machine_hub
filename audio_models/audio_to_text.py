import math
import wave

import matplotlib.pyplot as plt
import numpy as np
import pyaudio


class AudioRecorder:
    def __init__(
        self,
        filename="output.wav",
        chunk=1024,
        channels=1,
        rate=44100,
        record_seconds=5,
        format=pyaudio.paInt16,
    ):
        if chunk <= 0:
            raise ValueError("chunk must be greater than zero")
        if channels <= 0:
            raise ValueError("channels must be greater than zero")
        if rate <= 0:
            raise ValueError("rate must be greater than zero")
        if record_seconds <= 0:
            raise ValueError("record_seconds must be greater than zero")

        self.filename = filename
        self.chunk = chunk
        self.channels = channels
        self.rate = rate
        self.record_seconds = record_seconds
        self.format = format

    def record(self):
        audio = pyaudio.PyAudio()
        stream = None
        frames = []
        sample_width = None

        try:
            stream = audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                frames_per_buffer=self.chunk,
            )
            sample_width = audio.get_sample_size(self.format)
            chunks_to_read = math.ceil(
                (self.rate * self.record_seconds) / self.chunk
            )

            print("Recording...")
            for _ in range(chunks_to_read):
                frames.append(
                    stream.read(
                        self.chunk,
                        exception_on_overflow=False,
                    )
                )
        except KeyboardInterrupt:
            print("Recording stopped.")
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            audio.terminate()

        if frames:
            self._save(frames, sample_width)
            print(f"Recording saved to {self.filename}")

    def _save(self, frames, sample_width):
        with wave.open(self.filename, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(self.rate)
            wf.writeframes(b"".join(frames))


class ProcessingAudio:
    def __init__(self, filename="output.wav"):
        self.filename = filename

    def read_audio(self):
        with wave.open(self.filename, "rb") as wf:
            return wf.readframes(wf.getnframes())

    def process_audio(self):
        print(f"Processing audio file: {self.filename}")

        with wave.open(self.filename, "rb") as wf:
            sample_width = wf.getsampwidth()
            channels = wf.getnchannels()
            frames = wf.readframes(wf.getnframes())

        if sample_width != 2:
            raise ValueError(
                f"Unsupported sample width: {sample_width} bytes; "
                "only 16-bit audio is supported"
            )

        samples = np.frombuffer(frames, dtype="<i2")
        if channels > 1:
            samples = samples.reshape(-1, channels)
        return samples

    def visualize_audio(self, show=True):
        print(f"Visualizing audio file: {self.filename}")
        samples = self.process_audio()

        with wave.open(self.filename, "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()

        if channels > 1:
            samples = samples[:, 0]

        time_axis = np.arange(samples.size, dtype=np.float64) / rate
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(time_axis, samples)
        ax.set_title("Audio Visualization")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        fig.tight_layout()

        if show:
            plt.show()
        return fig, ax


if __name__ == "__main__":
    recorder = AudioRecorder(filename="output.wav", record_seconds=5)
    recorder.record()

    processor = ProcessingAudio(filename="output.wav")
    processor.process_audio()
    processor.visualize_audio()
