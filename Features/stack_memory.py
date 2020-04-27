import matplotlib.pyplot as plt
import librosa
import librosa.display
import os
import errno
from glob import glob

data_dir = 'D:/Capstone/Testing/Input/*.wav'
audio_files = glob(data_dir)
len(audio_files)
print(audio_files)
access_rights = 0o777
output_dir = 'D:/Capstone/Testing/Output'

try:
    os.makedirs(output_dir, access_rights, exist_ok=True)
except OSError as exc:
    if exc.errno != errno.EEXIST:
        raise
    print("Creation of the directory %s failed" % output_dir)
    pass

else:
    print("Successfully created the directory %s" % output_dir)

for file in range(0, len(audio_files), 1):
    librosa.feature.stack_memory(audio_files[file], n_steps=3, delay=2, mode='edge')
    y, sr = librosa.load(audio_files[file])
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)
    beats = librosa.util.fix_frames(beats, x_min=0, x_max=chroma.shape[1])
    chroma_sync = librosa.util.sync(chroma, beats)
    chroma_lag = librosa.feature.stack_memory(chroma_sync, n_steps=3, mode = 'edge')
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=512)
    librosa.display.specshow(chroma_lag, y_axis='chroma', x_axis='time', x_coords = beat_times)
    plt.yticks([0, 12, 24], ['Lag=0', 'Lag=1', 'Lag=2'])
    plt.title('Time-lagged chroma')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/Graph_{file}.png', format="PNG")
    plt.show()