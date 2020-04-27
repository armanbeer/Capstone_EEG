import matplotlib.pyplot as plt
import librosa
import librosa.display
import os
import errno
from glob import glob
import numpy as np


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
    # Compute local onset autocorrelation
    y, sr = librosa.load(audio_files[file])
    hop_length = 512
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempogram = librosa.feature.fourier_tempogram(onset_envelope=oenv, sr=sr, hop_length = hop_length)
    # Compute the auto-correlation tempogram, unnormalized to make comparison easier
    ac_tempogram = librosa.feature.tempogram(onset_envelope=oenv, sr=sr, hop_length = hop_length, norm = None)
    plt.figure(figsize=(8, 8))
    plt.subplot(3, 1, 1)
    plt.plot(oenv, label='Onset strength')
    plt.xticks([])
    plt.legend(frameon=True)
    plt.axis('tight')
    plt.subplot(3, 1, 2)
    librosa.display.specshow(np.abs(tempogram), sr=sr, hop_length=hop_length, x_axis = 'time', y_axis = 'fourier_tempo', cmap = 'magma')
    plt.title('Fourier tempogram')
    plt.subplot(3, 1, 3)
    librosa.display.specshow(ac_tempogram, sr=sr, hop_length=hop_length,
         x_axis = 'time', y_axis = 'tempo', cmap = 'magma')
    plt.title('Autocorrelation tempogram')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/Graph_{file}.png', format="PNG")
    plt.show()