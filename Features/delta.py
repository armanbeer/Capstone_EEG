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
    y, sr = librosa.load(audio_files[file])
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    mfcc_delta2

    plt.subplot(3, 1, 1)
    librosa.display.specshow(mfcc)
    plt.title('MFCC')
    plt.colorbar()
    plt.subplot(3, 1, 2)
    librosa.display.specshow(mfcc_delta)
    plt.title(r'MFCC-$\Delta$')
    plt.colorbar()
    plt.subplot(3, 1, 3)
    librosa.display.specshow(mfcc_delta2, x_axis='time')
    plt.title(r'MFCC-$\Delta^2$')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/Graph_{file}.png', format="PNG")
    plt.show()