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
    chroma_cens = librosa.feature.chroma_cens(y=y, sr=sr)
    chroma_cq = librosa.feature.chroma_cqt(y=y, sr=sr)

    plt.figure()
    plt.subplot(2,1,1)
    librosa.display.specshow(chroma_cq, y_axis='chroma')
    plt.title('chroma_cq')
    plt.colorbar()
    plt.subplot(2,1,2)
    librosa.display.specshow(chroma_cens, y_axis='chroma', x_axis='time')
    plt.title('chroma_cens')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/Graph_{file}.png', format="PNG")
    plt.show()