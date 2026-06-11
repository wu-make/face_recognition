import matplotlib.pyplot as plt
import numpy as np
import numpy.fft as fft
Fs = 1000  # 采样频率
T = 1 / Fs  # 采样周期
L = 1000  # 信号长度
t = [i * T for i in range(L)]
t = np.array(t)
S = 0.2 + 0.7 * np.cos(2 * np.pi * 50 * t + 20 / 180 * np.pi) + 0.2 * np.cos(2 * np.pi * 100 * t + 70 / 180 * np.pi)
complex_array = fft.fft(S)
# 得到分解波的频率序列
freqs = fft.fftfreq(t.size, t[1] - t[0])
# 复数的模为信号的振幅(能量大小)
pows = np.abs(complex_array)
plt.subplot(211)
plt.title('Signal')
plt.plot(1000*t[1:51], S[1:51])
plt.subplot(212)
plt.title('FFT')
plt.plot(freqs[freqs > 0], pows[freqs > 0])
plt.show()

