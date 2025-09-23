import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

url = 'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol=SHOP.TRT&outputsize=full&apikey=3WPJUP6T8RMRFRX4'
r = requests.get(url)
data = r.json()

monthly_time_series = data['Time Series (Daily)']
df = pd.DataFrame(monthly_time_series).T
df.reset_index(inplace=True)
df.columns = ['Date','Open', 'High', 'Low', 'Close', 'Volume']

df['Close'] = df['Close'].astype(float)
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

df.sort_index(inplace=True)

print(df.head(10))

df['fast_movement'] = df['Close'].rolling(window=5).mean()
df['slow_movement'] = df['Close'].rolling(window=30).mean()

plt.figure(figsize=(12, 6))
plt.plot(df['Close'], label='Close', color='blue')
plt.plot(df['fast_movement'], label='Быстрые движения', color='orange')
plt.plot(df['slow_movement'], label='Медленные движения', color='green')
plt.title('Анализ колебаний временного ряда')
plt.legend()
plt.show()

from statsmodels.tsa.stattools import acf

acf_values = acf(df['Close'], nlags=50, fft=True)

significant_peaks = np.where(np.abs(acf_values) > 0.9)[0]

print("Значительные пики:", significant_peaks)

plt.figure(figsize=(12, 6))
plt.bar(range(len(acf_values)), acf_values, color='blue')
plt.axhline(y=0.9, color='red', linestyle='--')
plt.axhline(y=-0.9, color='red', linestyle='--')
plt.title('ACF')
plt.ylabel('Автокорреляция')
plt.xlabel('Лаг')
plt.show()

df['relative_growth'] = df['Close'].pct_change()

plt.figure(figsize=(12, 6))
plt.plot(df['relative_growth'], label='Анаморфоз относительного роста', color='purple')
plt.title('Анаморфозы ограниченного и интенсивного роста')
plt.axhline(y=0, color='black', linestyle='--')
plt.legend()
plt.show()

threshold = 0.05
growth_segments = df[df['relative_growth'] > threshold]

plt.figure(figsize=(12, 6))
plt.plot(df['Close'], label='Текущий временной ряд (Close)', color='blue')
plt.scatter(growth_segments.index, growth_segments['Close'], color='red', label='Участки роста', marker='o')
plt.title('Участки роста во временном ряде')
plt.legend()
plt.show()