from backtesting import Backtest, Strategy
from itertools import product
import pandas as pd
import numpy as np
import pywt
import os
from datetime import timedelta
import ffn
import numpy as np
from matplotlib import pyplot as plt

class WaveletStrategy(Strategy):
    stop_loss_pct = 0.5
    take_profit_pct = 1
    wavelet = 'db4'
    level = 4

    def init(self):
        price = self.data.Close
        coeffs = pywt.wavedec(price, self.wavelet, level=self.level)

        coeffs_approx = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
        self.trend = pywt.waverec(coeffs_approx, self.wavelet)[:len(price)]

        details = []
        for i in range(1, self.level + 1):
            coeffs_detail = [np.zeros_like(coeffs[j]) if j != i else coeffs[j] for j in range(len(coeffs))]
            coeffs_detail[0] = np.zeros_like(coeffs[0])
            detail_rec = pywt.waverec(coeffs_detail, self.wavelet)[:len(price)]
            details.append(detail_rec)

        self.cycle_signal = details[0] + details[1]  # D4 + D3
        self.trend_diff = np.diff(self.trend, prepend=self.trend[0])
        self.trend_strength = np.abs(self.trend_diff)
        self.cycle_momentum = np.diff(self.cycle_signal, prepend=self.cycle_signal[0])
        self.volatility = np.array([np.std(self.cycle_signal[max(0, i - 5):i + 1]) for i in range(len(price))])

    def next(self):
        i = len(self.data.Close) - 1
        price = self.data.Close[-1]

        if i < 5:
            return

        if (self.cycle_signal[i - 1] < 0 < self.cycle_signal[i] and
                self.trend_diff[i] > 0 and
                self.trend_strength[i] > np.mean(self.trend_strength[max(0, i - 10):i]) and
                self.volatility[i] < np.percentile(self.volatility[:i], 70)):
            self.buy(sl=price * (1 - self.stop_loss_pct),
                     tp=price * (1 + self.take_profit_pct))

        elif (self.cycle_signal[i - 1] > 0 > self.cycle_signal[i] and
              self.trend_diff[i] < 0 and
              self.trend_strength[i] > np.mean(self.trend_strength[max(0, i - 10):i])):
            self.sell(sl=price * (1 + self.stop_loss_pct),
                      tp=price * (1 - self.take_profit_pct))

# === Load and Clean Data ===
folder_path = '../data/gold'
csv_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])

df_list = []
for file in csv_files:
    df = pd.read_csv(os.path.join(folder_path, file))
    df.columns = ['Volume', 'Date', 'Open', 'High', 'Low', 'Close']
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[['Date', 'Open', 'High', 'Low', 'Close']]
    df_list.append(df)

data = pd.concat(df_list, ignore_index=True)
data.set_index('Date', inplace=True)
data.sort_index(inplace=True)

# Convert index to datetime if not already
data.index = pd.to_datetime(data.index)

# Get only last N intervals (optional)
num_intervals = 60  # you can change this
days_per_interval = 30

# Store results
interval_results = []
all_trades = []

# Sort data just in case
data.sort_index(inplace=True)

# Generate intervals
latest_date = data.index[-1]
for i in range(num_intervals):
    end_date = latest_date - timedelta(days=i * days_per_interval)
    start_date = end_date - timedelta(days=days_per_interval)

    interval_data = data[(data.index >= start_date) & (data.index < end_date)]

    if len(interval_data) < 100:  # Skip if data is too short
        continue

    print(f"\nRunning strategy from {start_date.date()} to {end_date.date()}")

    bt = Backtest(interval_data, WaveletStrategy, cash=10000, commission=0.001, exclusive_orders=True)
    result = bt.run()
    
   
    trades = result._trades
    
    trades['StartDate'] = start_date.date()
    trades['EndDate'] = end_date.date()

    interval_results.append(result)
    all_trades.append(trades)

# Combine and save
final_trades = pd.concat(all_trades, ignore_index=True)
final_trades.to_csv("last_30_day_interval_trades.csv", index=False)

# Print results summary
for i, res in enumerate(interval_results):
    print(f"\nInterval {i+1}: Return = {res['Return [%]']:.2f}%, Trades = {res['# Trades']}")

# === Single Backtest and Equity Curve for Full Data ===
bt_full = Backtest(data, WaveletStrategy, cash=100000, commission=0.001, exclusive_orders=True)
result_full = bt_full.run()
bt_full.plot()  # Show single equity curve for entire dataset
file = open("results.txt","w")
print(result_full)
file.write(str(result_full))
# === Extract Metrics per Interval ===
metrics = []

for i, res in enumerate(interval_results):
    metrics.append({
        'Interval': i + 1,
        'Start Date': all_trades[i]['StartDate'].iloc[0],
        'End Date': all_trades[i]['EndDate'].iloc[0],
        'Return [%]': res['Return [%]'],
        'Sharpe Ratio': res.get('Sharpe Ratio', np.nan),
        'Max. Drawdown [%]': res.get('Max. Drawdown [%]', np.nan),
        'Win Rate [%]': res.get('Win Rate [%]', np.nan),
        '# Trades': res.get('# Trades', np.nan),
        'Expectancy': res.get('Expectancy', np.nan),
        'SQN': res.get('SQN', np.nan),
        'Equity Final [$]': res.get('Equity Final [$]', np.nan),
        'Equity Peak [$]': res.get('Equity Peak [$]', np.nan),
        'Profit Factor': res.get('Profit Factor', np.nan),
    })
    # print(metrics[-1])

# === Save All Metrics to CSV ===
metrics_df = pd.DataFrame(metrics)
metrics_df.sort_values("Interval", inplace=True)
metrics_df.to_csv("interval_performance_metrics.csv", index=False)

# === Calculate Cumulative Compounded Return ===
returns = metrics_df['Return [%]'].dropna()
cumulative_return = np.prod([1 + r/100 for r in returns]) - 1
print(f"\n🔥 Total Compounded Return over {len(returns)} Intervals: {cumulative_return * 100:.2f}%")

# === Plot Interval Returns ===
plt.figure(figsize=(14, 6))
plt.plot(metrics_df['Interval'], metrics_df['Return [%]'], marker='o', label='Interval Return')
plt.axhline(0, color='red', linestyle='--', linewidth=1)
plt.title("Wavelet Strategy 30-Day Interval Returns")
plt.xlabel("Interval")
plt.ylabel("Return (%)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("interval_returns_plot.png")

# === Split into Backtest and Forward Test ===
N_total = len(interval_results)
N_test = 10  # or 20% of N_total
N_train = N_total - N_test

train_metrics = metrics_df.iloc[:N_train]
test_metrics = metrics_df.iloc[N_train:]
# === Summarize Train/Backtest Performance ===
train_returns = train_metrics['Return [%]'].dropna()
train_cumulative = np.prod([1 + r/100 for r in train_returns]) - 1
print(f"\n🧪 Backtest Period ({N_train} intervals):")
print(f"Compounded Return: {train_cumulative * 100:.2f}%")
print(f"Average Return: {train_returns.mean():.2f}%, Sharpe: {train_metrics['Sharpe Ratio'].mean():.2f}")

# === Summarize Forward Test Performance ===
test_returns = test_metrics['Return [%]'].dropna()
test_cumulative = np.prod([1 + r/100 for r in test_returns]) - 1
print(f"\n🚀 Forward Test Period ({N_test} intervals):")
print(f"Compounded Return: {test_cumulative * 100:.2f}%")
print(f"Average Return: {test_returns.mean():.2f}%, Sharpe: {test_metrics['Sharpe Ratio'].mean():.2f}")
plt.figure(figsize=(14, 6))
plt.plot(train_metrics['Interval'], train_metrics['Return [%]'], label='Train', marker='o')
plt.plot(test_metrics['Interval'], test_metrics['Return [%]'], label='Test', marker='x')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Interval")
plt.ylabel("Return (%)")
plt.title("Train vs Test Interval Returns")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("train_vs_test_returns.png")

def monte_carlo_simulation(returns, num_simulations=1000, num_intervals=60):
    simulations = []

    for _ in range(num_simulations):
        sampled_returns = np.random.choice(returns, size=num_intervals, replace=True)
        compounded_path = np.cumprod(1 + sampled_returns / 100) - 1
        simulations.append(compounded_path)

    return np.array(simulations)

from arch.bootstrap import StationaryBootstrap
import empyrical as emp
import scipy.stats as stats

def monte_carlo_bootstrap(returns, num_simulations=1000, horizon=60, block_size=5):
    returns = np.array(returns) / 100  # convert to decimal returns
    bs = StationaryBootstrap(block_size, returns)

    simulations = np.empty((num_simulations, horizon))

    # Generate one path per iteration
    for i, data in enumerate(bs.bootstrap(horizon)):
        sampled_returns = data[0][0]  # Extract from tuple-of-array
        simulations[i] = np.cumprod(1 + sampled_returns[:horizon]) - 1

        if i + 1 >= num_simulations:
            break

    return simulations
# === Optimized Monte Carlo Simulation ===
returns = metrics_df['Return [%]'].dropna().values
simulations = monte_carlo_bootstrap(returns, num_simulations=5, horizon=10)
# print(sim)

# === Plot Monte Carlo Simulated Return Paths ===
plt.figure(figsize=(14, 6))
for sim in simulations[:100]:
    plt.plot(sim * 100, color='gray', alpha=0.1)

mean_path = np.mean(simulations, axis=0)
percentile_5 = np.percentile(simulations, 5, axis=0)
percentile_95 = np.percentile(simulations, 95, axis=0)

plt.plot(mean_path * 100, color='blue', label='Mean Path')
plt.plot(percentile_5 * 100, color='red', linestyle='--', label='5th Percentile')
plt.plot(percentile_95 * 100, color='green', linestyle='--', label='95th Percentile')

plt.title("Monte Carlo Simulated Cumulative Returns (Bootstrap)")
plt.xlabel("Interval")
plt.ylabel("Cumulative Return (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("monte_carlo_simulations_bootstrap.png")


def expected_shortfall(returns, alpha=0.05):
    """
    Calculate Expected Shortfall (CVaR) at given alpha (e.g., 0.05 = 5%)
    """
    returns = np.sort(returns)
    var_index = int(np.floor(alpha * len(returns)))
    return returns[:var_index].mean()


# Final returns of each simulation path
final_returns = simulations[:, -1]

VaR_95 = np.percentile(final_returns, 5)
CVaR_95 = expected_shortfall(final_returns, alpha=0.05)
mean_return = np.mean(final_returns)
std_return = np.std(final_returns)
sharpe_ratio = emp.sharpe_ratio(final_returns)

print(f"\n📈 Mean Final Return: {mean_return * 100:.2f}%")
print(f"📉 Monte Carlo VaR 95%: {VaR_95 * 100:.2f}%")
print(f"⚠️ Expected Shortfall (CVaR 95%): {CVaR_95 * 100:.2f}%")
print(f"📊 Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"💀 Risk of Ruin (< -100%): {(final_returns < -1).mean() * 100:.2f}%")
