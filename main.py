import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

CSV_PATH = "daily_pnl.csv"
INITIAL_BALANCE = 100000.0
FD_RATE_DAILY = 0.0001
DAYS_MODE = 'rows'

def load_csv_simple(path):
    try:
        df = pd.read_csv(path)
        if not ({'date','pnl'} <= set(df.columns)):
            df = pd.read_csv(path, header=None, names=['date','pnl'])
    except Exception:
        df = pd.read_csv(path, header=None, names=['date','pnl'])
    df = df.iloc[:, :2]
    df.columns = ['date', 'pnl']
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    if df['date'].isnull().any():
        raise ValueError("Some dates could not be parsed.")
    df['pnl'] = pd.to_numeric(df['pnl'], errors='coerce').fillna(0.0)
    df = df.sort_values('date').reset_index(drop=True)
    return df

def annotate_drawdown_simple(df, initial_balance, fd_rate_daily, days_mode='rows'):
    data = df.copy().reset_index(drop=True)
    balance = float(initial_balance)
    last_peak = float(initial_balance)
    last_peak_idx = -1
    in_dd = False
    current_dd_id = 0
    balances = []
    last_peaks = []
    days_since_list = []
    required_peaks = []
    dd_amounts = []
    in_dd_flags = []
    dd_ids = []
    for i, row in data.iterrows():
        pnl = float(row['pnl'])
        date = row['date']
        balance = balance + pnl
        if last_peak_idx == -1:
            days_since = i - last_peak_idx
        else:
            if days_mode == 'rows':
                days_since = i - last_peak_idx
            else:
                dt_last_peak = data.loc[last_peak_idx, 'date']
                days_since = (date - dt_last_peak).days
                if days_since < 0:
                    days_since = 0
        required_peak = last_peak + initial_balance * days_since * fd_rate_daily
        if required_peak > balance:
            dd_amount = required_peak - balance
            currently_in_dd = True
        else:
            dd_amount = 0.0
            currently_in_dd = False
        if (not in_dd) and currently_in_dd:
            current_dd_id += 1
        if in_dd and (not currently_in_dd):
            last_peak = balance
            last_peak_idx = i
            days_since = 0
            required_peak = last_peak
            dd_amount = 0.0
            currently_in_dd = False
        if (not currently_in_dd) and (balance > last_peak):
            last_peak = balance
            last_peak_idx = i
            days_since = 0
            required_peak = last_peak
            dd_amount = 0.0
            currently_in_dd = False
        balances.append(balance)
        last_peaks.append(last_peak)
        days_since_list.append(int(days_since))
        required_peaks.append(required_peak)
        dd_amounts.append(dd_amount)
        in_dd_flags.append(bool(currently_in_dd))
        if currently_in_dd:
            dd_ids.append(current_dd_id)
        else:
            dd_ids.append(0)
        in_dd = currently_in_dd
    data['balance'] = balances
    data['last_peak'] = last_peaks
    data['days_since_peak'] = days_since_list
    data['required_peak'] = required_peaks
    data['dd_amount'] = dd_amounts
    data['in_dd'] = in_dd_flags
    data['dd_id'] = dd_ids
    dd_streaks = []
    unique_dd_ids = sorted(set([x for x in dd_ids if x > 0]))
    for dd_id in unique_dd_ids:
        rows = data[data['dd_id'] == dd_id]
        dd_streaks.append({
            'dd_id': int(dd_id),
            'start_date': rows['date'].iloc[0],
            'end_date': rows['date'].iloc[-1],
            'duration_days': int(len(rows)),
            'max_dd_amount': float(rows['dd_amount'].max()),
            'peak_balance_at_start': float(rows['last_peak'].iloc[0])
        })
    profit_streaks = []
    streak_len = 0
    streak_sum = 0.0
    streak_start_idx = None
    for i, pnl in enumerate(data['pnl'].values):
        if pnl > 0:
            if streak_len == 0:
                streak_start_idx = i
            streak_len += 1
            streak_sum += pnl
        else:
            if streak_len > 0:
                profit_streaks.append({
                    'start_idx': int(streak_start_idx),
                    'end_idx': int(i-1),
                    'length': int(streak_len),
                    'cum_profit': float(streak_sum),
                    'start_date': data.loc[streak_start_idx, 'date'],
                    'end_date': data.loc[i-1, 'date']
                })
                streak_len = 0
                streak_sum = 0.0
                streak_start_idx = None
    if streak_len > 0:
        i = len(data)-1
        profit_streaks.append({
            'start_idx': int(streak_start_idx),
            'end_idx': int(i),
            'length': int(streak_len),
            'cum_profit': float(streak_sum),
            'start_date': data.loc[streak_start_idx,'date'],
            'end_date': data.loc[i,'date']
        })
    if len(dd_streaks) > 0:
        max_dd_info = max(dd_streaks, key=lambda x: x['max_dd_amount'])
        max_dd_amount = max_dd_info['max_dd_amount']
        max_dd_id = max_dd_info['dd_id']
        max_dds_info = max(dd_streaks, key=lambda x: x['duration_days'])
        max_dds_days = max_dds_info['duration_days']
        max_dds_id = max_dds_info['dd_id']
    else:
        max_dd_amount = 0.0
        max_dd_id = None
        max_dds_days = 0
        max_dds_id = None
    if len(profit_streaks) > 0:
        max_profit_streak = max(profit_streaks, key=lambda x: x['length'])
        profit_summary = {
            'count': len(profit_streaks),
            'max_length': max_profit_streak['length'],
            'avg_length': sum([s['length'] for s in profit_streaks]) / len(profit_streaks),
            'max_cum_profit': max([s['cum_profit'] for s in profit_streaks])
        }
    else:
        profit_summary = {'count': 0, 'max_length': 0, 'avg_length': 0.0, 'max_cum_profit': 0.0}
    summary = {
        'initial_balance': initial_balance,
        'fd_rate_daily': fd_rate_daily,
        'num_rows': len(data),
        'num_dd_streaks': len(dd_streaks),
        'max_dd_amount': max_dd_amount,
        'max_dd_id': max_dd_id,
        'max_dds_days': max_dds_days,
        'max_dds_id': max_dds_id,
        'profit_summary': profit_summary
    }
    return data, dd_streaks, profit_streaks, summary

def plot_equity_curve_only(annotated_df, dd_streaks, summary, save_file="equity_curve_only.png"):
    df = annotated_df.copy().sort_values('date').reset_index(drop=True)
    dates = df['date']
    balances = df['balance']
    required = df['required_peak']
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(dates, balances, label='Balance', linewidth=1.6)
    ax.plot(dates, required, linestyle='--', label='Required FD Peak', linewidth=1.0)
    peaks = df[df['days_since_peak'] == 0]
    ax.scatter(peaks['date'], peaks['last_peak'], s=20, marker='o', label='Peaks')
    for dd in dd_streaks:
        ax.axvspan(dd['start_date'], dd['end_date'], color='red', alpha=0.12)
    if summary['max_dd_amount'] > 0:
        ax.text(0.02, 0.95, f"Max DD: {summary['max_dd_amount']:.2f}", transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.6))
    if summary['max_dds_days'] > 0:
        ax.text(0.02, 0.90, f"Max DDS: {summary['max_dds_days']} days", transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.6))
    ax.set_title("Equity Curve with Drawdowns (w.r.t FD)")
    ax.set_ylabel("Balance")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    plt.tight_layout()
    plt.savefig(save_file, dpi=180, bbox_inches='tight')
    plt.show()
    plt.close()

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        if os.path.exists("sample.csv"):
            path_to_use = "sample.csv"
        else:
            raise FileNotFoundError(f"CSV not found at {CSV_PATH}.")
    else:
        path_to_use = CSV_PATH
    df = load_csv_simple(path_to_use)
    annotated_df, dd_streaks, profit_streaks, summary = annotate_drawdown_simple(
        df,
        initial_balance=INITIAL_BALANCE,
        fd_rate_daily=FD_RATE_DAILY,
        days_mode=DAYS_MODE
    )
    print("\n SUMMARY ")
    for k,v in summary.items():
        print(k, ":", v)
    print("\n FIRST 10 ROWS OF ANNOTATED DATA ")
    print(annotated_df.head(10).to_string(index=False))
    print("\nDRAW DOWN STREAKS ")
    if len(dd_streaks) > 0:
        print(pd.DataFrame(dd_streaks))
    else:
        print("No drawdown streaks.")
    print("\n PROFIT STREAKS")
    if len(profit_streaks) > 0:
        print(pd.DataFrame(profit_streaks))
    else:
        print("No profit streaks.")
    annotated_out = "annotated_drawdown_simple.csv"
    dd_out = "dd_streaks_simple.csv"
    profit_out = "profit_streaks_simple.csv"
    annotated_df.to_csv(annotated_out, index=False)
    pd.DataFrame(dd_streaks).to_csv(dd_out, index=False)
    pd.DataFrame(profit_streaks).to_csv(profit_out, index=False)
    plot_equity_curve_only(annotated_df, dd_streaks, summary, save_file="equity_curve_only.png")
    print("\nSaved files:", annotated_out, dd_out, profit_out, "and equity_curve_only.png")
