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
        if not ({'date', 'pnl'} <= set(df.columns)):
            df = pd.read_csv(path, header=None, names=['date', 'pnl'])
    except Exception:
        df = pd.read_csv(path, header=None, names=['date', 'pnl'])

    df = df.iloc[:, :2]
    df.columns = ['date', 'pnl']
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    if df['date'].isnull().any():
        raise ValueError("Some dates could not be parsed.")
    df['pnl'] = pd.to_numeric(df['pnl'], errors='coerce').fillna(0.0)
    df = df.sort_values('date').reset_index(drop=True)
    return df


def annotate_drawdown_vectorized(df, initial_balance, fd_rate_daily, days_mode='rows'):
    data = df.copy().reset_index(drop=True)

    
    data['balance'] = initial_balance + data['pnl'].cumsum()

    
    data['last_peak'] = data['balance'].cummax()

    
    if days_mode == 'rows':
        last_peak_indices = data['balance'].expanding().apply(lambda s: s.argmax()).astype(int)
        data['days_since_peak'] = data.index - last_peak_indices
    else:
        last_peak_indices = data['balance'].expanding().apply(lambda s: s.argmax()).astype(int)
        data['days_since_peak'] = (
            data['date'] - data.loc[last_peak_indices, 'date'].values
        ).dt.days.clip(lower=0)

    
    data['required_peak'] = data['last_peak'] + initial_balance * data['days_since_peak'] * fd_rate_daily

    
    data['dd_amount'] = (data['required_peak'] - data['balance']).clip(lower=0)
    data['in_dd'] = data['dd_amount'] > 0

    
    data['dd_id'] = (data['in_dd'] & ~data['in_dd'].shift(fill_value=False)).cumsum() * data['in_dd']

    
    dd_streaks = []
    for dd_id, g in data.groupby('dd_id'):
        if dd_id == 0:
            continue
        dd_streaks.append({
            'dd_id': int(dd_id),
            'start_date': g['date'].iloc[0],
            'end_date': g['date'].iloc[-1],
            'duration_days': int(len(g)),
            'max_dd_amount': float(g['dd_amount'].max()),
            'peak_balance_at_start': float(g['last_peak'].iloc[0])
        })

  
    data['profit_flag'] = data['pnl'] > 0
    data['profit_group'] = (data['profit_flag'] != data['profit_flag'].shift()).cumsum()

    profit_streaks = []
    for gid, g in data.groupby('profit_group'):
        if not g['profit_flag'].iloc[0]:
            continue
        profit_streaks.append({
            'start_idx': int(g.index[0]),
            'end_idx': int(g.index[-1]),
            'length': len(g),
            'cum_profit': float(g['pnl'].sum()),
            'start_date': g['date'].iloc[0],
            'end_date': g['date'].iloc[-1]
        })

    
    if len(dd_streaks) > 0:
        max_dd_info = max(dd_streaks, key=lambda x: x['max_dd_amount'])
        max_dds_info = max(dd_streaks, key=lambda x: x['duration_days'])
        max_dd_amount = max_dd_info['max_dd_amount']
        max_dd_id = max_dd_info['dd_id']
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
            'avg_length': sum(s['length'] for s in profit_streaks) / len(profit_streaks),
            'max_cum_profit': max(s['cum_profit'] for s in profit_streaks)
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

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, balances, label='Balance', linewidth=1.6)
    ax.plot(dates, required, linestyle='--', label='Required FD Peak', linewidth=1.0)

    peaks = df[df['days_since_peak'] == 0]
    ax.scatter(peaks['date'], peaks['last_peak'], s=20, marker='o', label='Peaks')

    for dd in dd_streaks:
        ax.axvspan(dd['start_date'], dd['end_date'], color='red', alpha=0.12)

    if summary['max_dd_amount'] > 0:
        ax.text(0.02, 0.95, f"Max DD: {summary['max_dd_amount']:.2f}",
                transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.6))
    if summary['max_dds_days'] > 0:
        ax.text(0.02, 0.90, f"Max DDS: {summary['max_dds_days']} days",
                transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.6))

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
    annotated_df, dd_streaks, profit_streaks, summary = annotate_drawdown_vectorized(
        df,
        initial_balance=INITIAL_BALANCE,
        fd_rate_daily=FD_RATE_DAILY,
        days_mode=DAYS_MODE
    )

    print("\nSUMMARY")
    for k, v in summary.items():
        print(f"{k} : {v}")

    print("\nFIRST 10 ROWS OF ANNOTATED DATA")
    print(annotated_df.head(10).to_string(index=False))

    print("\nDRAW DOWN STREAKS")
    print(pd.DataFrame(dd_streaks) if len(dd_streaks) > 0 else "No drawdown streaks.")

    print("\nPROFIT STREAKS")
    print(pd.DataFrame(profit_streaks) if len(profit_streaks) > 0 else "No profit streaks.")

    
    annotated_out = "annotated_drawdown_simple.csv"
    dd_out = "dd_streaks_simple.csv"
    profit_out = "profit_streaks_simple.csv"

    annotated_df.to_csv(annotated_out, index=False)
    pd.DataFrame(dd_streaks).to_csv(dd_out, index=False)
    pd.DataFrame(profit_streaks).to_csv(profit_out, index=False)

    plot_equity_curve_only(annotated_df, dd_streaks, summary, save_file="equity_curve_only.png")

    print("\nSaved files:", annotated_out, dd_out, profit_out, "and equity_curve_only.png")
